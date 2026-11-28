"""Fetch recent CPCB hourly PM2.5 via OpenAQ and build a local ward coverage snapshot."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

import numpy as np
import pandas as pd
import requests
from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.delhi_aqi import IST
from src.models.baseline import hourly_idw, inverse_square_weights
from src.utils.config import load_config, resolve
from src.utils.geo import haversine_km

BASE = "https://api.openaq.org/v3"
CPCB_PROVIDER = 168
PM25_PARAMETER = 2
WINDOW = pd.Timedelta(hours=6)
NCR_PADDING_DEGREES = 0.25


def request(path, key, **params):
    response = requests.get(
        f"{BASE}/{path}",
        headers={"X-API-Key": key},
        params=params,
        timeout=15,
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise RuntimeError(f"OpenAQ returned HTTP {response.status_code}")
    return response


def pm25_sensor(sensor):
    parameter = sensor["parameter"]
    return parameter["id"] == PM25_PARAMETER and parameter["units"] == "µg/m³"


def read_sensor(job, key, start, end):
    location, sensor = job
    results = request(
        f"sensors/{sensor['id']}/hours",
        key,
        datetime_from=start.isoformat(),
        datetime_to=end.isoformat(),
        limit=24,
    ).json()["results"]
    rows = []
    for record in results:
        period = record["period"]
        begin = pd.to_datetime(period["datetimeFrom"]["utc"], utc=True)
        finish = pd.to_datetime(period["datetimeTo"]["utc"], utc=True)
        value = record["value"]
        coverage = (record.get("coverage") or {}).get("percentCoverage")
        if (
            finish - begin != pd.Timedelta(hours=1)
            or not start <= begin < finish <= end
            or value is None
            or not 0 <= value <= 1500
            or coverage is None
            or coverage < 75
            or (record.get("flagInfo") or {}).get("hasFlags")
        ):
            continue
        coords = location["coordinates"]
        rows.append(
            {
                "station_id": str(location["id"]),
                "station_name": location.get("name") or f"OpenAQ {location['id']}",
                "ts": begin,
                "end": finish,
                "pm25": value,
                "lat": coords["latitude"],
                "lon": coords["longitude"],
                "coverage": coverage,
                "sensor_id": sensor["id"],
            }
        )
    return rows


def within_box(points, box):
    return points.lon.between(box["west"], box["east"]) & points.lat.between(
        box["south"], box["north"]
    )


def ward_distances(wards, monitors):
    return haversine_km(
        wards.lat.to_numpy()[:, None],
        wards.lon.to_numpy()[:, None],
        monitors.lat.to_numpy(),
        monitors.lon.to_numpy(),
    )


def top_monitor_inputs(wards, monitors, distances):
    """Explain the same-hour IDW estimate with its highest-weight inputs."""
    weights = inverse_square_weights(distances)
    coincident = distances == 0
    weights = np.where(coincident.any(axis=1, keepdims=True), coincident, weights)
    weights /= weights.sum(axis=1, keepdims=True)
    monitors = list(monitors.itertuples(index=False))
    return {
        ward: [
            {
                "station": monitors[index].station_name,
                "distance_km": round(float(distances[row, index]), 2),
                "measured_pm25": float(monitors[index].pm25),
                "weight": float(weights[row, index]),
            }
            for index in np.argsort(-weights[row], kind="stable")[:3]
            if weights[row, index] > 0
        ]
        for row, ward in enumerate(wards.ward.astype(str))
    }


def compare_ncr(targets, baseline, expanded, box):
    baseline_distance = ward_distances(targets, baseline).min(axis=1)
    expanded_distances = ward_distances(targets, expanded)
    expanded_distance = expanded_distances.min(axis=1)
    additional = int((~within_box(expanded, box)).sum())
    return {
        "baseline_monitors": len(baseline),
        "additional_monitors": additional,
        "baseline_wards_without_monitor_5km": int((baseline_distance > 5).sum()),
        "expanded_wards_without_monitor_5km": int((expanded_distance > 5).sum()),
        "wards_with_closer_monitor": int(
            (expanded_distance < baseline_distance - 1e-7).sum()
        ),
        "baseline_nearest_km": dict(
            zip(targets.ward.astype(str), np.round(baseline_distance, 2), strict=True)
        ),
    }


def build_snapshot(config, key, now, *, include_ncr=False):
    bbox = config["bbox"]
    search_box = dict(bbox)
    if include_ncr:
        for axis in ("west", "south"):
            search_box[axis] -= NCR_PADDING_DEGREES
        for axis in ("east", "north"):
            search_box[axis] += NCR_PADDING_DEGREES
    box = ",".join(str(search_box[axis]) for axis in ("west", "south", "east", "north"))
    discovery = request(
        "locations",
        key,
        bbox=box,
        parameters_id=PM25_PARAMETER,
        providers_id=CPCB_PROVIDER,
        limit=500,
    )
    locations = discovery.json()["results"]
    if len(locations) == 500:
        raise RuntimeError("The location request reached its page limit")
    start = now - WINDOW
    jobs = [
        (loc, sensor)
        for loc in locations
        if loc.get("isMonitor")
        and loc.get("datetimeLast")
        and loc.get("coordinates")
        and pd.to_datetime((loc.get("datetimeLast") or {}).get("utc"), utc=True)
        >= start
        for sensor in loc["sensors"]
        if pm25_sensor(sensor)
    ]

    samples, errors = [], []
    # OpenAQ's standard limit is 60 requests per minute. Leave room for discovery.
    batch_size = 54
    remaining = discovery.headers.get("x-ratelimit-remaining")
    reset = discovery.headers.get("x-ratelimit-reset")
    if remaining and reset and int(remaining) < min(batch_size, len(jobs)):
        sleep(max(0, min(int(reset), 60)) + 1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(jobs), batch_size):
            started = monotonic()
            batch = jobs[offset : offset + batch_size]
            futures = [pool.submit(read_sensor, job, key, start, now) for job in batch]
            for future in futures:
                try:
                    samples.extend(future.result())
                except (requests.RequestException, RuntimeError) as exc:
                    errors.append(
                        str(exc)
                        if isinstance(exc, RuntimeError)
                        else type(exc).__name__
                    )
            if offset + batch_size < len(jobs):
                print(
                    f"Checked {offset + len(batch)} of {len(jobs)} sensors", flush=True
                )
                sleep(max(0, 61 - (monotonic() - started)))
    if "OpenAQ returned HTTP 429" in errors:
        raise RuntimeError(
            "OpenAQ rate limit reached. Previous ward snapshot retained. Retry in a minute."
        )
    if not samples:
        raise RuntimeError(
            f"No complete PM2.5 observations. Failed sensor requests: {len(errors)}"
        )
    observations = pd.DataFrame(samples).sort_values(
        ["coverage", "sensor_id"], ascending=False
    )
    observations = observations.drop_duplicates(["station_id", "ts"])
    # Avoid counting co-located registry locations twice within an hour.
    observations = observations.assign(
        lat_key=observations.lat.round(4), lon_key=observations.lon.round(4)
    ).drop_duplicates(["lat_key", "lon_key", "ts"])
    counts = observations.groupby("end").size().sort_index()
    selection_counts = (
        observations[within_box(observations, bbox)].groupby("end").size().sort_index()
        if include_ncr
        else counts
    )
    candidates = selection_counts.loc[
        selection_counts.index >= now - pd.Timedelta(hours=3)
    ]
    candidates = candidates[candidates.ge(3)]
    if candidates.empty:
        raise RuntimeError(
            "No common hour in the last three hours has three eligible monitors"
        )
    # Prefer a newer hour when it retains at least three quarters of peak recent coverage.
    end = candidates[candidates.ge(candidates.max() * 0.75)].index[-1]
    current = observations[observations.end.eq(end)]
    wards = pd.read_parquet(
        resolve(config["paths"]["processed"]) / "ward_centroids.parquet"
    )
    baseline = current[within_box(current, bbox)] if include_ncr else current
    targets = wards.assign(ts=baseline.ts.iloc[0])
    estimates = hourly_idw(baseline, targets, "ward")
    distances = ward_distances(targets, baseline)
    ncr_audit = {}
    if include_ncr:
        ncr_audit = {"ncr_audit": compare_ncr(targets, baseline, current, bbox)}
    return {
        **ncr_audit,
        "window_start_ist": current.ts.iloc[0].tz_convert(IST).isoformat(),
        "window_end_ist": end.tz_convert(IST).isoformat(),
        "selection_as_of_ist": now.tz_convert(IST).isoformat(),
        "monitors": len(baseline),
        "ward_monitor_inputs": top_monitor_inputs(targets, baseline, distances),
        "located": len(locations),
        "sensor_requests": len(jobs),
        "failed_sensor_requests": len(errors),
        "sensor_request_errors": dict(Counter(errors)),
        "hourly_monitor_counts": {
            t.tz_convert(IST).isoformat(): int(n) for t, n in counts.items()
        },
        "wards": pd.DataFrame(
            {
                "ward": targets.ward.astype(str),
                "estimated_pm25": np.round(estimates, 1),
                "nearest_km": np.round(distances.min(axis=1), 2),
                "monitors_within_5km": (distances <= 5).sum(axis=1),
            }
        ).to_dict("records"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-ncr",
        action="store_true",
        help="Compare the Delhi study box with a 0.25-degree expansion",
    )
    parser.add_argument(
        "--as-of",
        help="Replay the selection at a timestamp with an explicit UTC offset",
    )
    args = parser.parse_args()
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    if as_of.tzinfo is None:
        parser.error("--as-of needs a UTC offset")
    as_of = as_of.tz_convert("UTC")
    key = dotenv_values(resolve(".env")).get("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("Set OPENAQ_API_KEY in the project's .env file")
    config = load_config()
    try:
        snapshot = build_snapshot(config, key, as_of, include_ncr=args.include_ncr)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    except requests.RequestException as exc:
        raise SystemExit(f"Could not reach OpenAQ: {type(exc).__name__}") from None
    snapshot["checked_at_ist"] = pd.Timestamp.now(tz=IST).isoformat()
    destination = resolve(config["paths"]["processed"]) / "live_pm25_snapshot.json"
    content = json.dumps(snapshot, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as staged:
        staged.write(content)
    Path(staged.name).replace(destination)
    summary = {
        k: v for k, v in snapshot.items() if k not in {"wards", "ward_monitor_inputs"}
    }
    if "ncr_audit" in summary:
        summary["ncr_audit"] = {
            k: v for k, v in summary["ncr_audit"].items() if k != "baseline_nearest_km"
        }
    print(json.dumps(summary, indent=2))
    print(f"Wrote {len(snapshot['wards'])} ward estimates to {destination}")


if __name__ == "__main__":
    main()
