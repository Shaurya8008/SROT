"""Compare residual LightGBM with IDW, then fit Model A and export ward estimates."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.baseline import hourly_idw
from src.models.cv import leave_one_group_out
from src.models.model_a import predict_model_a, train_model_a
from src.models.pm25_field import PM25FieldModel
from src.utils.config import load_config, resolve

# Exclude station-level static features during CV so trees do not memorize the 31 training stations.
FEATURES = [
    "hour", "weekday", "month", "festival_flag",
    "upwind_fire_50km", "upwind_fire_100km", "upwind_fire_200km", "upwind_frp_sum_200km",
    "u10", "v10", "blh", "t2m", "rh", "wind_speed", "ventilation_coefficient", "pm25_idw",
]
PARAMS = {
    "objective": "huber",
    "alpha": 40.0,
    "metric": "rmse",
    "learning_rate": 0.02,
    "max_depth": 3,
    "num_leaves": 7,
    "min_data_in_leaf": 1500,
    "lambda_l2": 200.0,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "num_iterations": 100,
    "num_threads": 4,
    "deterministic": True,
    "force_col_wise": True,
}


def training_context(rows: pd.DataFrame) -> pd.DataFrame:
    baseline = hourly_idw(rows, rows, "station_id", exclude_self=True)
    if not np.isfinite(baseline).all():
        raise ValueError("Each training label needs at least one other station reporting at that hour")
    return rows.assign(pm25_idw=baseline, residual=rows["pm25"] - baseline)


def scores(observed, predicted) -> dict[str, float]:
    difference = predicted - observed
    return {"rmse": float(np.sqrt(np.mean(difference**2))), "mae": float(np.mean(np.abs(difference)))}


def benchmark(rows: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    folds, predictions = [], []
    n_stations = rows["station_id"].nunique()
    for i, (train, test, station) in enumerate(leave_one_group_out(rows, "station_id"), start=1):
        train = training_context(train)
        idw = hourly_idw(train, test, "station_id")
        if not np.isfinite(idw).all():
            raise ValueError(f"IDW is missing comparison predictions for station {station}")
        model = train_model_a(train, target_col="residual", feature_cols=FEATURES, params=PARAMS, seed=seed)
        estimate = np.maximum(idw + predict_model_a(model, test.assign(pm25_idw=idw)), 0)
        observed = test["pm25"].to_numpy()
        predictions.append(pd.DataFrame({"observed": observed, "idw": idw, "lightgbm": estimate}))
        fold = {"station_id": station, "n_test": len(test)}
        for name, values in (("idw", idw), ("lightgbm", estimate)):
            fold.update({f"{name}_{metric}": value for metric, value in scores(observed, values).items()})
        folds.append(fold)
        print(f"Fold {i}/{n_stations} {station}: IDW RMSE {fold['idw_rmse']:.2f}, "
              f"LightGBM RMSE {fold['lightgbm_rmse']:.2f}", flush=True)

    pooled = pd.concat(predictions, ignore_index=True)
    by_station = pd.DataFrame(folds)
    summary = {
        "n_stations": n_stations,
        "n_rows": len(pooled),
        "pooled": {name: scores(pooled["observed"], pooled[name]) for name in ("idw", "lightgbm")},
        "stations_with_lower_lightgbm_rmse": int(by_station["lightgbm_rmse"].lt(by_station["idw_rmse"]).sum()),
    }
    return by_station, summary


def main() -> None:
    config = load_config()
    seed = config.get("seed", 42)
    processed = resolve(config["paths"]["processed"])
    reports = resolve("reports")
    training = pd.read_parquet(processed / "training_features.parquet")
    grid = pd.read_parquet(processed / "features.parquet")
    predictors = set(FEATURES) - {"pm25_idw"}
    missing = (predictors - set(training)) | (predictors - set(grid))
    if missing:
        raise ValueError(f"Missing required predictors: {', '.join(sorted(missing))}")
    if training["station_id"].nunique() < 3 or training["pm25"].isna().any():
        raise ValueError("Model A requires valid PM2.5 labels from at least three stations")

    folds, summary = benchmark(training, seed)
    print(json.dumps(summary, indent=2), flush=True)
    model = PM25FieldModel(feature_cols=FEATURES, params=PARAMS, seed=seed).fit(
        training_context(training), target_col="residual"
    )
    points = grid[["ward", "ts", "centroid_lat", "centroid_lon"]].rename(
        columns={"centroid_lat": "lat", "centroid_lon": "lon"}
    )
    grid["pm25_idw"] = hourly_idw(training, points, "ward")
    if not np.isfinite(grid["pm25_idw"]).all():
        raise ValueError("Ward estimates require at least one reporting station per hour")
    estimates = model.predict_interval(grid).add(grid["pm25_idw"], axis="index").clip(lower=0)
    fields = pd.concat([grid[["ward", "ts", "pm25_idw"]], estimates], axis=1)
    if not np.isfinite(estimates).all().all():
        raise ValueError("Model A produced non-finite ward estimates")

    reports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed) as tmp:
        staging = Path(tmp)
        model.save(staging / "model_a.joblib")
        fields.to_parquet(staging / "pm25_field.parquet", index=False)
        folds.to_csv(staging / "model_a_folds.csv", index=False)
        (staging / "model_a_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for target in (processed / "model_a.joblib", processed / "pm25_field.parquet",
                       reports / "model_a_folds.csv", reports / "model_a_summary.json"):
            (staging / target.name).replace(target)
    print(f"Wrote Model A and {len(fields):,} ward-hour estimates to {processed}")


if __name__ == "__main__":
    main()
