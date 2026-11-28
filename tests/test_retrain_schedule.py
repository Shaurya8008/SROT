"""End-to-end integration tests for Phase 10 (scheduled retraining & real-artifact API + UI)."""
from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import requests
from app.municipal_api import Handler
from scripts.retrain_forecast_models import run_retrain_once
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_scheduled_retrain_once_runs_sample_pipeline(tmp_path):
    data_dir = str(tmp_path / "forecast")
    report_dir = str(tmp_path / "reports")
    status = run_retrain_once(
        sample=True,
        epochs=2,
        train_stride=2,
        version="1.test",
        data_dir=data_dir,
        report_dir=report_dir,
    )
    assert status["state"] == "succeeded"
    assert set(status["steps"]) == {"preprocess", "bilstm", "lightgbm"}
    assert (Path(data_dir) / "retrain_status.json").is_file()
    assert (Path(data_dir) / "bilstm" / "weights.pt").is_file()
    assert (Path(data_dir) / "lgbm" / "lgbm_models.joblib").is_file()
    assert (Path(report_dir) / "bilstm_evaluation.json").is_file()
    assert (Path(report_dir) / "lgbm_evaluation.json").is_file()


def test_real_trained_artifacts_end_to_end_api_and_ui():
    fdir = ROOT / "data/processed/forecast"
    if not ((fdir / "bilstm/weights.pt").is_file() and (fdir / "lgbm/lgbm_models.joblib").is_file()):
        return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        r_all = requests.get(
            f"{base}/api/forecast/all",
            params={"location": "Anand Vihar", "prefer_live": "false"},
            timeout=15,
        )
        assert r_all.status_code == 200
        payload = r_all.json()
        assert payload["station_id"] == "site_301"
        assert len(payload["forecasts"]) == 9
        for h in ("6h", "24h", "48h", "72h"):
            assert payload["horizons"][h]["predicted_aqi"] is not None

        r_perf = requests.get(f"{base}/api/forecast/model-performance", timeout=10)
        assert r_perf.status_code == 200
        perf = json.loads(r_perf.text)
        assert {"bilstm", "lightgbm"} <= set(perf["models"])
    finally:
        server.shutdown()
        server.server_close()

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60).run()
    app.segmented_control[0].set_value("Predictive Air Intelligence").run()
    app.checkbox[0].uncheck().run()
    assert not app.exception
    html_text = "\n".join(el.body for el in app.get("html"))
    assert "PREDICTIVE AIR INTELLIGENCE" in html_text
    assert len(app.get("plotly_chart")) == 5
