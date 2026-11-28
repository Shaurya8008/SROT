.PHONY: setup test lint data ingest phase1 phase2 phase3 era5 phase4 phase5 phase6 forecast-data forecast-train forecast-retrain-schedule app municipal-receiver municipal-desk municipal-field municipal-field-demo municipal-supervisor municipal-publisher municipal-pilot municipal-tabletop live-pm25-schedule

setup:
	pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	ruff check src tests scripts app

data:   # CPCB 2019-2026 Kaggle export -> data/raw/cpcb/<year>/
	python scripts/prepare_cpcb.py --years 2019-2026

ingest:   # stations + fires + ward x hour grid (add ARGS="--sample --days 1" for offline)
	python scripts/run_ingest.py $(ARGS)

phase1:   # ward geometry + OSM static features
	python scripts/run_phase1.py

phase2:   # station PM2.5 / pollutants
	python scripts/run_phase2.py

phase3:   # full-period FIRMS archive with a lookback buffer
	python scripts/run_phase3.py

era5:     # import the local ERA5 NetCDF
	python scripts/run_era5.py

phase4:   # ward and station training feature tables
	python scripts/run_phase4.py

phase5:   # held-out station benchmark + final PM2.5 model
	python scripts/run_phase5.py

phase6:   # experimental source proxies + heuristic bounds
	python scripts/run_phase6.py

app:
	python -m streamlit run app/main.py

municipal-receiver:
	python -m app.municipal_api

municipal-desk:
	python -m streamlit run app/municipal.py --server.port 8502

municipal-field:
	python -m streamlit run app/field_team.py --server.port 8504

municipal-field-demo:
	python -m scripts.seed_field_assignments

municipal-supervisor:
	python -m streamlit run app/supervisor.py --server.port 8503

municipal-publisher:
	python -m scripts.run_alert_publisher

municipal-pilot:
	python -m scripts.run_municipal_pilot

municipal-tabletop:
	python -m scripts.run_tabletop

live-pm25-schedule:
	python -m scripts.run_live_pm25_schedule

forecast-data:
	python scripts/prepare_forecast_data.py

forecast-train:
	python scripts/train_bilstm.py && python scripts/train_lgbm.py

forecast-retrain-schedule:
	python scripts/retrain_forecast_models.py --interval-hours 24
