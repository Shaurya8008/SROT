.PHONY: setup test lint data ingest phase1 phase2 phase3 era5 phase4 phase5 app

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

app:
	python -m streamlit run app/main.py
