from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_atlas_station_overlay_and_archive_edges():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    if (ROOT / "data/processed/station_daily.csv").is_file():
        app.checkbox[0].check().run()
    else:
        assert any("local research data" in caption.value for caption in app.caption)

    assert not app.exception
    app.selectbox(key="atlas_ward").select("140").run()
    app.selectbox[1].select("206").run()

    for day in (date(2025, 10, 1), date(2026, 2, 28)):
        app.date_input[0].set_value(day).run()
        assert not app.exception
        assert len(app.get("download_button")) == 1


def test_atlas_views_and_scenario_controls():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    app.segmented_control[0].set_value("Station benchmark").run()
    app.radio[0].set_value("RMSE").run()
    assert not app.exception
    if (ROOT / "reports/model_a_folds.csv").is_file():
        assert len(app.dataframe[0].value) == 32
    else:
        assert any("local research dashboard" in info.value for info in app.info)
    app.segmented_control[0].set_value("Source scenarios").run()
    app.selectbox[0].select("Diwali night").run()
    app.slider[0].set_value(8).run()
    assert not app.exception
    assert any("Synthetic data" in c.value for c in app.caption)
