"""Municipal screens require a local credential before showing cases."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_supervisor_page_starts_with_credential_gate():
    app = AppTest.from_file(str(ROOT / "app/supervisor.py"), default_timeout=15).run()
    assert not app.exception
    assert any("Supervisor access token" in item.label for item in app.text_input)


def test_zone_desk_starts_with_credential_gate():
    app = AppTest.from_file(str(ROOT / "app/municipal.py"), default_timeout=15).run()
    assert not app.exception
    assert any("Zone access token" in item.label for item in app.text_input)


def test_field_team_starts_with_credential_gate():
    app = AppTest.from_file(str(ROOT / "app/field_team.py"), default_timeout=15).run()
    assert not app.exception
    assert any("Field-team access token" in item.label for item in app.text_input)
