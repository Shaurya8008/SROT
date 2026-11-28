"""Current-reading and acknowledgement deadline behavior."""

import pandas as pd

from app.operations import ack_overdue, is_current


def test_ack_deadline_uses_first_receipt_not_latest_redelivery():
    now = pd.Timestamp("2026-11-28T08:00:00+05:30")
    alert = {
        "timestamp": "2026-11-28T07:45:00+05:30",
        "status": "NEW",
        "received_at": "2026-11-28T07:59:00+05:30",
        "state_history": [{"status": "NEW", "at": "2026-11-28T07:20:00+05:30"}],
    }
    assert is_current(alert, now)
    assert ack_overdue(alert, now)
    assert not ack_overdue({**alert, "status": "ACKNOWLEDGED"}, now)
    assert not ack_overdue({**alert, "timestamp": "2026-11-27T07:45:00+05:30"}, now)
