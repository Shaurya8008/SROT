# Twelve-zone human tabletop review

This is a script for an evaluator or volunteer acting as a zonal reviewer. It does
not involve municipal staff, issue a field order or measure an environmental outcome.
Run the local receiver, publisher, zone desk, field inbox and supervisor queue. Use the credentials
generated under `data/processed/`; never include the token values in screenshots or
shared reports. Run `make municipal-tabletop` to create one labeled synthetic case
per zone. The automated run exercises six recorded resolutions and six dismissals.

For each of the 12 zones, ask a different reviewer to complete this sequence:

1. Open only their zone inbox and identify the ward, station AQI, lead pollutant,
   reading timestamp and route basis. Record if any field is unclear.
2. State whether the reading is current. If a ward boundary was inferred from a
   nearest-centroid fallback, mark it for coordinate review.
3. Explain what the reading establishes and what it cannot establish about the
   emission source. Choose the first verification step shown by the card.
4. For a plausible case, the zone reviewer acknowledges and writes a dispatch
   instruction. A second reviewer uses the separate field-team token for that
   zone to accept the assignment and submit a simulated finding. The zone
   reviewer reads that finding and records the closure reason. No real contact
   or field visit is made.
5. For a monitor fault, stale reading or unsupported local cause, use **Close
   without dispatch** and record the reason. Never mark pollution as resolved
   based only on a simulated action.
6. Leave one current case unacknowledged for more than 30 minutes. Confirm it
   appears in the read-only supervisor queue with exactly one escalation audit
   event; confirm a zone reviewer can still acknowledge it afterward.

Capture for each case: zone, case ID, receipt and review timestamps, reading age,
whether routing was clear, decision, evidence checked, dismissal or dispatch
reason, any confusing interface wording, and whether the supervisor view correctly
listed it. Count false alerts, missed alerts and wrong-zone visibility separately.

Pass criteria for a local tabletop: all 12 cases reach the correct zone, no zone
or field token sees another zone's case, field tokens cannot dispatch or resolve,
no supervisor token can act, every closure has a reason, and a delayed
acknowledgement creates one audit event. The software run
does not establish that real staff would respond on time.
