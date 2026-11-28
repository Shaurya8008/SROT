# SROT: build to pilot

This is the implementation checklist before approaching a municipal office. The local
prototype is for evaluation; its inboxes do not deliver to staff or authorize a real
municipal action.

| Capability | Current evidence | Acceptance gate before field pilot |
|---|---|---|
| Ward routing | 250 wards map to 12 MCD zones in `configs/ward_zones_2022.csv`; live alert payloads carry the zone | Verify ambiguous boundary and office assignments with MCD; obtain official contacts and service areas |
| Live detection | Portal AQI and hourly OpenAQ PM2.5 snapshots have timestamps and freshness checks; local hourly PM2.5 scheduler retains the last good snapshot and records failed pulls | Always-on hosting, uptime and data-gap monitoring |
| Alert delivery | Local publisher retries temporary errors, verifies receiver receipts, and redelivers with stable IDs; same-day overdue cases enter a read-only supervisor queue with one audit event | Approved delivery endpoint, real notification escalation and independently verified delivery receipts |
| Municipal workflow | Zone reviewer acknowledges/dispatches/resolves or dismisses with reason; zone-scoped field role accepts and reports a finding; supervisor is read-only | Named accounts, real team assignment, audited identity and staff training |
| Privacy and security | Receiver binds to localhost; separate publisher and zone tokens are kept in restricted local files | Independent staff credentials, HTTPS, secrets management, retention policy and security review |
| Ward PM2.5 estimate | Same-hour IDW field, monitor distance and 113,018-row held-out distance audit | Calibrated ward uncertainty and regional holdouts; suppress weak-coverage claims |
| Source attribution | The [diagnostic](MODEL_B_DIAGNOSTIC.md) found zero fitted Traffic and Industry source features, 48,000/48,000 Regional-smoke dominant rows and a failed Diwali response; the UI withholds proxy percentages | Redesign the source schema and model, then obtain [measurement-based validation data](SOURCE_VALIDATION_DATA_REQUEST.md) and pass event checks before ranking causes or prescribing source-specific action |
| Action guidance | Current cards show a nearby fresh station's lead pollutant, distance and conditional field checks; emission source remains unconfirmed | Protocol approved by responsible agency, with severity and response-time rules |
| AQI forecast | Daily-noon labels and a forward 24-hour backtest exist; the first candidate loses to persistence overall | Better issue-time features, multiple seasons and consistent forward-test improvement before display |
| Outcome measurement | Synthetic one-zone pilot and 12-zone tabletop now pass through a separate field role or reasoned dismissal; [human review checklist](TABLETOP_REVIEW.md) is ready | Conduct human review, then record real action time, field finding and follow-up readings in an approved pilot |

## Order of work

1. Harden the local alert system: named accounts, audit events and external escalation handling.
   Demo zone tokens, receipt checks, bounded retries and overdue flags now exist locally.
2. Make daily operations reliable: deploy always-on PM2.5 ingestion and uptime monitoring.
   A local hourly scheduler, last-good snapshot, publisher feed health and stale-data suppression exist.
3. Validate concentration uncertainty and source attribution before showing a dominant source
   or source-specific intervention as fact.
4. Improve the 24-hour station AQI pilot. The first forward-tested candidate lost to
   persistence overall, so no forecast is published in Today. Add better issue-time
   predictors and test on a new forward block before release.
5. Extend the completed automated 12-zone tabletop to human review sessions; document
   false alerts, missed alerts, response times and reviewer decisions.
6. Then contact MCD for official routing, identity, dispatch protocol and a supervised pilot.

No checklist item above implies that an official municipal office currently receives alerts.
