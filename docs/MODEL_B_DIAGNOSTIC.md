# Why Model B is withheld

The 48,000-row experimental source file passes its arithmetic sum check, but fails
the checks needed to interpret its columns as PM2.5 source composition. All 48,000
ward-hours label **Regional smoke** as dominant, with a mean proxy share of 68.87%.
The [reproducible diagnostic](../reports/model_b_diagnostic.json) found:

| Proxy group | Relevant features present in fitted PM2.5 model |
|---|---|
| Traffic | None |
| Dust | Wind speed only |
| Burning | Upwind fire count within 50 km |
| Industry | None |
| Regional smoke | Three broader upwind fire features |

The fitted PM2.5 model predicts a correction to same-hour inverse-distance weighting.
Its TreeSHAP values explain that *correction*, not the chemical mass contributed by
each emission source. Features such as the IDW baseline, weather and calendar are
outside the five source groups. Normalizing only grouped absolute SHAP values to
100% therefore creates source-looking percentages without a mass-balance basis.
The fingerprint rules do not fix this: their pollutant thresholds are heuristic,
and the ward pollutant inputs are interpolated from monitors rather than directly
measured in each ward.

The exploratory Diwali check also failed its expected direction: mean Burning proxy
share on 20 October was 1.25 percentage points *lower* than on the selected
15 December reference. This reference is seasonally confounded, so the comparison
is a sanity check, not a causal test. A rush-hour Traffic proxy increase of 4.34
percentage points is likewise only a sanity check. The prior wind-direction smoke
test lacked enough matched groups to establish a directional result.

The five-category schema also omits secondary particulate formation and other
sources. The [CAQM source report](https://caqm.nic.in/WriteReadData/LINKS/AQI%20Report%20V5%20Final637d7a8a-8dad-44fb-9c8c-8be0dfe42839.pdf)
lists secondary particulates and other sources as separate contributors in a
Delhi winter literature synthesis. Its citywide seasonal figures cannot be used
as 2025–26 ward-hour labels. The [DPCC supersite report](https://dpcc.delhigovt.nic.in/uploads/news/819b9fef9cf4a2a574a10d3bbc421cfd.pdf)
contains historical chemical-source results at a monitoring location, but its
2022–23 period and spatial scale do not validate this winter's ward estimates.
The Delhi Assembly's [2026 committee document](https://delhiassembly.delhi.gov.in/sites/default/files/2026-03/pollution_hindi.pdf)
records that DPCC did not accept the earlier IIT Kanpur report, citing forecast
discrepancies, model-versus-supersite disagreement and inadequate validation.
It should therefore be used only as historical methodological context here.

[IITM AIRWISE](https://ews.tropmet.res.in/) already publishes Delhi-wide model
source estimates and an uncertainty disclaimer. Those daily city estimates are
valuable external context, but they are not measured 2025–26 values for each
MCD ward. A [Parliament answer from February 2026](https://sansad.in/getFile/annex/270/AU687_AIpOJo.pdf?source=pqars)
states that IITM performed experimental measurement-based source apportionment
during the 2025–26 winter. We have not located downloadable, timestamped
site-level results from that experiment for direct comparison.

**Decision:** keep source percentages and source-specific dispatch actions gated.
Today may show a fresh nearby station's lead AQI pollutant and mapped local context,
with the timestamp and distance. Neither proves an emission source. A future
research model needs explicit secondary/other treatment, independent chemical or
activity evidence, predeclared event checks and held-out geographic validation.
