import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.synthetic import ACTIONS, COLORS, SCENARIOS, SOURCES, make_wards, simulate

try:
    from src.data.reader import simulate_real
    _REAL_AVAILABLE = True
except Exception:  # noqa: BLE001
    _REAL_AVAILABLE = False
    simulate_real = None

st.set_page_config(page_title="SROT: ward-level source attribution", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.2rem;max-width:1400px}
.card{background:#121B36;border:1px solid #1f2d52;border-radius:12px;padding:14px 16px}
.action{border-color:#FF7A1A}
.tag{background:#FF7A1A;color:#0B1020;font-weight:700;border-radius:999px;padding:2px 12px;font-size:12px}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    return make_wards()


geo, wards = load()

st.markdown("## SROT · AQI batata hai kitna kharab. SROT batata hai kyun.")
st.markdown('<span class="tag">SYNTHETIC DEMO DATA</span> &nbsp; Toggle “Use real data” once <code>source_shares.parquet</code> exists.', unsafe_allow_html=True)

with st.sidebar:
    st.header("Controls")
    use_real = st.toggle("Use real data (if available)", False) if _REAL_AVAILABLE else False
    scenario = st.selectbox("Scenario", list(SCENARIOS))
    hour = st.slider("Hour of day", 0, 23, 20, format="%d:00")
    show_st = st.toggle("Show station wards", True)

_PARQUET = Path(__file__).resolve().parents[1] / "data" / "processed" / "source_shares.parquet"
if use_real and _REAL_AVAILABLE and _PARQUET.exists():
    df = simulate_real(wards, hour, scenario, path=_PARQUET)
    st.caption("Using real pipeline output (source_shares.parquet).")
else:
    df = simulate(wards, hour, scenario)
if "sel" not in st.session_state or st.session_state.sel not in set(df["ward"]):
    st.session_state.sel = df.sort_values("PM2.5", ascending=False).iloc[0]["ward"]

left, right = st.columns([1.35, 1])
with left:
    fig = px.choropleth_map(df, geojson=geo, locations="ward", color="PM2.5", color_continuous_scale=["#1b7a96", "#22D3EE", "#F5B700", "#FF7A1A", "#D62839"],
                            range_color=(40, 400), center={"lat": 28.64, "lon": 77.10}, zoom=8.6, map_style="carto-darkmatter", opacity=0.72,
                            hover_name="ward", hover_data={"ward": False, "PM2.5": ":.0f", "dominant": True, "lo": ":.0f", "hi": ":.0f"})
    if show_st:
        s = df[df["has_station"]]
        fig.add_trace(go.Scattermap(lat=s["lat"], lon=s["lon"], mode="markers", marker={"size": 8, "color": "white"}, name="CPCB-style station", hoverinfo="skip"))
    sel_row = df[df["ward"] == st.session_state.sel].iloc[0]
    fig.add_trace(go.Scattermap(lat=[sel_row["lat"]], lon=[sel_row["lon"]], mode="markers", marker={"size": 18, "color": "#FF7A1A"}, name="Selected", hoverinfo="skip"))
    fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 0, "b": 0}, paper_bgcolor="#0B1020", coloraxis_colorbar={"title": "PM2.5", "len": .6}, legend={"orientation": "h", "y": 1.02})
    ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="map")
    pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
    if pts and pts[0].get("location") in set(df["ward"]):
        st.session_state.sel = pts[0]["location"]
        st.rerun()
    st.caption("Click a ward, or pick one below. White dots = stations; wards without a sensor get a wider range.")
    st.session_state.sel = st.selectbox("Ward", sorted(df["ward"]), index=sorted(df["ward"]).index(st.session_state.sel))

row = df[df["ward"] == st.session_state.sel].iloc[0]
with right:
    st.markdown(f"### {row['ward']} · {row['PM2.5']:.0f} µg/m³  <span style='font-size:14px;color:#A8B5C9'>(range {row['lo']:.0f}–{row['hi']:.0f})</span>", unsafe_allow_html=True)
    pie = go.Figure(go.Pie(labels=SOURCES, values=[row[s_] for s_ in SOURCES], hole=.58, marker={"colors": [COLORS[s_] for s_ in SOURCES]}, textinfo="percent", sort=False))
    pie.update_layout(height=300, margin={"l": 0, "r": 0, "t": 0, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", font={"color": "#F1F5F9"}, legend={"orientation": "h", "y": -0.05})
    st.plotly_chart(pie, width="stretch")
    st.markdown(f'<div class="card action"><b style="color:#FF7A1A">Aaj ka action</b><br>{ACTIONS[row["dominant"]]}</div>', unsafe_allow_html=True)

st.markdown("#### Time slider view: source mix across the day for the selected ward")
if use_real and _REAL_AVAILABLE and _PARQUET.exists():
    day = pd.concat([simulate_real(wards, h, scenario, path=_PARQUET).assign(hour=h) for h in range(24)])
else:
    day = pd.concat([simulate(wards, h, scenario).assign(hour=h) for h in range(24)])
d = day[day["ward"] == st.session_state.sel]
area = px.area(d, x="hour", y=SOURCES, color_discrete_map=COLORS, labels={"value": "µg/m³", "variable": ""})
area.add_vline(x=hour, line_dash="dash", line_color="#FF7A1A")
area.update_layout(height=280, margin={"l": 0, "r": 0, "t": 10, "b": 0}, paper_bgcolor="#0B1020", plot_bgcolor="#0B1020", font={"color": "#F1F5F9"}, legend={"orientation": "h", "y": 1.15})
st.plotly_chart(area, width="stretch")
