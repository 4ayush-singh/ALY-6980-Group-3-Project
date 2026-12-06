"""app.py - Boston canopy / heat recommendation screening tool.
Run:  streamlit run app.py
"""
import folium, numpy as np, pandas as pd, geopandas as gpd, plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="Boston Canopy Screening Tool", layout="wide")

HEAT_LABELS = {  # label -> column in hex_master.geojson
    "Afternoon temperature (°F)": "pm_T", "Afternoon heat index (°F)": "pm_HI",
    "Morning temperature (°F)": "am_T",   "Morning heat index (°F)": "am_HI",
    "Evening temperature (°F)": "ev_T",   "Evening heat index (°F)": "ev_HI"}
COLORS = {"Expand": "#d73027", "Protect": "#2c7bb6", "Monitor": "#bdbdbd", "Excluded": "#f0f0f0"}


@st.cache_data
def load():
    return gpd.read_file("data/clean/hex_master.geojson")


def assign_tier(df, heat_col, hot_q, low_q):
    """Rule v0 (slide 6). Quantile cut-offs are computed on the screening subset only."""
    s = df[df.in_subset]
    hot = df[heat_col] >= s[heat_col].quantile(hot_q / 100)
    low = df.canopy_pct_2019 <= s.canopy_pct_2019.quantile(low_q / 100)
    loss = df.p2_net_sqft < 0
    tier = np.where(hot & low, "Expand", np.where(hot & ~low & loss, "Protect", "Monitor"))
    return pd.Series(np.where(df.in_subset, tier, "Excluded"), index=df.index)


g = load()

# ------------------------------------------------------------------ sidebar filters
st.sidebar.header("Filters")
measure = st.sidebar.selectbox("Heat measure", list(HEAT_LABELS), index=0)
hcol = HEAT_LABELS[measure]
hot_q = st.sidebar.slider("'Hot' = at or above this percentile of heat", 50, 95, 75, 5)
low_q = st.sidebar.slider("'Low canopy' = at or below this percentile of canopy", 5, 50, 25, 5)
tiers_sel = st.sidebar.multiselect("Tier", ["Expand", "Protect", "Monitor"], ["Expand", "Protect", "Monitor"])
cmax = st.sidebar.slider("Show hexes with 2019 canopy % up to", 0, 100, 100)
show_excl = st.sidebar.checkbox("Show excluded hexes (partial / no heat data / water)", True)
st.sidebar.caption("Thresholds are placeholders for discussion, not city policy.")

g["tier"] = assign_tier(g, hcol, hot_q, low_q)
g["heat_val"] = g[hcol]
sub = g[g.in_subset]
g["heat_rank"] = sub[hcol].rank(ascending=False, method="min")        # 1 = hottest
g["canopy_rank"] = sub.canopy_pct_2019.rank(ascending=True, method="min")  # 1 = lowest canopy

vis = g[(g.tier.isin(tiers_sel) | ((g.tier == "Excluded") & show_excl)) & (g.canopy_pct_2019 <= cmax)]

# ------------------------------------------------------------------ header
st.title("Boston Tree Canopy & Urban Heat: Screening Tool")
st.caption("Hex-level screen using 2019 July heat metrics and 2014–19 / 2019–24 canopy change. "
           "Screening candidates only; association is not causation.")
c = st.columns(5)
c[0].metric("Expand", int((g.tier == "Expand").sum()))
c[1].metric("Protect", int((g.tier == "Protect").sum()))
c[2].metric("Monitor", int((g.tier == "Monitor").sum()))
c[3].metric("Excluded", int((g.tier == "Excluded").sum()))
c[4].metric("Hot + low canopy + still losing",
            int(((g.tier == "Expand") & (g.p2_net_sqft < 0)).sum()))

tab_map, tab_table, tab_method = st.tabs(["Map", "Ranked table", "Methods & caveats"])

# ------------------------------------------------------------------ map + detail card
with tab_map:
    left, right = st.columns([3, 2])
    with left:
        cols = ["GRID_ID", "tier", "heat_val", "canopy_pct_2019", "geometry"]
        m = folium.Map(location=[42.315, -71.08], zoom_start=11, tiles="OpenStreetMap")
        folium.GeoJson(
            vis[cols].to_json(),
            style_function=lambda f: {"fillColor": COLORS[f["properties"]["tier"]], "color": "#555",
                                      "weight": 0.5, "fillOpacity": 0.75},
            highlight_function=lambda f: {"weight": 2.5, "color": "black"},
            tooltip=folium.GeoJsonTooltip(fields=["GRID_ID", "tier", "heat_val", "canopy_pct_2019"],
                                          aliases=["Hex", "Tier", measure, "Canopy % (2019)"],
                                          localize=True)).add_to(m)
        out = st_folium(m, height=620, width="stretch", returned_objects=["last_active_drawing"])
        st.markdown(" ".join(f"<span style='background:{COLORS[t]};padding:2px 10px;border-radius:3px'>{t}</span>"
                             for t in COLORS), unsafe_allow_html=True)
        clicked = ((out or {}).get("last_active_drawing") or {}).get("properties", {}).get("GRID_ID")
    with right:
        ids = sorted(g.GRID_ID)
        default = clicked if clicked in ids else (st.session_state.get("hex") or ids[0])
        st.session_state["hex"] = default
        hid = st.selectbox("Selected hex (click the map or pick here)", ids, index=ids.index(default))
        r = g[g.GRID_ID == hid].iloc[0]
        st.subheader(f"Hex {hid}: {r.tier}")
        if r.tier == "Excluded":
            why = [t for t, f in [("partial hex (clipped at boundary)", r.coverage < 0.5), ("no heat data", not r.heat_valid),
                                  ("≥50% water", r.water_flag)] if f]
            st.info("Excluded from screening: " + ", ".join(why or ["n/a"]))
        a, b = st.columns(2)
        a.metric(measure, "n/a" if pd.isna(r.heat_val) else f"{r.heat_val:.1f}")
        b.metric("Canopy % (2019)", f"{r.canopy_pct_2019:.1f}")
        a.metric("Impervious % (2019)", f"{r.imperv_pct_2019:.1f}")
        b.metric("Canopy % (2024)", f"{r.p2_end_pct:.1f}")
        if r.in_subset:
            st.write(f"Heat rank **{int(r.heat_rank)}** of {len(sub)} (1 = hottest) · "
                     f"Canopy rank **{int(r.canopy_rank)}** of {len(sub)} (1 = lowest canopy)")
        fig = go.Figure()
        fig.add_bar(name="Gain", x=["2014–19", "2019–24"], y=[r.p1_gain_ac, r.p2_gain_ac], marker_color="#1a9850")
        fig.add_bar(name="Loss", x=["2014–19", "2019–24"], y=[-r.p1_loss_ac, -r.p2_loss_ac], marker_color="#d73027")
        fig.update_layout(barmode="relative", height=260, margin=dict(l=0, r=0, t=25, b=0),
                          title="Canopy gain / loss (acres)")
        st.plotly_chart(fig, width="stretch")
        st.write(f"Net change: **{r.p1_net_pts:+.2f}** pts (2014–19), **{r.p2_net_pts:+.2f}** pts (2019–24)")
        flags = [t for t, f in [("Partial hex", r.partial), ("2019 end ≠ 2024 start canopy", r.canopy_mismatch),
                                ("Extreme % change (use points)", r.pct_extreme)] if f]
        if flags:
            st.warning("Data-quality flags: " + "; ".join(flags))

# ------------------------------------------------------------------ table
with tab_table:
    t = g[g.in_subset].sort_values("heat_rank")[
        ["GRID_ID", "tier", "heat_val", "heat_rank", "canopy_pct_2019", "canopy_rank", "imperv_pct_2019",
         "p1_net_pts", "p2_net_pts", "p1_gain_ac", "p1_loss_ac", "p2_gain_ac", "p2_loss_ac",
         "canopy_mismatch", "pct_extreme"]].rename(columns={"heat_val": hcol})
    t = t[t.tier.isin(tiers_sel)]
    st.dataframe(t.round(2), width="stretch", hide_index=True)
    st.download_button("Download ranked table (CSV)", t.round(3).to_csv(index=False), "ranked_hexes.csv", "text/csv")

# ------------------------------------------------------------------ methods
with tab_method:
    st.markdown("""
**Data:** City of Boston Canopy Change Assessment hexes (2014–2019, 2019–2024; 682 each) and 2019 July heat metrics, joined on hex ID (EPSG:2249).

**Screening subset:** hexes with ≥50% area coverage, valid heat data (zero = no data) and <50% water.

**Rule v0:** *Expand* = hot AND low canopy. *Protect* = hot, NOT low canopy, net canopy loss in 2019–24. Everything else in the subset = *Monitor*. 'Hot' and 'low' are percentile cut-offs within the subset (sidebar).

**Caveats:** association is not causation; canopy and impervious cover are collinear (ρ≈−0.79); one 2019 heat snapshot; 2019 end-of-period canopy differs from 2024 start in 254 hexes; period years and the `p2` (afternoon) prefix are inferred; thresholds are placeholders; no population or equity data yet.
""")
