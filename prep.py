"""prep.py - clean + join the three Analyze Boston hex files into one master GeoJSON.
Run once:  python prep.py
"""
import geopandas as gpd, numpy as np, pandas as pd

RAW, OUT = "data/raw/", "data/clean/hex_master.geojson"

heat = gpd.read_file(RAW + "HEX19_Heat.geojson")
l19  = gpd.read_file(RAW + "HEX19_Land_Tree_Metrics.geojson")
l24  = gpd.read_file(RAW + "HEX24_Land_Tree_Metrics.geojson").rename(columns={"Hexagons_2": "GRID_ID"})

# --- 1. integrity checks (slide 2: 682 hexes, IDs match 1:1, geometry identical) ---
assert len(heat) == len(l19) == len(l24) == 682
assert heat.GRID_ID.is_unique and set(heat.GRID_ID) == set(l19.GRID_ID) == set(l24.GRID_ID)
l19, l24 = l19.set_index("GRID_ID").loc[heat.GRID_ID].reset_index(), l24.set_index("GRID_ID").loc[heat.GRID_ID].reset_index()
assert all(heat.geometry.geom_equals_exact(l19.geometry, 1e-6)) and all(heat.geometry.geom_equals_exact(l24.geometry, 1e-6))
assert heat.crs.to_epsg() == 2249

# --- 2. heat: zero = no data, not 0 F ---
HEAT = {"am_T": "Mean_am_T_", "am_HI": "Mean_am_HI", "pm_T": "Mean_p2_T_",
        "pm_HI": "Mean_p2_HI", "ev_T": "Mean_ev_T_", "ev_HI": "Mean_ev_HI"}   # p2 = afternoon (to confirm)
h = heat[["GRID_ID", "geometry"] + list(HEAT.values())].rename(columns={v: k for k, v in HEAT.items()})
h[list(HEAT)] = h[list(HEAT)].replace(0, np.nan)
h["heat_valid"] = h["pm_T"].notna()

# --- 3. period 1 (2014-2019) canopy change: decode truncated shapefile names ---
p1 = pd.DataFrame({
    "GRID_ID": l19.GRID_ID,
    "p1_start_sqft": l19.TreeCanopy, "p1_end_sqft": l19.TreeCano_1,
    "p1_gain_sqft": l19.Gain, "p1_loss_sqft": l19.Loss,
    "p1_net_sqft": l19.Change_Are,
    "p1_start_pct": l19.TreeCano_2, "p1_end_pct": l19.TreeCano_3,
    "p1_net_pts": l19.Change_P_1, "p1_pct_change": l19.Change_Per,
    # 2019 land cover
    "imperv_pct_2019": l19.Imperv_P, "water_pct_2019": l19.Water_P,
    "grass_pct_2019": l19.Grass_P, "build_pct_2019": l19.Build_P, "paved_pct_2019": l19.Paved_P,
    "land_area_sqft": l19.LandArea, "hex_area_sqft": l19.Shape_Area})
# --- 4. period 2 (2019-2024) ---
p2 = pd.DataFrame({
    "GRID_ID": l24.GRID_ID,
    "p2_start_sqft": l24.TreeCanopy, "p2_end_sqft": l24.TreeCano_1,
    "p2_gain_sqft": l24.Gain, "p2_loss_sqft": l24.Loss,
    "p2_net_sqft": l24.Change_Are,
    "p2_start_pct": l24.TreeCano_2, "p2_end_pct": l24.TreeCano_3,
    "p2_net_pts": l24.Change_P_1, "p2_pct_change": l24.Change_Per,
    "imperv_pct_2024": l24.Imperv_P, "water_pct_2024": l24.Water_P})

g = h.merge(p1, on="GRID_ID").merge(p2, on="GRID_ID")
g = gpd.GeoDataFrame(g, geometry="geometry", crs=heat.crs)

# --- 5. sanity checks from slide 2: Gain - Loss = net change ---
assert np.allclose(g.p1_gain_sqft - g.p1_loss_sqft, g.p1_net_sqft, atol=1)
assert np.allclose(g.p2_gain_sqft - g.p2_loss_sqft, g.p2_net_sqft, atol=1)

# --- 6. flags ---
full = g.hex_area_sqft.max()
g["coverage"] = g.hex_area_sqft / full
g["partial"] = g.coverage < 0.999999
g["water_flag"] = g.water_pct_2019 >= 50
g["in_subset"] = (g.coverage >= 0.5) & g.heat_valid & ~g.water_flag
g["canopy_mismatch"] = (g.p1_end_sqft - g.p2_start_sqft).abs() > 1000       # 2019 end vs 2024 start
g["pct_extreme"] = (g.p1_pct_change.abs() > 500) | (g.p2_pct_change.abs() > 500)
g["p1_pct_change_capped"] = g.p1_pct_change.clip(-100, 200)
g["p2_pct_change_capped"] = g.p2_pct_change.clip(-100, 200)
g["canopy_pct_2019"] = g.p1_end_pct          # current canopy used by the tier rule

# acres for display (1 acre = 43,560 sq ft)
for c in ["p1_gain", "p1_loss", "p1_net", "p2_gain", "p2_loss", "p2_net"]:
    g[c + "_ac"] = g[c + "_sqft"] / 43560

g.to_crs(4326).to_file(OUT, driver="GeoJSON")

# --- 7. report ---
print("hexes:", len(g), "| no-data heat:", (~g.heat_valid).sum(), "| partial:", f"{g.partial.mean():.0%}",
      "| subset:", g.in_subset.sum(), "| canopy mismatch >1000 sqft:", g.canopy_mismatch.sum())
print("period1 acres  start->end: %.0f -> %.0f | gain/loss %.0f/%.0f" % (g.p1_start_sqft.sum()/43560, g.p1_end_sqft.sum()/43560, g.p1_gain_ac.sum(), g.p1_loss_ac.sum()))
print("period2 acres  start->end: %.0f -> %.0f | gain/loss %.0f/%.0f" % (g.p2_start_sqft.sum()/43560, g.p2_end_sqft.sum()/43560, g.p2_gain_ac.sum(), g.p2_loss_ac.sum()))
