#!/usr/bin/env python3
"""
Urban Heat Exposure and Tree Canopy in Boston - Exploratory Data Analysis
=========================================================================
ALY 6980 | Group 3 | Week 8 project status update

Reproduces the EDA described in the midterm review deck on the three hexagon
GeoJSON files (EPSG:2249, 682 hexes each):

    data/raw/HEX19_Heat.geojson                 afternoon/morning/evening heat (2019 snapshot)
    data/raw/HEX19_Land_Tree_Metrics.geojson    land cover + canopy change, period 1
    data/raw/HEX24_Land_Tree_Metrics.geojson    land cover + canopy change, period 2


Usage
-----
    python EDA_Code.py                    # run from anywhere inside the project
    python EDA_Code.py --root /path/to/project
    python EDA_Code.py --planned          # also run the "planned" analyses
    python EDA_Code.py --no-figures       # tables only

Outputs (created under the project root)
----------------------------------------
    data/processed/hex_analysis.gpkg        joined hex layer with all flags, tiers and LISA classes
    outputs/eda/tables/*.csv                every table printed to the console
    outputs/eda/figures/*.png               maps and charts
    outputs/eda/deck_check.csv              computed values vs. the numbers quoted in the deck

Requirements
------------
    pip install geopandas libpysal esda spreg statsmodels scikit-learn scipy matplotlib seaborn
    (spreg and scikit-learn are optional; the related steps are skipped if missing)
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from libpysal.weights import Queen  # noqa: E402
from esda.moran import Moran, Moran_Local  # noqa: E402

try:
    import spreg  # spatial lag / error models

    HAS_SPREG = True
except ImportError:  # pragma: no cover
    HAS_SPREG = False

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    HAS_SKLEARN = False

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
PERMUTATIONS = 999

SQFT_PER_ACRE = 43_560.0

# Analysis-subset rules (slide 2): >=50% coverage, valid heat, <50% water.
MIN_COVERAGE = 0.50
COVERAGE_TOL = 1e-3  # hex Z-8 has coverage 0.49992 - treated as 50% (see deck-check note)
MAX_WATER_PCT = 50.0
PARTIAL_TOL = 1e-3  # a hex is "partial" if its area is < (1 - tol) x the full hex area

# Extreme %-change handling (slide 2): flag when the baseline is tiny or the % is huge.
PCT_CHANGE_CAP = 500.0
MIN_BASELINE_SQFT = 10_000.0

# Mismatch tolerance for end-of-period-1 vs start-of-period-2 canopy (slide 7: ">1,000 sq ft").
CANOPY_MISMATCH_SQFT = 1_000.0

# Heat columns -> readable names. NOTE: "p2" in the raw heat names (Mean_p2_T_) means
# *afternoon* (p.m.), not "period 2" - it is renamed here to avoid confusion.
HEAT_RENAME = {
    "Mean_am_T_": "am_temp",
    "Mean_am_HI": "am_hi",
    "Mean_p2_T_": "pm_temp",
    "Mean_p2_HI": "pm_hi",
    "Mean_ev_T_": "ev_temp",
    "Mean_ev_HI": "ev_hi",
}
HEAT_COLS = list(HEAT_RENAME.values())
HEAT_LABELS = {
    "am_temp": "Morning temp (F)",
    "am_hi": "Morning heat index (F)",
    "pm_temp": "Afternoon temp (F)",
    "pm_hi": "Afternoon heat index (F)",
    "ev_temp": "Evening temp (F)",
    "ev_hi": "Evening heat index (F)",
}
PRIMARY_HEAT = "pm_temp"  # afternoon temperature is the headline outcome on slides 3, 4, 6

# Decoded truncated shapefile names (slide 2, "Decoded truncated shapefile names").
CANOPY_RENAME = {
    "Gain": "gain_sqft",
    "Loss": "loss_sqft",
    "No_Change": "nochange_sqft",
    "TreeCanopy": "canopy_start_sqft",  # canopy area at start of period
    "TreeCano_1": "canopy_end_sqft",  # TreeCano_1 = end-period canopy area
    "Change_Are": "net_change_sqft",  # end - start (= gain - loss)
    "Change_Per": "pct_change",  # % change relative to start canopy
    "TreeCano_2": "canopy_start_pct",  # canopy as % of land, start
    "TreeCano_3": "canopy_end_pct",  # canopy as % of land, end
    "Change_P_1": "pts_change",  # percentage-point change (end% - start%)
    "LandArea": "land_sqft",
    "TC_Land_A_": "land_sqft",
}
LANDCOVER_PCT = ["Can_P", "Grass_P", "Soil_P", "Water_P", "Build_P", "Road_P", "Paved_P"]
DROP_FROM_LAND_FILES = ["FID", "Shape_Leng", "Shape_Area", "geometry"]

# Variables used for the primary heat-canopy analysis (HEX19 land cover matches the 2019 heat snapshot).
CANOPY_VAR = "p1_Can_P"
IMPERV_VAR = "p1_Imperv_P"
WATER_VAR = "p1_Water_P"

# Numbers quoted in the deck, used for the automatic deck-check table at the end.
DECK = {
    "hexes per file": 682,
    "no-data (zero heat) hexes": 37,
    "% partial hexes": 46,
    "analysis subset n": 490,
    "Spearman canopy% vs pm temp": -0.69,
    "Spearman impervious% vs pm temp": 0.80,
    "OLS slope per +10 pts canopy (F)": -0.44,
    "OLS R2": 0.50,
    "Moran's I heat (pm temp)": 0.82,
    "Spearman canopy% vs am temp": -0.83,
    "Spearman canopy% vs pm heat index": -0.49,
    "Pearson canopy% vs impervious%": -0.79,
    "P1 canopy acres start": 8216,
    "P1 canopy acres end": 8221,
    "P2 canopy acres end": 8374,
    "P1 acres gained": 920,
    "P1 acres lost": 914,
    "P2 acres gained": 1064,
    "P2 acres lost": 913,
    "P1 hexes net gaining": 391,
    "P1 hexes net losing": 253,
    "P2 hexes net gaining": 429,
    "P2 hexes net losing": 216,
    "P1 hottest-quartile mean change (pts)": 0.42,
    "P2 hottest-quartile mean change (pts)": 0.50,
    "P1 Spearman change vs heat": 0.25,
    "P2 Spearman change vs heat": -0.02,
    "P1 Moran's I change": 0.28,
    "P2 Moran's I change": 0.33,
    "Expand hexes": 71,
    "Protect hexes": 24,
    "Monitor hexes": 395,
    "hot + low canopy + losing (P2)": 14,
    "hexes with canopy mismatch > 1,000 sq ft": 254,
    "max % change (P1)": 4758,
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def find_project_root(explicit: str | None) -> Path:
    """Use --root if given; otherwise walk up from the script/cwd until data/raw is found."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for start in starts:
        for candidate in [start, *start.parents]:
            if (candidate / "data" / "raw").is_dir():
                return candidate
    raise FileNotFoundError(
        "Could not find a 'data/raw' folder. Run the script from inside the project "
        "or pass --root /path/to/project."
    )


def save_table(df: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def build_weights(gdf: gpd.GeoDataFrame):
    """Queen contiguity, row-standardised (as used for every Moran's I in the deck)."""
    w = Queen.from_dataframe(gdf.reset_index(drop=True), silence_warnings=True)
    w.transform = "r"
    return w


def moran_i(values: pd.Series, w, permutations: int = PERMUTATIONS) -> tuple[float, float]:
    np.random.seed(RANDOM_SEED)
    m = Moran(np.asarray(values, dtype=float), w, permutations=permutations)
    return float(m.I), float(m.p_sim)


def spearman(x, y) -> tuple[float, float]:
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def pearson(x, y) -> tuple[float, float]:
    r, p = stats.pearsonr(x, y)
    return float(r), float(p)


# --------------------------------------------------------------------------- #
# 1. Load and join
# --------------------------------------------------------------------------- #
def load_and_join(raw_dir: Path) -> gpd.GeoDataFrame:
    banner("1. LOAD AND JOIN THE THREE FILES (on hex ID)")

    heat = gpd.read_file(raw_dir / "HEX19_Heat.geojson")
    p1 = gpd.read_file(raw_dir / "HEX19_Land_Tree_Metrics.geojson")
    p2 = gpd.read_file(raw_dir / "HEX24_Land_Tree_Metrics.geojson")

    # HEX24 stores the hex ID under a different column name.
    p2 = p2.rename(columns={"Hexagons_2": "GRID_ID"})

    print(f"HEX19_Heat:               {heat.shape[0]} rows, CRS {heat.crs}")
    print(f"HEX19_Land_Tree_Metrics:  {p1.shape[0]} rows, CRS {p1.crs}")
    print(f"HEX24_Land_Tree_Metrics:  {p2.shape[0]} rows, CRS {p2.crs}")

    # --- ID and geometry consistency (slide 2: "IDs match 1:1", "geometry identical") ---
    ids = [set(d["GRID_ID"]) for d in (heat, p1, p2)]
    ids_match = ids[0] == ids[1] == ids[2]
    print(f"\nHex IDs identical across all three files: {ids_match}")
    if not ids_match:
        raise ValueError("Hex IDs differ between files - cannot join 1:1.")

    p1_a = p1.set_index("GRID_ID").loc[heat["GRID_ID"]]
    p2_a = p2.set_index("GRID_ID").loc[heat["GRID_ID"]]
    heat_geom = heat.set_index("GRID_ID").geometry
    same_p1 = bool(heat_geom.geom_equals_exact(p1_a.geometry, tolerance=1e-6).all())
    same_p2 = bool(heat_geom.geom_equals_exact(p2_a.geometry, tolerance=1e-6).all())
    print(f"Geometry identical (heat vs HEX19 land): {same_p1}")
    print(f"Geometry identical (heat vs HEX24 land): {same_p2}")

    # --- rename / prefix ---
    heat = heat.rename(columns=HEAT_RENAME)

    def prep(land: gpd.GeoDataFrame, prefix: str) -> pd.DataFrame:
        out = land.drop(columns=[c for c in DROP_FROM_LAND_FILES if c in land.columns])
        out = out.rename(columns=CANOPY_RENAME)
        keep = ["GRID_ID"]
        out = out.rename(columns={c: f"{prefix}{c}" for c in out.columns if c not in keep})
        return out

    gdf = (
        heat.merge(prep(p1, "p1_"), on="GRID_ID", validate="1:1")
        .merge(prep(p2, "p2_"), on="GRID_ID", validate="1:1")
    )
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=heat.crs)
    print(f"\nJoined layer: {gdf.shape[0]} hexes x {gdf.shape[1] - 1} attributes")
    print("Prefixes: p1_ = HEX19 land/canopy (period 1), p2_ = HEX24 land/canopy (period 2)")
    return gdf


# --------------------------------------------------------------------------- #
# 2. Data-quality audit
# --------------------------------------------------------------------------- #
def audit(gdf: gpd.GeoDataFrame) -> dict:
    banner("2. DATA-QUALITY AUDIT (slide 2)")
    res: dict = {}

    res["hexes"] = len(gdf)
    res["nulls"] = int(gdf.drop(columns="geometry").isna().sum().sum())
    res["invalid_geoms"] = int((~gdf.geometry.is_valid).sum())
    res["duplicate_ids"] = int(gdf["GRID_ID"].duplicated().sum())
    print(f"Hexes: {res['hexes']} | nulls: {res['nulls']} | invalid geometries: "
          f"{res['invalid_geoms']} | duplicate IDs: {res['duplicate_ids']}")

    # Zero heat = "no data", NOT 0 F.
    zero_any = (gdf[HEAT_COLS] == 0).any(axis=1)
    zero_all = (gdf[HEAT_COLS] == 0).all(axis=1)
    res["no_heat"] = int(zero_any.sum())
    print(f"Hexes with zero heat values: {res['no_heat']} "
          f"(all six measures zero in {int(zero_all.sum())}) -> treated as NO DATA, not 0 F")

    # Internal-consistency checks.
    for p in ("p1_", "p2_"):
        diff = (gdf[f"{p}gain_sqft"] - gdf[f"{p}loss_sqft"] - gdf[f"{p}net_change_sqft"]).abs().max()
        share_sum = gdf[[f"{p}{c}" for c in LANDCOVER_PCT]].sum(axis=1)
        print(f"{p[:2].upper()}: max |Gain - Loss - NetChange| = {diff:.2e} sq ft | "
              f"land-cover shares sum to {share_sum.min():.4f}-{share_sum.max():.4f}%")
        res[f"{p}gain_loss_maxdiff"] = float(diff)

    # Summary statistics of every numeric column.
    desc = gdf.drop(columns="geometry").describe().T
    return {"summary": res, "describe": desc}


# --------------------------------------------------------------------------- #
# 3. Coverage, water, no-data flags and the analysis subset
# --------------------------------------------------------------------------- #
def add_flags(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    banner("3. FLAGS: AREA COVERAGE, WATER, NO-DATA, EXTREME % CHANGE, ANALYSIS SUBSET")
    gdf = gdf.copy()

    full_area = gdf["Shape_Area"].max()  # a complete (un-clipped) hex
    gdf["coverage"] = gdf["Shape_Area"] / full_area
    gdf["is_partial"] = gdf["coverage"] < (1 - PARTIAL_TOL)
    gdf["has_valid_heat"] = (gdf[HEAT_COLS] > 0).all(axis=1)
    gdf["is_water_heavy"] = gdf[WATER_VAR] >= MAX_WATER_PCT

    gdf["in_analysis"] = (
        (gdf["coverage"] >= MIN_COVERAGE - COVERAGE_TOL)
        & gdf["has_valid_heat"]
        & ~gdf["is_water_heavy"]
    )

    # Extreme % change on tiny baselines: keep the raw value, add a capped version and a flag.
    for p in ("p1_", "p2_"):
        raw = gdf[f"{p}pct_change"]
        gdf[f"{p}pct_change_capped"] = raw.clip(upper=PCT_CHANGE_CAP)
        gdf[f"{p}pct_change_extreme"] = (raw > PCT_CHANGE_CAP) | (
            gdf[f"{p}canopy_start_sqft"] < MIN_BASELINE_SQFT
        )

    n = len(gdf)
    print(f"Full hex area (max Shape_Area): {full_area:,.0f} sq ft")
    print(f"Partial hexes (clipped at boundary): {int(gdf['is_partial'].sum())} "
          f"({gdf['is_partial'].mean():.1%})")
    print(f"No-data heat hexes:                 {int((~gdf['has_valid_heat']).sum())}")
    print(f"Water-heavy hexes (>= {MAX_WATER_PCT:.0f}% water): {int(gdf['is_water_heavy'].sum())}")
    print(f"\nWaterfall to the analysis subset (coverage >= {MIN_COVERAGE:.0%}, valid heat, "
          f"water < {MAX_WATER_PCT:.0f}%):")
    cov_ok = gdf["coverage"] >= MIN_COVERAGE - COVERAGE_TOL
    step1 = cov_ok
    step2 = step1 & gdf["has_valid_heat"]
    step3 = step2 & ~gdf["is_water_heavy"]
    print(f"  all hexes                      {n}")
    print(f"  + coverage >= {MIN_COVERAGE:.0%}              {int(step1.sum())}")
    print(f"  + valid heat                   {int(step2.sum())}")
    print(f"  + water < {MAX_WATER_PCT:.0f}%                  {int(step3.sum())}  <- analysis subset")
    near = gdf.loc[(gdf["coverage"] < MIN_COVERAGE) & cov_ok, "GRID_ID"].tolist()
    if near:
        print(f"  note: {near} sit just under 50% coverage and are kept via COVERAGE_TOL={COVERAGE_TOL}")

    print("\nExtreme % change on tiny baselines:")
    for p in ("p1_", "p2_"):
        print(f"  {p[:2].upper()}: max pct_change = {gdf[f'{p}pct_change'].max():,.0f}% | "
              f"flagged hexes = {int(gdf[f'{p}pct_change_extreme'].sum())} "
              f"(capped at {PCT_CHANGE_CAP:.0f}% in *_pct_change_capped; "
              "use pts_change for modelling)")
    return gdf


# --------------------------------------------------------------------------- #
# 4. Reconcile end-of-period-1 vs start-of-period-2 canopy
# --------------------------------------------------------------------------- #
def reconcile_canopy(gdf: gpd.GeoDataFrame, tables: Path) -> dict:
    banner("4. CANOPY RECONCILIATION: end of period 1 vs start of period 2 (slide 7)")
    diff = gdf["p2_canopy_start_sqft"] - gdf["p1_canopy_end_sqft"]
    gdf["canopy_mismatch_sqft"] = diff
    mism = diff.abs() > CANOPY_MISMATCH_SQFT

    print(f"Hexes where |P2 start - P1 end| > {CANOPY_MISMATCH_SQFT:,.0f} sq ft: {int(mism.sum())}")
    print(f"Total canopy: P1 end = {gdf['p1_canopy_end_sqft'].sum() / SQFT_PER_ACRE:,.1f} ac | "
          f"P2 start = {gdf['p2_canopy_start_sqft'].sum() / SQFT_PER_ACRE:,.1f} ac "
          f"(diff {diff.sum() / SQFT_PER_ACRE:+,.1f} ac)")
    print(f"Mismatch: median {diff.median():,.0f} sq ft, mean |diff| {diff.abs().mean():,.0f} sq ft, "
          f"max |diff| {diff.abs().max():,.0f} sq ft")
    print("-> The two files do not chain exactly (different rasters / land-area masks). "
          "Treat period 2 as an independent assessment; do not sum P1 + P2 change per hex.")

    top = gdf.loc[mism, ["GRID_ID", "p1_canopy_end_sqft", "p2_canopy_start_sqft",
                          "canopy_mismatch_sqft"]]
    top = top.reindex(top["canopy_mismatch_sqft"].abs().sort_values(ascending=False).index)
    save_table(top, tables / "04_canopy_mismatch_hexes.csv", index=False)
    return {"n_mismatch": int(mism.sum())}


# --------------------------------------------------------------------------- #
# 5. Heat vs canopy (slide 3)
# --------------------------------------------------------------------------- #
def heat_canopy_association(sub: gpd.GeoDataFrame, w, tables: Path) -> dict:
    banner(f"5. HEAT vs CANOPY - analysis subset (n={len(sub)}) (slide 3)")
    out: dict = {}

    # 5a. Correlation of each of the six heat measures with canopy and impervious cover.
    rows = []
    for h in HEAT_COLS:
        rc, pc = spearman(sub[CANOPY_VAR], sub[h])
        ri, pi = spearman(sub[IMPERV_VAR], sub[h])
        pcr, _ = pearson(sub[CANOPY_VAR], sub[h])
        pir, _ = pearson(sub[IMPERV_VAR], sub[h])
        rows.append({
            "heat_measure": HEAT_LABELS[h],
            "spearman_canopy": rc, "p_canopy": pc, "pearson_canopy": pcr,
            "spearman_impervious": ri, "p_impervious": pi, "pearson_impervious": pir,
        })
    corr = pd.DataFrame(rows).set_index("heat_measure")
    print("\n5a. Correlation of heat measures with canopy % and impervious %")
    print(corr.round(3).to_string())
    save_table(corr, tables / "05a_heat_correlations.csv")
    out["rho_canopy_pm"] = corr.loc[HEAT_LABELS["pm_temp"], "spearman_canopy"]
    out["rho_imperv_pm"] = corr.loc[HEAT_LABELS["pm_temp"], "spearman_impervious"]
    out["rho_canopy_am"] = corr.loc[HEAT_LABELS["am_temp"], "spearman_canopy"]
    out["rho_canopy_pm_hi"] = corr.loc[HEAT_LABELS["pm_hi"], "spearman_canopy"]

    # 5b. Canopy vs impervious collinearity.
    rho_ci, _ = spearman(sub[CANOPY_VAR], sub[IMPERV_VAR])
    r_ci, _ = pearson(sub[CANOPY_VAR], sub[IMPERV_VAR])
    out["rho_canopy_imperv"] = rho_ci
    out["r_canopy_imperv"] = r_ci  # the deck's -0.79 is the Pearson value
    print(f"\n5b. Canopy % vs impervious %: Pearson r = {r_ci:.2f}, Spearman rho = {rho_ci:.2f} "
          "-> their effects are hard to separate")

    # 5c. OLS: afternoon temp ~ canopy % (and ~ canopy % + impervious %).
    y = sub[PRIMARY_HEAT]
    m1 = sm.OLS(y, sm.add_constant(sub[[CANOPY_VAR]])).fit(cov_type="HC3")
    m2 = sm.OLS(y, sm.add_constant(sub[[CANOPY_VAR, IMPERV_VAR]])).fit(cov_type="HC3")
    out["ols_slope_10pts"] = m1.params[CANOPY_VAR] * 10
    out["ols_r2"] = m1.rsquared
    print("\n5c. OLS (HC3 robust SE): afternoon temp ~ canopy %")
    print(f"    slope = {m1.params[CANOPY_VAR]:.4f} F per canopy pt "
          f"({m1.params[CANOPY_VAR] * 10:+.2f} F per +10 pts) | R2 = {m1.rsquared:.3f}")
    print("    OLS (HC3): afternoon temp ~ canopy % + impervious %")
    print(f"    canopy slope = {m2.params[CANOPY_VAR]:+.4f}, impervious slope = "
          f"{m2.params[IMPERV_VAR]:+.4f} | R2 = {m2.rsquared:.3f}")
    X = sm.add_constant(sub[[CANOPY_VAR, IMPERV_VAR]])
    vifs = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"}
    print(f"    VIF: {', '.join(f'{k}={v:.1f}' for k, v in vifs.items())}")
    coef = pd.concat([m1.summary2().tables[1].assign(model="canopy only"),
                      m2.summary2().tables[1].assign(model="canopy + impervious")])
    save_table(coef, tables / "05c_ols_coefficients.csv")

    # OLS residual autocorrelation (motivates the spatial models in section 7).
    I_res, p_res = moran_i(m1.resid, w)
    out["ols_resid_moran"] = I_res
    print(f"    Moran's I of OLS residuals (canopy only) = {I_res:.2f} (p={p_res:.3f}) "
          "-> residuals still spatially autocorrelated")
    sub["ols_resid"] = m1.resid.values

    # 5d. Global Moran's I of heat measures.
    mrows = []
    for h in HEAT_COLS:
        I, p = moran_i(sub[h], w)
        mrows.append({"heat_measure": HEAT_LABELS[h], "morans_I": I, "p_sim": p})
    mdf = pd.DataFrame(mrows).set_index("heat_measure")
    print("\n5d. Global Moran's I (Queen, row-standardised)")
    print(mdf.round(3).to_string())
    save_table(mdf, tables / "05d_moran_heat.csv")
    out["moran_heat"] = mdf.loc[HEAT_LABELS["pm_temp"], "morans_I"]

    # 5e. Heat-quartile profile (Q1 = coolest ... Q4 = hottest) on the analysis subset.
    sub["heat_quartile"] = pd.qcut(sub[PRIMARY_HEAT], 4, labels=["Q1 coolest", "Q2", "Q3", "Q4 hottest"])
    prof = sub.groupby("heat_quartile", observed=True).agg(
        hexes=("GRID_ID", "size"),
        mean_pm_temp=(PRIMARY_HEAT, "mean"),
        canopy_pct=(CANOPY_VAR, "mean"),
        impervious_pct=(IMPERV_VAR, "mean"),
        grass_pct=("p1_Grass_P", "mean"),
        buildings_pct=("p1_Build_P", "mean"),
        roads_pct=("p1_Road_P", "mean"),
        paved_pct=("p1_Paved_P", "mean"),
    )
    print("\n5e. Heat-quartile profile (afternoon temp)")
    print(prof.round(1).to_string())
    save_table(prof, tables / "05e_heat_quartile_profile.csv")
    out["profile"] = prof
    return out


# --------------------------------------------------------------------------- #
# 6. Canopy change (slide 4)
# --------------------------------------------------------------------------- #
def canopy_change(gdf: gpd.GeoDataFrame, sub: gpd.GeoDataFrame, w, tables: Path) -> dict:
    banner("6. CANOPY CHANGE: WHERE GAINED AND LOST (slide 4)")
    out: dict = {}

    # 6a. Citywide totals (all 682 hexes).
    rows = []
    for p, label in (("p1_", "Period 1 (HEX19)"), ("p2_", "Period 2 (HEX24)")):
        land = gdf[f"{p}land_sqft"].sum()
        start = gdf[f"{p}canopy_start_sqft"].sum()
        end = gdf[f"{p}canopy_end_sqft"].sum()
        gain = gdf[f"{p}gain_sqft"].sum()
        loss = gdf[f"{p}loss_sqft"].sum()
        net = gdf[f"{p}net_change_sqft"]
        rows.append({
            "period": label,
            "canopy_start_acres": start / SQFT_PER_ACRE,
            "canopy_end_acres": end / SQFT_PER_ACRE,
            "net_change_acres": (end - start) / SQFT_PER_ACRE,
            "acres_gained": gain / SQFT_PER_ACRE,
            "acres_lost": loss / SQFT_PER_ACRE,
            "churn_acres (gain+loss)": (gain + loss) / SQFT_PER_ACRE,
            "canopy_pct_land_start": 100 * start / land,
            "canopy_pct_land_end": 100 * end / land,
            "hexes_net_gaining": int((net > 0).sum()),
            "hexes_net_losing": int((net < 0).sum()),
            "hexes_no_change": int((net == 0).sum()),
        })
        out[f"{p}start_ac"], out[f"{p}end_ac"] = start / SQFT_PER_ACRE, end / SQFT_PER_ACRE
        out[f"{p}gain_ac"], out[f"{p}loss_ac"] = gain / SQFT_PER_ACRE, loss / SQFT_PER_ACRE
        out[f"{p}n_gain"], out[f"{p}n_loss"] = int((net > 0).sum()), int((net < 0).sum())
    cdf = pd.DataFrame(rows).set_index("period").T
    print("\n6a. Citywide totals (all 682 hexes)")
    print(cdf.round(1).to_string())
    save_table(cdf, tables / "06a_citywide_canopy_change.csv")
    print("   -> Heavy churn, small net change: gain and loss are each ~10x the net.")

    # 6b. Distribution of hex-level change (percentage points), analysis subset.
    print("\n6b. Hex-level canopy change in percentage points (analysis subset)")
    dist = sub[["p1_pts_change", "p2_pts_change"]].describe().T
    print(dist.round(2).to_string())
    save_table(dist, tables / "06b_pts_change_distribution.csv")

    # 6c. Is change targeted at hotter areas? (quartile means, correlation, spatial clustering)
    q4 = sub[PRIMARY_HEAT] >= sub[PRIMARY_HEAT].quantile(0.75)
    rows = []
    for p, label in (("p1_", "Period 1"), ("p2_", "Period 2")):
        r, pv = spearman(sub[f"{p}pts_change"], sub[PRIMARY_HEAT])
        I, pI = moran_i(sub[f"{p}pts_change"], w)
        rows.append({
            "period": label,
            "mean_change_pts_all": sub[f"{p}pts_change"].mean(),
            "mean_change_pts_hottest_quartile": sub.loc[q4, f"{p}pts_change"].mean(),
            "mean_change_pts_other": sub.loc[~q4, f"{p}pts_change"].mean(),
            "spearman_change_vs_heat": r, "p_value": pv,
            "morans_I_change": I, "morans_p": pI,
        })
        out[f"{p}hot_mean"], out[f"{p}rho_heat"], out[f"{p}moran"] = (
            sub.loc[q4, f"{p}pts_change"].mean(), r, I)
    tdf = pd.DataFrame(rows).set_index("period").T
    print("\n6c. Change vs heat (analysis subset)")
    print(tdf.round(3).to_string())
    save_table(tdf, tables / "06c_change_vs_heat.csv")
    print("   -> Period 1 change leans toward hotter hexes; in period 2 it is not targeted at heat.")

    # 6d. Mean change by heat quartile (both periods).
    by_q = sub.groupby("heat_quartile", observed=True)[["p1_pts_change", "p2_pts_change"]].mean()
    print("\n6d. Mean net change (pts) by heat quartile")
    print(by_q.round(2).to_string())
    save_table(by_q, tables / "06d_change_by_heat_quartile.csv")
    return out


# --------------------------------------------------------------------------- #
# 7. Experimenting: local Moran, spatial models, sensitivity (slide 5)
# --------------------------------------------------------------------------- #
def local_moran(sub: gpd.GeoDataFrame, w, tables: Path) -> None:
    banner("7a. LOCAL MORAN'S I - heat hot-spot / cold-spot clusters (slide 5)")
    np.random.seed(RANDOM_SEED)
    lisa = Moran_Local(sub[PRIMARY_HEAT].values.astype(float), w, permutations=PERMUTATIONS,
                       seed=RANDOM_SEED)
    labels = {1: "HH hot spot", 2: "LH", 3: "LL cold spot", 4: "HL"}
    cluster = np.where(lisa.p_sim < 0.05, [labels[q] for q in lisa.q], "Not significant")
    sub["lisa_cluster"] = cluster
    sub["lisa_I"] = lisa.Is
    sub["lisa_p"] = lisa.p_sim
    summary = sub["lisa_cluster"].value_counts().rename("hexes").to_frame()
    print(summary.to_string())
    save_table(summary, tables / "07a_lisa_clusters.csv")

    hh = sub["lisa_cluster"] == "HH hot spot"
    ll = sub["lisa_cluster"] == "LL cold spot"
    prof = sub.assign(group=np.where(hh, "HH hot spot", np.where(ll, "LL cold spot", "other"))) \
        .groupby("group")[[PRIMARY_HEAT, CANOPY_VAR, IMPERV_VAR, "p2_pts_change"]].mean()
    print("\nMean profile by cluster type")
    print(prof.round(2).to_string())


def spatial_models(sub: gpd.GeoDataFrame, tables: Path) -> None:
    banner("7b. SPATIAL LAG AND ERROR MODELS (slide 5)")
    if not HAS_SPREG:
        print("spreg is not installed - skipping (pip install spreg).")
        return

    # ML spatial models need a connected-enough W: drop hexes with no neighbours.
    w_full = build_weights(sub)
    keep = [i for i in range(len(sub)) if i not in set(w_full.islands)]
    s = sub.reset_index(drop=True).iloc[keep].reset_index(drop=True)
    w = build_weights(s)
    print(f"Using {len(s)} hexes ({len(w_full.islands)} island hex dropped).")

    y = s[[PRIMARY_HEAT]].values
    X = s[[CANOPY_VAR]].values
    ols = spreg.OLS(y, X, w=w, spat_diag=True, moran=True, name_y=PRIMARY_HEAT, name_x=[CANOPY_VAR])
    rows = [{"model": "OLS", "canopy_coef": ols.betas[1][0], "spatial_param": np.nan,
             "pseudo_R2": ols.r2, "AIC": ols.aic, "resid_moran_I": ols.moran_res[0]}]
    print(f"OLS:      canopy coef = {ols.betas[1][0]:+.4f} | R2 = {ols.r2:.3f} | AIC = {ols.aic:.1f} | "
          f"Moran(resid) = {ols.moran_res[0]:.3f}")
    print(f"          Lagrange multiplier lag p = {ols.lm_lag[1]:.4g}, error p = {ols.lm_error[1]:.4g}")

    for name, cls, attr in (("Spatial lag", spreg.ML_Lag, "rho"), ("Spatial error", spreg.ML_Error, "lam")):
        try:
            m = cls(y, X, w=w, name_y=PRIMARY_HEAT, name_x=[CANOPY_VAR])
            I_res, _ = moran_i(pd.Series(np.asarray(m.u).ravel()), w, permutations=199)
            rows.append({"model": name, "canopy_coef": m.betas[1][0],
                         "spatial_param": getattr(m, attr), "pseudo_R2": m.pr2,
                         "AIC": m.aic, "resid_moran_I": I_res})
            print(f"{name:<13} canopy coef = {m.betas[1][0]:+.4f} | {attr} = {getattr(m, attr):.3f} | "
                  f"pseudo-R2 = {m.pr2:.3f} | AIC = {m.aic:.1f} | Moran(resid) = {I_res:.3f}")
        except Exception as exc:  # numerical failures happen with clipped / island hexes
            print(f"{name}: failed ({exc})")
    save_table(pd.DataFrame(rows).set_index("model"), tables / "07b_spatial_models.csv")


def filter_sensitivity(gdf: gpd.GeoDataFrame, tables: Path) -> None:
    banner("7c. SENSITIVITY TO THE AREA-COVERAGE AND WATER FILTERS (slide 5)")
    rows = []
    for cov_min in (0.0, 0.25, 0.50, 0.75, 0.90):
        for water_max in (10, 25, 50, 100.01):
            m = (
                (gdf["coverage"] >= cov_min - COVERAGE_TOL)
                & gdf["has_valid_heat"]
                & (gdf[WATER_VAR] < water_max)
            )
            s = gdf.loc[m].reset_index(drop=True)
            if len(s) < 30:
                continue
            w = build_weights(s)
            rho, _ = spearman(s[CANOPY_VAR], s[PRIMARY_HEAT])
            fit = sm.OLS(s[PRIMARY_HEAT], sm.add_constant(s[[CANOPY_VAR]])).fit()
            I, _ = moran_i(s[PRIMARY_HEAT], w, permutations=99)
            rows.append({
                "min_coverage": cov_min, "max_water_pct": min(water_max, 100),
                "n_hexes": len(s), "spearman_canopy_vs_pm_temp": rho,
                "ols_slope_per_10pts": fit.params[CANOPY_VAR] * 10, "ols_R2": fit.rsquared,
                "morans_I_heat": I,
            })
    sens = pd.DataFrame(rows)
    print(sens.round(3).to_string(index=False))
    save_table(sens, tables / "07c_filter_sensitivity.csv", index=False)
    print(f"\nrho ranges {sens['spearman_canopy_vs_pm_temp'].min():.2f} to "
          f"{sens['spearman_canopy_vs_pm_temp'].max():.2f} across {len(sens)} filter combinations.")


# --------------------------------------------------------------------------- #
# 8. Planned analyses (optional: --planned)
# --------------------------------------------------------------------------- #
def planned_analyses(sub: gpd.GeoDataFrame, tables: Path) -> None:
    banner("8. PLANNED ANALYSES (slide 5) - random forest, change models, hex-size sensitivity")

    # 8a. Random forest: non-linear importance of land-cover classes for afternoon temperature.
    if HAS_SKLEARN:
        feats = ["p1_Can_P", "p1_Grass_P", "p1_Soil_P", "p1_Build_P", "p1_Road_P", "p1_Paved_P"]
        X, y = sub[feats], sub[PRIMARY_HEAT]
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, oob_score=True,
                                   random_state=RANDOM_SEED, n_jobs=-1).fit(X, y)
        perm = permutation_importance(rf, X, y, n_repeats=20, random_state=RANDOM_SEED, n_jobs=-1)
        imp = pd.DataFrame({"impurity_importance": rf.feature_importances_,
                            "permutation_importance": perm.importances_mean}, index=feats)
        imp = imp.sort_values("permutation_importance", ascending=False)
        print(f"\n8a. Random forest on afternoon temp - OOB R2 = {rf.oob_score_:.3f}")
        print(imp.round(3).to_string())
        print("    (water share is omitted: the subset excludes water-heavy hexes; shares sum to 100%, "
              "so importances are shared among correlated classes.)")
        save_table(imp, tables / "08a_random_forest_importance.csv")
    else:
        print("scikit-learn not installed - skipping random forest.")

    # 8b. Period-over-period change models.
    rows = []
    for p, label in (("p1_", "Period 1"), ("p2_", "Period 2")):
        Xc = sub[[PRIMARY_HEAT, f"{p}canopy_start_pct"]]
        fit = sm.OLS(sub[f"{p}pts_change"], sm.add_constant(Xc)).fit(cov_type="HC3")
        for term in Xc.columns:
            rows.append({"period": label, "term": term, "coef": fit.params[term],
                         "p_value": fit.pvalues[term], "R2": fit.rsquared})
    cm = pd.DataFrame(rows)
    print("\n8b. Change in canopy (pts) ~ afternoon temp + starting canopy %")
    print(cm.round(4).to_string(index=False))
    save_table(cm, tables / "08b_change_models.csv", index=False)

    # 8c. Hex-size sensitivity: aggregate hexes into coarser square cells.
    base = np.sqrt(sub["Shape_Area"].median())
    cent = sub.geometry.centroid
    rows = []
    for mult in (1.0, 1.5, 2.0, 3.0):
        size = base * mult
        cell = (np.floor(cent.x / size).astype(int).astype(str) + "_"
                + np.floor(cent.y / size).astype(int).astype(str))
        tmp = sub.assign(cell=cell.values, w_area=sub["p1_Total_A"])
        agg = tmp.groupby("cell").apply(lambda d: pd.Series({
            "pm_temp": np.average(d[PRIMARY_HEAT], weights=d["w_area"]),
            "canopy": np.average(d[CANOPY_VAR], weights=d["w_area"]),
            "n_hex": len(d)}), include_groups=False)
        rho, _ = spearman(agg["canopy"], agg["pm_temp"])
        fit = sm.OLS(agg["pm_temp"], sm.add_constant(agg[["canopy"]])).fit()
        rows.append({"cell_size_vs_hex": mult, "cells": len(agg), "spearman": rho,
                     "ols_slope_per_10pts": fit.params["canopy"] * 10, "R2": fit.rsquared})
    hs = pd.DataFrame(rows)
    print("\n8c. Hex-size (MAUP) sensitivity - area-weighted aggregation to coarser cells")
    print(hs.round(3).to_string(index=False))
    save_table(hs, tables / "08c_hex_size_sensitivity.csv", index=False)


# --------------------------------------------------------------------------- #
# 9. Screening tiers (slide 6)
# --------------------------------------------------------------------------- #
def screening_tiers(gdf: gpd.GeoDataFrame, sub: gpd.GeoDataFrame, tables: Path) -> dict:
    banner("9. SCREENING TOOL v0: EXPAND / PROTECT / MONITOR (slide 6)")
    hot = sub[PRIMARY_HEAT] >= sub[PRIMARY_HEAT].quantile(0.75)
    low_canopy = sub[CANOPY_VAR] <= sub[CANOPY_VAR].quantile(0.25)
    losing_p2 = sub["p2_net_change_sqft"] < 0

    tier = np.select(
        [hot & low_canopy, hot & ~low_canopy & losing_p2],
        ["Expand", "Protect"],
        default="Monitor",
    )
    sub["tier"] = tier
    sub["hot_lowcanopy_losing"] = hot & low_canopy & losing_p2

    counts = sub["tier"].value_counts().reindex(["Expand", "Protect", "Monitor"])
    print("Rule v0:")
    print("  Expand  = hottest-quartile afternoon temp AND lowest-quartile canopy")
    print("  Protect = hot, NOT low-canopy, with net canopy loss in period 2")
    print("  Monitor = everything else in the analysis subset")
    print(f"\nThresholds: afternoon temp >= {sub[PRIMARY_HEAT].quantile(0.75):.2f} F | "
          f"canopy <= {sub[CANOPY_VAR].quantile(0.25):.1f}%")
    print(counts.to_string())
    n_hot_low_lose = int(sub["hot_lowcanopy_losing"].sum())
    print(f"\nHexes that are hot, low-canopy AND still losing canopy in period 2: {n_hot_low_lose}")

    prof = sub.groupby("tier")[[PRIMARY_HEAT, CANOPY_VAR, IMPERV_VAR, "p2_pts_change"]].mean() \
        .reindex(["Expand", "Protect", "Monitor"])
    print("\nTier profile (means)")
    print(prof.round(2).to_string())
    save_table(prof, tables / "09_tier_profile.csv")

    # Ranked hex table (planned output on slide 6).
    ranked = sub.copy()
    ranked["heat_rank"] = ranked[PRIMARY_HEAT].rank(ascending=False, method="min").astype(int)
    ranked["canopy_rank_low_to_high"] = ranked[CANOPY_VAR].rank(method="min").astype(int)
    ranked["priority_score"] = (ranked[PRIMARY_HEAT].rank(pct=True)
                                + (1 - ranked[CANOPY_VAR].rank(pct=True)))
    cols = ["GRID_ID", "tier", "heat_rank", "canopy_rank_low_to_high", "priority_score",
            PRIMARY_HEAT, CANOPY_VAR, IMPERV_VAR,
            "p1_gain_sqft", "p1_loss_sqft", "p1_pts_change",
            "p2_gain_sqft", "p2_loss_sqft", "p2_pts_change", "hot_lowcanopy_losing"]
    ranked = ranked[cols].sort_values(["tier", "priority_score"], ascending=[True, False])
    save_table(ranked, tables / "09_ranked_hex_table.csv", index=False)
    return {"counts": counts.to_dict(), "n_hot_low_lose": n_hot_low_lose}


# --------------------------------------------------------------------------- #
# 10. Figures
# --------------------------------------------------------------------------- #
def make_figures(gdf: gpd.GeoDataFrame, sub: gpd.GeoDataFrame, figs: Path) -> None:
    banner("10. FIGURES")
    figs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figs / name, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {name}")

    def base_map(ax, title):
        gdf.plot(ax=ax, color="#e6e6e6", edgecolor="white", linewidth=0.2)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()

    # 1. Coverage & no-data audit
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(gdf["coverage"], bins=40, color="#4c78a8")
    axes[0].axvline(MIN_COVERAGE, color="crimson", ls="--", label=f"{MIN_COVERAGE:.0%} threshold")
    axes[0].set(title="Hex area coverage (1 = complete hex)", xlabel="coverage", ylabel="hexes")
    axes[0].legend()
    flags = pd.Series({
        "Partial (clipped)": int(gdf["is_partial"].sum()),
        "No heat data": int((~gdf["has_valid_heat"]).sum()),
        "Water >= 50%": int(gdf["is_water_heavy"].sum()),
        "Excluded (any)": int((~gdf["in_analysis"]).sum()),
        "Analysis subset": int(gdf["in_analysis"].sum()),
    })
    axes[1].barh(flags.index, flags.values, color=["#9ecae9", "#f58518", "#72b7b2", "#bab0ac", "#54a24b"])
    for i, v in enumerate(flags.values):
        axes[1].text(v + 5, i, str(v), va="center")
    axes[1].set(title="Data-quality flags", xlabel="hexes")
    save(fig, "fig01_data_quality.png")

    # 2. Heat distributions
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
    for ax, h in zip(axes.ravel(), HEAT_COLS):
        ax.hist(gdf.loc[gdf["has_valid_heat"], h], bins=30, color="#e45756", alpha=0.85)
        ax.set(title=HEAT_LABELS[h], xlabel="F", ylabel="hexes")
    save(fig, "fig02_heat_distributions.png")

    # 3. Correlation heat-map
    cols = HEAT_COLS + [CANOPY_VAR, IMPERV_VAR, "p1_Grass_P", "p1_Build_P", "p1_Road_P",
                        "p1_Paved_P", "p1_pts_change", "p2_pts_change"]
    corr = sub[cols].corr(method="spearman")
    labels = [HEAT_LABELS.get(c, c.replace("p1_", "").replace("_P", " %")) for c in cols]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.set_title(f"Spearman correlation matrix (n={len(sub)})")
    fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, "fig03_correlation_matrix.png")

    # 4. Scatter: canopy / impervious vs afternoon temp
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, v, lab, c in ((axes[0], CANOPY_VAR, "Canopy %", "#54a24b"),
                          (axes[1], IMPERV_VAR, "Impervious %", "#7f7f7f")):
        ax.scatter(sub[v], sub[PRIMARY_HEAT], s=10, alpha=0.5, color=c)
        fit = sm.OLS(sub[PRIMARY_HEAT], sm.add_constant(sub[[v]])).fit()
        xs = np.linspace(sub[v].min(), sub[v].max(), 50)
        ax.plot(xs, fit.params["const"] + fit.params[v] * xs, color="black", lw=1.5)
        rho, _ = spearman(sub[v], sub[PRIMARY_HEAT])
        ax.set(xlabel=lab, ylabel="Afternoon temp (F)",
               title=f"rho = {rho:.2f} | R2 = {fit.rsquared:.2f} | slope/10 pts = {fit.params[v] * 10:+.2f} F")
    save(fig, "fig04_scatter_heat_vs_cover.png")

    # 5. Heat-quartile profile
    prof = sub.groupby("heat_quartile", observed=True)[[CANOPY_VAR, IMPERV_VAR]].mean()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    prof.plot.bar(ax=ax, color=["#54a24b", "#7f7f7f"], rot=0)
    ax.set(ylabel="mean % of hex", xlabel="", title="Canopy and impervious cover by heat quartile")
    ax.legend(["Canopy %", "Impervious %"])
    save(fig, "fig05_heat_quartile_profile.png")

    # 6. Core maps
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, ttl, cmap) in zip(axes, [(PRIMARY_HEAT, "Afternoon temp (F)", "YlOrRd"),
                                            (CANOPY_VAR, "Canopy % (HEX19)", "Greens"),
                                            (IMPERV_VAR, "Impervious % (HEX19)", "Greys")]):
        base_map(ax, ttl)
        sub.plot(column=col, ax=ax, cmap=cmap, legend=True, legend_kwds={"shrink": 0.6},
                 edgecolor="white", linewidth=0.2)
    save(fig, "fig06_maps_heat_canopy_impervious.png")

    # 7. Change maps + distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, ttl) in zip(axes[:2], [("p1_pts_change", "Canopy change, period 1 (pts)"),
                                         ("p2_pts_change", "Canopy change, period 2 (pts)")]):
        base_map(ax, ttl)
        lim = float(np.nanpercentile(np.abs(sub[col]), 98))
        sub.plot(column=col, ax=ax, cmap="BrBG", vmin=-lim, vmax=lim, legend=True,
                 legend_kwds={"shrink": 0.6}, edgecolor="white", linewidth=0.2)
    axes[2].hist(sub["p1_pts_change"], bins=40, alpha=0.6, label="Period 1", color="#4c78a8")
    axes[2].hist(sub["p2_pts_change"], bins=40, alpha=0.6, label="Period 2", color="#f58518")
    axes[2].axvline(0, color="black", lw=0.8)
    axes[2].set(title="Hex-level change (pts)", xlabel="percentage points", ylabel="hexes")
    axes[2].legend()
    save(fig, "fig07_canopy_change.png")

    # 8. Gain / loss by period
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = {}
    for p, lab in (("p1_", "Period 1"), ("p2_", "Period 2")):
        data[lab] = {"Gained": gdf[f"{p}gain_sqft"].sum() / SQFT_PER_ACRE,
                     "Lost": -gdf[f"{p}loss_sqft"].sum() / SQFT_PER_ACRE,
                     "Net": gdf[f"{p}net_change_sqft"].sum() / SQFT_PER_ACRE}
    pd.DataFrame(data).T.plot.bar(ax=ax, color=["#54a24b", "#e45756", "#4c78a8"], rot=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(ylabel="acres", title="Canopy gained, lost and net change (all hexes)")
    save(fig, "fig08_gain_loss_by_period.png")

    # 9. Change vs heat
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (p, lab) in zip(axes, (("p1_", "Period 1"), ("p2_", "Period 2"))):
        ax.scatter(sub[PRIMARY_HEAT], sub[f"{p}pts_change"], s=10, alpha=0.5, color="#4c78a8")
        ax.axhline(0, color="black", lw=0.8)
        rho, _ = spearman(sub[PRIMARY_HEAT], sub[f"{p}pts_change"])
        ax.set(xlabel="Afternoon temp (F)", ylabel="Canopy change (pts)",
               title=f"{lab}: rho = {rho:+.2f}")
    save(fig, "fig09_change_vs_heat.png")

    # 10. LISA map
    if "lisa_cluster" in sub:
        colors = {"HH hot spot": "#d73027", "LL cold spot": "#4575b4", "LH": "#91bfdb",
                  "HL": "#fc8d59", "Not significant": "#f0f0f0"}
        fig, ax = plt.subplots(figsize=(7, 7))
        base_map(ax, "Local Moran's I - afternoon temperature (p < 0.05)")
        for k, c in colors.items():
            part = sub[sub["lisa_cluster"] == k]
            if len(part):
                part.plot(ax=ax, color=c, edgecolor="white", linewidth=0.2, label=f"{k} ({len(part)})")
        ax.legend(loc="lower left", frameon=False)
        save(fig, "fig10_lisa_clusters.png")

    # 11. Tier map
    if "tier" in sub:
        colors = {"Expand": "#d73027", "Protect": "#1a9850", "Monitor": "#bdbdbd"}
        fig, ax = plt.subplots(figsize=(7, 7))
        base_map(ax, "Screening tiers (rule v0)")
        for k, c in colors.items():
            part = sub[sub["tier"] == k]
            part.plot(ax=ax, color=c, edgecolor="white", linewidth=0.2, label=f"{k} ({len(part)})")
        ax.legend(loc="lower left", frameon=False)
        save(fig, "fig11_screening_tiers.png")


# --------------------------------------------------------------------------- #
# 11. Deck check
# --------------------------------------------------------------------------- #
def deck_check(values: dict, out_path: Path) -> None:
    banner("11. DECK CHECK - computed values vs. numbers quoted in the slides")
    rows = []
    for label, deck_val in DECK.items():
        got = values.get(label)
        if got is None:
            continue
        # Compare at the precision the deck quotes.
        if isinstance(deck_val, int) or float(deck_val).is_integer():
            ok = round(got) == int(deck_val)
        else:
            decimals = len(str(deck_val).split(".")[-1])
            ok = abs(round(got, decimals) - deck_val) < 10 ** (-decimals) * 0.51
        rows.append({"metric": label, "deck": deck_val, "computed": round(float(got), 3),
                     "match": "OK" if ok else "CHECK"})
    chk = pd.DataFrame(rows)
    print(chk.to_string(index=False))
    save_table(chk, out_path, index=False)
    n_bad = int((chk["match"] == "CHECK").sum())
    print(f"\n{len(chk) - n_bad}/{len(chk)} deck numbers reproduced"
          + (f"; {n_bad} to review (see rows marked CHECK)." if n_bad else "."))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="project folder containing data/raw (default: auto-detect)")
    ap.add_argument("--planned", action="store_true",
                    help="also run the 'planned' analyses (random forest, change models, hex-size)")
    ap.add_argument("--no-figures", action="store_true", help="skip figure generation")
    args = ap.parse_args()

    root = find_project_root(args.root)
    raw_dir = root / "data" / "raw"
    out_dir = root / "outputs" / "eda"
    tables, figs = out_dir / "tables", out_dir / "figures"
    proc_dir = root / "data" / "processed"
    for d in (tables, figs, proc_dir):
        d.mkdir(parents=True, exist_ok=True)
    print(f"Project root: {root}")

    # 1-4: cleaning
    gdf = load_and_join(raw_dir)
    aud = audit(gdf)
    save_table(aud["describe"], tables / "02_numeric_summary.csv")
    gdf = add_flags(gdf)
    recon = reconcile_canopy(gdf, tables)

    sub = gdf.loc[gdf["in_analysis"]].copy().reset_index(drop=True)
    w = build_weights(sub)
    print(f"\nAnalysis subset: {len(sub)} hexes | Queen contiguity islands: {len(w.islands)}")

    # 5-6: core findings
    assoc = heat_canopy_association(sub, w, tables)
    chg = canopy_change(gdf, sub, w, tables)

    # 7: experiments
    local_moran(sub, w, tables)
    spatial_models(sub, tables)
    filter_sensitivity(gdf, tables)

    # 8: planned
    if args.planned:
        planned_analyses(sub, tables)

    # 9: tiers
    tiers = screening_tiers(gdf, sub, tables)

    # Write the joined layer back (full 682 hexes, with analysis columns merged in).
    extra = [c for c in ("heat_quartile", "ols_resid", "lisa_cluster", "lisa_I", "lisa_p", "tier",
                         "hot_lowcanopy_losing") if c in sub.columns]
    out_gdf = gdf.merge(sub[["GRID_ID", *extra]].assign(
        heat_quartile=lambda d: d["heat_quartile"].astype(str)), on="GRID_ID", how="left")
    out_gdf["tier"] = out_gdf["tier"].fillna("Excluded")
    out_gdf.to_file(proc_dir / "hex_analysis.gpkg", driver="GPKG")
    print(f"\nSaved joined layer -> {proc_dir / 'hex_analysis.gpkg'}")

    if not args.no_figures:
        make_figures(gdf, sub, figs)

    # 11: compare with deck
    values = {
        "hexes per file": aud["summary"]["hexes"],
        "no-data (zero heat) hexes": aud["summary"]["no_heat"],
        "% partial hexes": 100 * gdf["is_partial"].mean(),
        "analysis subset n": len(sub),
        "Spearman canopy% vs pm temp": assoc["rho_canopy_pm"],
        "Spearman impervious% vs pm temp": assoc["rho_imperv_pm"],
        "OLS slope per +10 pts canopy (F)": assoc["ols_slope_10pts"],
        "OLS R2": assoc["ols_r2"],
        "Moran's I heat (pm temp)": assoc["moran_heat"],
        "Spearman canopy% vs am temp": assoc["rho_canopy_am"],
        "Spearman canopy% vs pm heat index": assoc["rho_canopy_pm_hi"],
        "Pearson canopy% vs impervious%": assoc["r_canopy_imperv"],
        "P1 canopy acres start": chg["p1_start_ac"],
        "P1 canopy acres end": chg["p1_end_ac"],
        "P2 canopy acres end": chg["p2_end_ac"],
        "P1 acres gained": chg["p1_gain_ac"],
        "P1 acres lost": chg["p1_loss_ac"],
        "P2 acres gained": chg["p2_gain_ac"],
        "P2 acres lost": chg["p2_loss_ac"],
        "P1 hexes net gaining": chg["p1_n_gain"],
        "P1 hexes net losing": chg["p1_n_loss"],
        "P2 hexes net gaining": chg["p2_n_gain"],
        "P2 hexes net losing": chg["p2_n_loss"],
        "P1 hottest-quartile mean change (pts)": chg["p1_hot_mean"],
        "P2 hottest-quartile mean change (pts)": chg["p2_hot_mean"],
        "P1 Spearman change vs heat": chg["p1_rho_heat"],
        "P2 Spearman change vs heat": chg["p2_rho_heat"],
        "P1 Moran's I change": chg["p1_moran"],
        "P2 Moran's I change": chg["p2_moran"],
        "Expand hexes": tiers["counts"]["Expand"],
        "Protect hexes": tiers["counts"]["Protect"],
        "Monitor hexes": tiers["counts"]["Monitor"],
        "hot + low canopy + losing (P2)": tiers["n_hot_low_lose"],
        "hexes with canopy mismatch > 1,000 sq ft": recon["n_mismatch"],
        "max % change (P1)": gdf["p1_pct_change"].max(),
    }
    deck_check(values, out_dir / "deck_check.csv")

    banner("DONE")
    print(f"Tables:  {tables}\nFigures: {figs}\nLayer:   {proc_dir / 'hex_analysis.gpkg'}")


if __name__ == "__main__":
    main()
