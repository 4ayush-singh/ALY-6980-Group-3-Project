"""analysis.py - produces every number marked [__] in the presentation.
Run AFTER prep.py:   python analysis.py
Writes results/slide_numbers.txt, results/*.csv
"""
import os, json, warnings, itertools
import numpy as np, pandas as pd, geopandas as gpd
import statsmodels.api as sm
from esda.moran import Moran
from libpysal.weights import KNN
import spreg
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(42)
OUT = []
def say(s=""):
    print(s); OUT.append(s)

# ------------------------------------------------------------------ load + frame
g = gpd.read_file("data/clean/hex_master.geojson")
raw = gpd.read_file("data/raw/HEX19_Land_Tree_Metrics.geojson").drop(columns="geometry")
LC = ["Can_P", "Grass_P", "Soil_P", "Water_P", "Build_P", "Road_P"]       # Paved_P = reference class (shares sum to ~100)
g = g.merge(raw[["GRID_ID"] + LC + ["Paved_P"]], on="GRID_ID")
s = g[g.in_subset].reset_index(drop=True)
s_m = s.to_crs(2249)                                                       # feet, for centroids
xy = np.c_[s_m.geometry.centroid.x, s_m.geometry.centroid.y]
w = KNN.from_array(xy, k=6); w.transform = "r"                              # k-nearest weights: no islands
y = s[["pm_T"]].values
X = s[LC].values
say(f"Screening subset n = {len(s)}   outcome = afternoon temperature (pm_T)")

# ------------------------------------------------------------------ SLIDE 6a: OLS baseline + residual Moran's I
ols = spreg.OLS(y, X, w=w, spat_diag=True, moran=True, name_y="pm_T", name_x=LC)
mi = Moran(np.asarray(ols.u).ravel(), w, permutations=999)
say("\n=== SLIDE 6: OLS baseline ===")
say(f"R2 = {ols.r2:.3f} | adj R2 = {ols.ar2:.3f} | AIC = {ols.aic:.1f}")
for n_, b_ in zip(ols.name_x, ols.betas.ravel()): say(f"   {n_:10s} {b_: .4f}")
say(f"Residual Moran's I = {mi.I:.3f}  (permutation p = {mi.p_sim:.4f})")
say(f"LM-lag = {ols.lm_lag[0]:.1f} (p={ols.lm_lag[1]:.4f}) | LM-error = {ols.lm_error[0]:.1f} (p={ols.lm_error[1]:.4f})")
say(f"Robust LM-lag = {ols.rlm_lag[0]:.1f} (p={ols.rlm_lag[1]:.4f}) | Robust LM-error = {ols.rlm_error[0]:.1f} (p={ols.rlm_error[1]:.4f})")
Xc = sm.add_constant(s[LC])
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
say("VIFs: " + ", ".join(f"{c}={variance_inflation_factor:.1f}" for c, variance_inflation_factor in
                         zip(LC, [vif(Xc.values, i + 1) for i in range(len(LC))])))

# ------------------------------------------------------------------ SLIDE 6b: spatial alternatives
lag = spreg.ML_Lag(y, X, w=w, name_y="pm_T", name_x=LC)
err = spreg.ML_Error(y, X, w=w, name_y="pm_T", name_x=LC)
res = {}
for nm, mdl, par in [("Spatial lag", lag, "rho"), ("Spatial error", err, "lambda")]:
    u = np.asarray(mdl.e_filtered if par == "lambda" else mdl.u).ravel()   # spatially filtered residuals
    m2 = Moran(u, w, permutations=999)
    p = float(mdl.rho if par == "rho" else mdl.lam)
    res[nm] = dict(aic=mdl.aic, pseudo_r2=float(np.ravel(mdl.pr2)[0]), par=p, moran=m2.I, p=m2.p_sim)
say("\n=== SLIDE 6: spatial alternatives ===")
say(f"OLS            AIC {ols.aic:.1f}   residual Moran's I {mi.I:.3f}")
for nm, r in res.items():
    say(f"{nm:14s} AIC {r['aic']:.1f}   pseudo-R2 {r['pseudo_r2']:.3f}   {'rho' if nm=='Spatial lag' else 'lambda'} = {r['par']:.3f}   residual Moran's I {r['moran']:.3f} (p={r['p']:.3f})")
say("   Lower AIC = better. Use whichever model has the lower AIC and the smaller residual Moran's I.")
say("   Canopy coefficient: OLS %.4f | lag %.4f | error %.4f (deg F per +1 pt canopy share, holding other classes)" %
    (ols.betas.ravel()[1], lag.betas.ravel()[1], err.betas.ravel()[1]))

# ------------------------------------------------------------------ SLIDE 6c: geographically separated validation
def fit_pred(tr, te):
    m = sm.OLS(y[tr].ravel(), sm.add_constant(X[tr])).fit()
    return m.predict(sm.add_constant(X[te], has_constant="add"))
def score(yt, yp, ybar):
    return np.sqrt(np.mean((yt - yp) ** 2)), 1 - np.sum((yt - yp) ** 2) / np.sum((yt - ybar) ** 2)
K = 5
blk = KMeans(K, n_init=10, random_state=0).fit_predict(xy)       # contiguous geographic blocks
dist = lambda a, b: np.sqrt(((xy[a][:, None, :] - xy[b][None, :, :]) ** 2).sum(-1))
rows = []
for b in range(K):
    te = np.where(blk == b)[0]; tr_all = np.where(blk != b)[0]
    buf = dist(tr_all, te).min(axis=1) > 3000                    # 3,000 ft buffer around held-out block
    tr = tr_all[buf]
    yp = fit_pred(tr, te)
    rmse, r2 = score(y[te].ravel(), yp, y[tr].mean())
    rows.append(dict(block=b, n_test=len(te), n_train=len(tr), rmse=rmse, r2=r2,
                     rmse_mean_baseline=np.sqrt(np.mean((y[te].ravel() - y[tr].mean()) ** 2))))
bt = pd.DataFrame(rows)
# random 5-fold for comparison (shows how optimistic random splits are)
idx = rng.permutation(len(s)); folds = np.array_split(idx, K); rr = []
for f in folds:
    tr = np.setdiff1d(idx, f); rr.append(score(y[f].ravel(), fit_pred(tr, f), y[tr].mean()))
say("\n=== SLIDE 6: validation ===")
say(bt.round(3).to_string(index=False))
say(f"Spatial-block CV (3,000 ft buffer):  mean RMSE = {bt.rmse.mean():.3f} F | mean R2 = {bt.r2.mean():.3f} | mean-only baseline RMSE = {bt.rmse_mean_baseline.mean():.3f}")
say(f"Random 5-fold CV (for contrast):     mean RMSE = {np.mean([r[0] for r in rr]):.3f} F | mean R2 = {np.mean([r[1] for r in rr]):.3f}")
bt.to_csv("results/block_cv.csv", index=False)

# ------------------------------------------------------------------ SLIDE 9a: redundancy / double counting
crit = pd.DataFrame({"heat": s.pm_T, "low_canopy": -s.canopy_pct_2019, "impervious": s.imperv_pct_2019,
                     "canopy_loss_2019_24": -s.p2_net_pts})
corr = crit.corr(method="spearman")
z = (crit - crit.mean()) / crit.std()
pca = PCA().fit(z)
say("\n=== SLIDE 9: do the criteria count one pattern twice? ===")
say("Spearman correlation between criteria:\n" + corr.round(2).to_string())
say("PCA explained variance: " + ", ".join(f"PC{i+1}={v:.0%}" for i, v in enumerate(pca.explained_variance_ratio_)))
say("PC1 loadings: " + ", ".join(f"{c}={l:+.2f}" for c, l in zip(crit.columns, pca.components_[0])))
corr.round(3).to_csv("results/criteria_correlation.csv")
# same pattern counted twice if heat, low canopy and impervious all load on PC1 with corr > 0.7

# ------------------------------------------------------------------ SLIDE 9b: cutoff x heat-measure sensitivity -> stable core
HEAT = ["pm_T", "pm_HI", "am_T", "am_HI", "ev_T", "ev_HI"]
canopy, loss = s.canopy_pct_2019.values, (s.p2_net_sqft < 0).values
settings, expand_ct, protect_ct = [], [], []
E = []
for hc, hq, lq in itertools.product(HEAT, [70, 75, 80], [20, 25, 30]):
    hot = s[hc].values >= np.quantile(s[hc], hq / 100)
    low = canopy <= np.quantile(canopy, lq / 100)
    e, p = hot & low, hot & ~low & loss
    E.append(e); settings.append((hc, hq, lq)); expand_ct.append(e.sum()); protect_ct.append(p.sum())
E = np.array(E)
freq = E.mean(axis=0)
s["expand_share_of_settings"] = freq
stable_all = int((freq == 1).sum())
stable_pm = int(E[[i for i, t in enumerate(settings) if t[0] == "pm_T"]].all(axis=0).sum())
stable_90 = int((freq >= 0.9).sum())
say("\n=== SLIDE 9 + 12: sensitivity and stable core ===")
say(f"{len(settings)} settings tested (6 heat measures x hot cut-off 70/75/80 x low-canopy cut-off 20/25/30)")
say(f"Expand count range across settings: {min(expand_ct)} to {max(expand_ct)} | Protect range: {min(protect_ct)} to {max(protect_ct)}")
say(f"Hexes Expand in ALL {len(settings)} settings: {stable_all}")
say(f"Hexes Expand in all 9 afternoon-temperature settings: {stable_pm}")
say(f"Hexes Expand in at least 90% of settings: {stable_90}")
by_m = pd.DataFrame(settings, columns=["measure", "hot_q", "low_q"]).assign(expand=expand_ct, protect=protect_ct)
by_m.to_csv("results/sensitivity_grid.csv", index=False)
say("Expand by heat measure at 75/25: " + ", ".join(f"{m}={int(r.expand)}" for m, r in
    by_m[(by_m.hot_q == 75) & (by_m.low_q == 25)].set_index('measure').iterrows()))

# ------------------------------------------------------------------ SLIDE 9c: weight sensitivity for a composite score
Z = z[["heat", "low_canopy", "impervious", "canopy_loss_2019_24"]].values
base = Z @ np.full(4, 0.25)
top = int(round(0.10 * len(s)))
base_top = set(np.argsort(-base)[:top])
D = rng.dirichlet(np.ones(4), size=2000)
hits = np.zeros(len(s)); jac = []
for wt in D:
    t = set(np.argsort(-(Z @ wt))[:top]); hits[list(t)] += 1; jac.append(len(t & base_top) / len(t | base_top))
s["top_decile_freq"] = hits / len(D)
say(f"\nWeight sensitivity (composite of 4 criteria, 2,000 random weight sets, top 10% = {top} hexes):")
say(f"Median Jaccard overlap with equal-weight top 10%: {np.median(jac):.2f} (5th-95th pct {np.percentile(jac,5):.2f}-{np.percentile(jac,95):.2f})")
say(f"Hexes in top 10% under >=90% of weight sets: {(s.top_decile_freq>=0.9).sum()} | under >=50%: {(s.top_decile_freq>=0.5).sum()}")
w_loss = Z @ np.array([0.25, 0.25, 0, 0.5])
say(f"Dropping impervious (weights 0.25/0.25/0/0.5) keeps {len(set(np.argsort(-w_loss)[:top]) & base_top)/top:.0%} of the equal-weight top 10%")
s[["GRID_ID", "expand_share_of_settings", "top_decile_freq"]].to_csv("results/hex_stability.csv", index=False)

# ------------------------------------------------------------------ cheat sheet
say("\n=== FILL-IN CHEAT SHEET ===")
say(f"Slide 6  coefficients/AIC/Moran: see OLS and spatial-model lines above (lag AIC {res['Spatial lag']['aic']:.1f}, error AIC {res['Spatial error']['aic']:.1f}, OLS AIC {ols.aic:.1f})")
say(f"Slide 6  validation: block-CV RMSE {bt.rmse.mean():.2f} F, R2 {bt.r2.mean():.2f}")
say(f"Slide 9  correlation/PCA: PC1 = {pca.explained_variance_ratio_[0]:.0%} of variance; heat vs impervious rho = {corr.loc['heat','impervious']:.2f}; low canopy vs impervious rho = {corr.loc['low_canopy','impervious']:.2f}")
say(f"Slide 9/12  stable core: {stable_all} hexes Expand in all {len(settings)} settings; {stable_pm} under every afternoon-temperature cutoff; {stable_90} in >=90% of settings")
open("results/slide_numbers.txt", "w").write("\n".join(OUT))
