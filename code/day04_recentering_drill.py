"""Day 4 drill: recentering a formula instrument (Borusyak & Hull, 2023, logic).

Run with: python day04_recentering_drill.py   (numpy and statsmodels)
Exposure to new fulfillment centers (FCs) is computed from a known formula: proximity-weighted
count of opened sites. Which planned sites open is as-good-as-random, but central regions get
high exposure under any draw AND were growing faster anyway. Naive OLS is biased; controlling for
expected exposure (over counterfactual opening draws) removes the bias; recentering alone is centred
on the truth but noisy; the same draws give randomization inference.
"""
import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(4)
N, K, OPEN, DRAWS = 2_000, 400, 150, 500  # regions, planned sites, sites that open, counterfactual draws
beta = 0.5                                 # true effect of exposure on order growth (%)

reg = rng.uniform(0, 1, (N, 2))            # region locations on a unit square
site = rng.normal(0.5, 0.18, (K, 2))       # planned sites cluster near the centre
dist = np.linalg.norm(reg[:, None, :] - site[None, :, :], axis=2)
prox = np.exp(-dist / 0.05)                # known proximity formula

def exposure(opened):                      # z_i = sum over opened sites of proximity
    return prox[:, opened].sum(axis=1)

centrality = -np.linalg.norm(reg - 0.5, axis=1)
eps = 3.0 * centrality + rng.normal(0, 0.5, N)   # central regions were growing faster anyway

opened = rng.choice(K, OPEN, replace=False)       # the realized (random) opening set
z = exposure(opened)
y = beta * z + eps

draws = np.array([exposure(rng.choice(K, OPEN, replace=False)) for _ in range(DRAWS)])
mu = draws.mean(axis=0)                           # expected exposure under the design

def ols(yv, cols):
    return sm.OLS(yv, sm.add_constant(np.column_stack(cols))).fit(cov_type="HC1")

naive = ols(y, [z])
ctrl = ols(y, [z, mu])
recentered = ols(y, [z - mu])
print(f"True effect {beta}")
print(f"Naive OLS on exposure:          {naive.params[1]:.3f} (SE {naive.bse[1]:.3f})")
print(f"Controlling for expected exp.:  {ctrl.params[1]:.3f} (SE {ctrl.bse[1]:.3f})")
print(f"Recentered exposure z - mu:     {recentered.params[1]:.3f} (SE {recentered.bse[1]:.3f})")
print(f"Corr(mu, centrality) = {np.corrcoef(mu, centrality)[0, 1]:.2f}")

# Randomization inference for H0: beta = 0, using the same counterfactual draws.
# Under the sharp null, y does not depend on exposure, so recompute the coefficient on exposure
# (controlling for mu) with each counterfactual exposure in place of the realized one.
M = sm.add_constant(mu)
y_res = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
def coef(zz):
    zr = zz - M @ np.linalg.lstsq(M, zz, rcond=None)[0]
    return (zr @ y_res) / (zr @ zr)
null = np.array([coef(draws[dd]) for dd in range(DRAWS)])
obs = coef(z)
print(f"Randomization p-value for beta = 0 (two-sided): {(np.abs(null) >= abs(obs)).mean():.3f}")

# Placebo: with beta = 0 the naive regression still finds an 'effect'
y0 = eps
print(f"Placebo (beta = 0): naive {ols(y0, [z]).params[1]:.3f}, controlling for mu {ols(y0, [z, mu]).params[1]:.3f}")

# Monte Carlo over 200 realized opening draws: is each estimator centred on the truth?
est = {"naive": [], "control for mu": [], "recentered only": []}
for r in range(200):
    o = rng.choice(K, OPEN, replace=False); zr = exposure(o); yr = beta * zr + eps
    est["naive"].append(ols(yr, [zr]).params[1])
    est["control for mu"].append(ols(yr, [zr, mu]).params[1])
    est["recentered only"].append(ols(yr, [zr - mu]).params[1])
for k, v in est.items():
    print(f"MC over 200 opening draws, {k:15s}: mean {np.mean(v):.3f}, sd {np.std(v):.3f}")
