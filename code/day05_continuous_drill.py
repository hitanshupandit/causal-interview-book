"""Day 5 drill: continuous treatments (discount depth and spending).

Run with: python day05_continuous_drill.py   (numpy, pandas, statsmodels, scipy)
Discount depth D (percentage points) is targeted at price-sensitive customers (X), who also spend
more. The true dose-response is concave: mu(d) = 20 * log(1 + d / 10).
Compares: naive OLS, OLS with controls (a weighted average of marginal effects), the average
derivative, a generalized-propensity-score (GPS) dose-response (Hirano & Imbens, 2004), an outcome-
model dose-response, and an incremental "everyone gets 2 more points" effect.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

rng = np.random.default_rng(5)
n = 40_000
x = rng.normal(0, 1, n)                          # price sensitivity
d = np.exp(2.2 + 0.25 * x + rng.normal(0, 0.35, n))  # discount depth (> 0), targeted on x
mu = lambda v: 20 * np.log1p(v / 10)             # true dose-response (concave)
dmu = lambda v: 20 / (10 + v)                    # true marginal effect
y = mu(d) + 3 * x + rng.normal(0, 5, n)
df = pd.DataFrame(dict(y=y, d=d, x=x))
print(f"Dose distribution: mean {d.mean():.1f}, sd {d.std():.1f}, 5th-95th pct {np.percentile(d, 5):.1f}-{np.percentile(d, 95):.1f}")
UB = d.max() + 5

# ---- 1. Regression slopes
naive = smf.ols("y ~ d", df).fit(cov_type="HC1").params["d"]
ctrl = smf.ols("y ~ d + x", df).fit(cov_type="HC1")
avg_deriv = dmu(d).mean()
# what OLS-with-controls targets: the projection of mu(D) on D given X (no noise)
proj = smf.ols("m ~ d + x", df.assign(m=mu(d))).fit().params["d"]
print(f"1. Naive OLS slope {naive:.3f} | OLS with x {ctrl.params['d']:.3f} (SE {ctrl.bse['d']:.3f})")
print(f"   Average derivative E[mu'(D)] {avg_deriv:.3f} | marginal effect at mean dose {dmu(d.mean()):.3f} | "
      f"variance-weighted target {proj:.3f}")

# Yitzhaki / Angrist-Krueger weights on mu'(t), using the residual dose given x
v = d - smf.ols("d ~ x", df).fit().fittedvalues.values      # residualized dose
t_grid = np.linspace(np.percentile(d, 0.5), np.percentile(d, 99.5), 400)
# weight on mu'(t): Cov(1[D >= t], V) / Var(V)
w = np.array([np.mean((d >= t) * (v - v.mean())) for t in t_grid]) / v.var()
w_norm = w / np.trapezoid(w, t_grid)
print(f"   Implied weights peak at dose {t_grid[w.argmax()]:.1f}; "
      f"weighted average of mu' = {np.trapezoid(w_norm * dmu(t_grid), t_grid):.3f}")

# ---- 2. GPS dose-response (Hirano & Imbens 2004)
fs = smf.ols("np.log(d) ~ x", df).fit()          # log-dose is normal given x
sig = np.sqrt(fs.scale)
gpsf = lambda dd: stats.norm.pdf(np.log(dd), fs.fittedvalues, sig) / dd   # density of D given x
df["r"] = gpsf(df.d)
gps = smf.ols("y ~ d + I(d**2) + r + I(r**2) + d:r", df).fit()
# outcome-model dose-response: flexible in d, adjusts for x
om = smf.ols(f"y ~ bs(d, df=5, lower_bound=0, upper_bound={UB}) + x", df).fit()
print("2. Dose-response E[Y(d)]:   d | truth |  GPS  | outcome model | naive E[Y|D=d] (local mean)")
for dd in [5, 10, 15, 20]:
    r_d = gpsf(dd)
    g = gps.predict(pd.DataFrame(dict(d=dd, r=r_d))).mean()
    o = om.predict(df.assign(d=dd)).mean()
    loc = df.loc[(df.d - dd).abs() < 0.5, "y"].mean()
    print(f"                          {dd:3d} | {mu(dd):5.2f} | {g:5.2f} | {o:13.2f} | {loc:5.2f}")

# ---- 3. Incremental intervention: everyone gets 2 more points of discount
inc_true = (mu(d + 2) - mu(d)).mean()
inc_hat = (om.predict(df.assign(d=d + 2)) - om.predict(df)).mean()
print(f"3. Shift D -> D + 2: true {inc_true:.3f}, outcome-model estimate {inc_hat:.3f}, "
      f"linear-OLS extrapolation {2 * ctrl.params['d']:.3f}")
