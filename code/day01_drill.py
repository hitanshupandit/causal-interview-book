"""Day 1 coding drill. Extracted from the Day 1 chapter; run with: python day01_drill.py"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rng = np.random.default_rng(42)
n = 200_000

# Confounder and heterogeneous effects: heavier past spenders gain more
past = rng.normal(500, 150, n)
tau_i = 150 + 0.6 * (past - 500)          # true ATE = 150
y0 = 200 + 1.5 * past + rng.normal(0, 100, n)
y1 = y0 + tau_i

# ---- 1. Observational world: selection on levels AND gains ----
p_join = 1 / (1 + np.exp(-(past - 600) / 100))
d = rng.binomial(1, p_join)
y = np.where(d == 1, y1, y0)
df = pd.DataFrame({"past": past, "d": d, "y": y, "y0": y0, "tau": tau_i})

pi = d.mean()
ate = tau_i.mean()
att = df.loc[df.d == 1, "tau"].mean()
atu = df.loc[df.d == 0, "tau"].mean()
naive = df.loc[df.d == 1, "y"].mean() - df.loc[df.d == 0, "y"].mean()
baseline = df.loc[df.d == 1, "y0"].mean() - df.loc[df.d == 0, "y0"].mean()
het = (1 - pi) * (att - atu)
print(f"ATE {ate:.1f}  ATT {att:.1f}  ATU {atu:.1f}")
print(f"Naive {naive:.1f} = ATE + baseline {baseline:.1f} + het {het:.1f}")

# ---- 2. OLS weighting vs. Lin interacted regression ----
df["pc"] = df.past - df.past.mean()
ols = smf.ols("y ~ d + past", data=df).fit().params["d"]
lin = smf.ols("y ~ d * pc", data=df).fit().params["d"]
print(f"Additive OLS {ols:.1f}   Lin interacted {lin:.1f}")

# ---- 3. Randomized world + CUPED ----
z = rng.binomial(1, 0.5, n)
r = pd.DataFrame({"z": z, "y": np.where(z == 1, y1, y0), "past": past})
raw = smf.ols("y ~ z", data=r).fit(cov_type="HC1")
theta = np.cov(r.y, r.past)[0, 1] / r.past.var()
r["y_cuped"] = r.y - theta * (r.past - r.past.mean())
cup = smf.ols("y_cuped ~ z", data=r).fit(cov_type="HC1")
print(f"Diff in means {raw.params['z']:.1f} (se {raw.bse['z']:.2f}); "
      f"CUPED {cup.params['z']:.1f} (se {cup.bse['z']:.2f})")

# ---- 4. AOV trap: treatment raises conversion, NOT basket size ----
buy_p = 1 / (1 + np.exp(-(-1 + 0.01 * (past - 500) + 0.5 * z)))
r["buy"] = rng.binomial(1, buy_p)
order_val = np.maximum(20, 20 + 0.2 * past + rng.normal(0, 20, n))
r["rev"] = r.buy * order_val
t, c = r.z == 1, r.z == 0
print(f"Conversion lift {r[t].buy.mean() - r[c].buy.mean():.3f}")
print(f"AOV diff {r[t & (r.buy == 1)].rev.mean() - r[c & (r.buy == 1)].rev.mean():.2f}")
print(f"Revenue/visitor diff {r[t].rev.mean() - r[c].rev.mean():.2f}")
