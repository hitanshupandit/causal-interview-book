"""Day 3 coding drill. Extracted from the Day 3 chapter; run with: python day03_drill.py"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rng = np.random.default_rng(3)

# Panel: 300 fulfillment centers, 24 months; cohorts adopt in month 6, 12, 18, or never (0)
n_units, T = 300, 24
cohorts = rng.choice([6, 12, 18, 0], size=n_units, p=[0.25, 0.25, 0.25, 0.25])
unit_fe = rng.normal(0, 2, n_units)
rows = []
for i in range(n_units):
    g = cohorts[i]
    for t in range(1, T + 1):
        treated = g > 0 and t >= g
        e = t - g if g > 0 else None
        # effect grows with time since adoption; earliest cohort gains more
        effect = (1.0 + 0.3 * e) * (1.5 if g == 6 else 1.0) if treated else 0.0
        y = 10 + unit_fe[i] + 0.2 * t + effect + rng.normal(0, 1)
        rows.append((i, t, g, int(treated), effect, y))
df = pd.DataFrame(rows, columns=["unit", "t", "g", "d", "effect", "y"])
true_att = df.loc[df.d == 1, "effect"].mean()

# ---- 1. Static TWFE ----
twfe = smf.ols("y ~ d + C(unit) + C(t)", data=df).fit(
    cov_type="cluster", cov_kwds={"groups": df.unit})
print(f"True ATT: {true_att:.2f}   Static TWFE: {twfe.params['d']:.2f}")

# ---- 2. ATT(g, t) with never-treated controls, base period g - 1 ----
def att_gt(g, t):
    base = g - 1
    tr, ct = df[df.g == g], df[df.g == 0]
    dy_tr = tr[tr.t == t].set_index("unit").y - tr[tr.t == base].set_index("unit").y
    dy_ct = ct[ct.t == t].set_index("unit").y - ct[ct.t == base].set_index("unit").y
    return dy_tr.mean() - dy_ct.mean(), len(dy_tr)

res = []
for g in [6, 12, 18]:
    for t in range(1, T + 1):
        if t != g - 1:
            a, w = att_gt(g, t)
            res.append((g, t, t - g, a, w))
gt = pd.DataFrame(res, columns=["g", "t", "e", "att", "w"])

post = gt[gt.e >= 0]
print(f"CS overall ATT: {np.average(post.att, weights=post.w):.2f}")

# ---- 3. Event-study aggregation ----
gt["aw"] = gt.att * gt.w
agg = gt.groupby("e")[["aw", "w"]].sum()
print((agg.aw / agg.w).loc[-5:6].round(2).to_string())
