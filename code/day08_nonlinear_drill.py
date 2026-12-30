"""Day 8 drill: binary and nonnegative outcomes in an experiment.

Run with: python day08_nonlinear_drill.py   (numpy, statsmodels)
Part A: with a randomized binary treatment, OLS (the linear probability model) and the logit
average marginal effect are numerically identical.
Part B: revenue per visitor is mostly zeros with a long tail. log(1 + y) gives answers that depend
on the units of y; Poisson pseudo-maximum likelihood (PPML) recovers the proportional change in mean
revenue whatever the units; log(y) on buyers only answers a different, selected question.
"""
import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(8)
n = 200_000
d = rng.binomial(1, 0.5, n)
X = sm.add_constant(d.astype(float))

# ---- Part A: binary outcome (conversion), effect +0.6 points on a 5% base
conv = rng.binomial(1, 0.05 + 0.006 * d)
lpm = sm.OLS(conv, X).fit(cov_type="HC1")
logit = sm.Logit(conv, X).fit(disp=False)
ame = logit.get_margeff(at="overall").margeff[0]
print(f"A. LPM effect {lpm.params[1]:.5f} | logit AME {ame:.5f} | logit coefficient {logit.params[1]:.3f}")

# ---- Part B: revenue per visitor. Treatment raises conversion 5% -> 5.6% and basket size by 5%.
buy = conv == 1
basket = np.exp(rng.normal(np.log(40), 1.0, n)) * (1 + 0.05 * d)   # dollars, heavy tail
rev = np.where(buy, basket, 0.0)
true_ratio = (0.056 / 0.05) * 1.05 - 1                              # population proportional effect
print(f"B. True proportional effect on mean revenue: {true_ratio:.3f}")
print(f"   Difference in means: ${rev[d==1].mean() - rev[d==0].mean():.3f}; "
      f"sample ratio - 1 = {rev[d==1].mean() / rev[d==0].mean() - 1:.3f}")

for unit, scale in [("dollars", 1), ("cents", 100)]:
    yv = rev * scale
    b = sm.OLS(np.log1p(yv), X).fit().params[1]
    print(f"   log(1+y) in {unit:7s}: coefficient {b:.4f}")
for unit, scale in [("dollars", 1), ("cents", 100)]:
    yv = rev * scale
    pp = sm.GLM(yv, X, family=sm.families.Poisson()).fit(cov_type="HC1")
    print(f"   PPML in {unit:7s}: exp(tau) - 1 = {np.exp(pp.params[1]) - 1:.4f} (SE of tau {pp.bse[1]:.4f})")
pos = rev > 0
b_int = sm.OLS(np.log(rev[pos]), X[pos]).fit().params[1]
print(f"   log(y) among buyers only: {b_int:.4f}  (intensive margin among a selected sample)")
