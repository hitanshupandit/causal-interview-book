"""Day 10 capstone drill: one experiment, analysed end to end in the order you would present it.

Run with: python day10_capstone_drill.py   (numpy and scipy only)
Steps: SRM check -> difference in means -> CUPED -> heterogeneity (pre-registered segment)
-> translate to dollars and a break-even comparison. Every printed number is used in Day 10.
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(10)
n = 400_000                                   # customers in a 4-week checkout test
prime = rng.binomial(1, 0.45, n)
pre = rng.gamma(2.0, 30, n) * (1 + 0.8 * prime)          # pre-period 4-week spend ($)
d = rng.binomial(1, 0.5, n)
# true effect: +$1.20 per customer for non-Prime, +$0.30 for Prime (they already check out fast)
tau = np.where(prime == 1, 0.30, 1.20)
y = 5 + 0.7 * pre + rng.normal(0, 40, n) + tau * d
y = np.maximum(y, 0)
true_ate = np.mean(tau)                        # approx; censoring at 0 is rare here

# 1. Sample ratio mismatch
n1, n0 = d.sum(), n - d.sum()
chi2 = (n1 - n / 2) ** 2 / (n / 2) + (n0 - n / 2) ** 2 / (n / 2)
print(f"1. SRM: treated {n1:,}, control {n0:,}, chi2 = {chi2:.2f}, p = {stats.chi2.sf(chi2, 1):.3f}")

# 2. Difference in means
def diff(yv):
    est = yv[d == 1].mean() - yv[d == 0].mean()
    se = np.sqrt(yv[d == 1].var(ddof=1) / n1 + yv[d == 0].var(ddof=1) / n0)
    return est, se
est, se = diff(y)
print(f"2. Difference in means: {est:.3f} (SE {se:.3f}), 95% CI [{est - 1.96*se:.3f}, {est + 1.96*se:.3f}]")

# 3. CUPED with the pre-period spend
theta = np.cov(y, pre)[0, 1] / pre.var(ddof=1)
y_cuped = y - theta * (pre - pre.mean())
est_c, se_c = diff(y_cuped)
rho = np.corrcoef(y, pre)[0, 1]
print(f"3. CUPED: {est_c:.3f} (SE {se_c:.3f}), 95% CI [{est_c - 1.96*se_c:.3f}, {est_c + 1.96*se_c:.3f}]; "
      f"rho = {rho:.2f}, variance ratio = {(se_c / se) ** 2:.2f}")

# 4. Pre-registered heterogeneity: Prime vs non-Prime, and the difference
res = {}
for g in (0, 1):
    m = prime == g
    yt, yc = y_cuped[m & (d == 1)], y_cuped[m & (d == 0)]
    e = yt.mean() - yc.mean(); s = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    res[g] = (e, s)
    print(f"4. {'Prime' if g else 'Non-Prime'}: {e:.3f} (SE {s:.3f})")
gap = res[0][0] - res[1][0]; gap_se = np.sqrt(res[0][1] ** 2 + res[1][1] ** 2)
print(f"   Difference (non-Prime minus Prime): {gap:.3f} (SE {gap_se:.3f}), z = {gap / gap_se:.2f}")

# 5. Translate into an annual decision
customers = 60_000_000          # eligible customers a year
periods = 13                    # 4-week periods a year
margin = 0.25                   # contribution margin on incremental spend
cost = 150_000_000              # annual cost of the feature ($)
annual = lambda x: x * customers * periods * margin
lo, hi = est_c - 1.96 * se_c, est_c + 1.96 * se_c
print(f"5. Annual contribution: ${annual(est_c)/1e6:,.0f}M (95% range ${annual(lo)/1e6:,.0f}M to "
      f"${annual(hi)/1e6:,.0f}M) vs cost ${cost/1e6:,.0f}M; break-even lift per customer-period "
      f"= ${cost / (customers * periods * margin):.3f}")
print(f"   True average effect in the simulation: {true_ate:.3f}")
