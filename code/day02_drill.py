"""Day 2 coding drill. Extracted from the Day 2 chapter; run with: python day02_drill.py"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(7)

# ---- 1. Power calculation ----
def n_per_arm(sigma2, delta, alpha=0.05, power=0.8):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * z**2 * sigma2 / delta**2))

p = 0.05
print("n per arm, 2% relative lift:", n_per_arm(p * (1 - p), 0.02 * p))

# ---- 2. Ratio metric: naive session-level SE vs. delta method ----
n = 20_000
sessions = rng.geometric(0.15, n)          # sessions per customer
cust_rate = rng.beta(0.5, 4.5, n)          # customer-specific click rate
clicks = rng.binomial(sessions, cust_rate) # clicks per customer
R = clicks.sum() / sessions.sum()

# naive: treat every session as independent
naive_se = np.sqrt(R * (1 - R) / sessions.sum())

# delta method on customer totals
Nbar = sessions.mean()
vY, vN = clicks.var(ddof=1), sessions.var(ddof=1)
cYN = np.cov(clicks, sessions)[0, 1]
delta_se = np.sqrt((vY - 2 * R * cYN + R**2 * vN) / (n * Nbar**2))

# customer-level bootstrap as a check
boot = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    boot.append(clicks[idx].sum() / sessions[idx].sum())
print(f"CTR {R:.4f}  naive SE {naive_se:.5f}  "
      f"delta SE {delta_se:.5f}  bootstrap SE {np.std(boot):.5f}")

# ---- 3. Peeking inflates false positives (A/A tests) ----
sims, days, per_day = 1000, 20, 1000
fp_peek = fp_fixed = 0
for _ in range(sims):
    a = rng.normal(0, 1, (days, per_day))
    b = rng.normal(0, 1, (days, per_day))
    stopped = False
    for d in range(1, days + 1):
        if stats.ttest_ind(a[:d].ravel(), b[:d].ravel()).pvalue < 0.05:
            stopped = True
            break
    fp_peek += stopped
    fp_fixed += stats.ttest_ind(a.ravel(), b.ravel()).pvalue < 0.05
print(f"False positive rate, peeking daily: {fp_peek / sims:.3f}")
print(f"False positive rate, fixed horizon: {fp_fixed / sims:.3f}")
