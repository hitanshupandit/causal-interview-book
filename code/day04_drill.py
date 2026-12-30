"""Day 4 coding drill. Extracted from the Day 4 chapter; run with: python day04_drill.py"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

rng = np.random.default_rng(5)

# ===== Part A: IV for price elasticity =====
n = 5_000                                     # product-weeks
cost = rng.normal(0, 1, n)                    # supplier cost shock (instrument)
demand = rng.normal(0, 1, n)                  # unobserved demand shock
log_p = 0.5 * cost + 0.6 * demand + rng.normal(0, 0.3, n)  # prices chase demand
true_elast = -2.0
log_q = 3 + true_elast * log_p + 1.5 * demand + rng.normal(0, 0.5, n)

ols = sm.OLS(log_q, sm.add_constant(log_p)).fit(cov_type="HC1")

first = sm.OLS(log_p, sm.add_constant(cost)).fit(cov_type="HC1")
p_hat = first.fittedvalues
second = sm.OLS(log_q, sm.add_constant(p_hat)).fit()
b = second.params

# correct 2SLS SE: residuals use actual log_p, not p_hat
resid = log_q - (b[0] + b[1] * log_p)
X_hat = sm.add_constant(p_hat)
bread = np.linalg.inv(X_hat.T @ X_hat)
meat = X_hat.T @ (X_hat * (resid**2)[:, None])
se_correct = np.sqrt(np.diag(bread @ meat @ bread))[1]

print(f"OLS {ols.params[1]:.2f}; first-stage F {first.tvalues[1]**2:.0f}")
print(f"2SLS {b[1]:.2f} (naive SE {second.bse[1]:.3f}, correct SE {se_correct:.3f})")

# ===== Part B: RD at a $35 free-shipping threshold =====
m = 100_000
cart = rng.uniform(15, 55, m)
threshold, true_jump = 35, 0.08
free = (cart >= threshold).astype(int)
buy = rng.binomial(1, 0.30 + 0.006 * (cart - threshold) + true_jump * free)
rd = pd.DataFrame({"x": cart - threshold, "free": free, "buy": buy})

def local_linear(data, h, donut=0.0):
    s = data[(data.x.abs() <= h) & (data.x.abs() >= donut)]
    w = 1 - s.x.abs() / h                      # triangular kernel
    X = sm.add_constant(np.column_stack([s.free, s.x, s.free * s.x]))
    fit = sm.WLS(s.buy.values, X, weights=w.values).fit(cov_type="HC1")
    return fit.params[1], fit.bse[1], len(s)

for h in [2.5, 5, 10]:
    est, se, nn = local_linear(rd, h)
    print(f"RD h=${h}: {est:.3f} (SE {se:.3f}), n={nn}")

# ===== Part C: motivated buyers bunch above the threshold =====
mot = rng.uniform(0, 1, m) < 0.5
base = 0.20 + 0.006 * (cart - threshold) + 0.20 * mot
cart_b = cart.copy()
shift = mot & (cart >= 30) & (cart < threshold)
cart_b[shift] = rng.uniform(threshold, threshold + 3, shift.sum())
free_b = (cart_b >= threshold).astype(int)
buy_b = rng.binomial(1, np.clip(base + true_jump * free_b, 0, 1))
rd_b = pd.DataFrame({"x": cart_b - threshold, "free": free_b, "buy": buy_b})

below = ((rd_b.x >= -1) & (rd_b.x < 0)).sum()
above = ((rd_b.x >= 0) & (rd_b.x < 1)).sum()
print(f"Bunching: counts in $1 below/above = {below}/{above}")
print("Bunched RD (h=$5): %.3f (SE %.3f)" % local_linear(rd_b, 5)[:2])
print("Donut RD (|x| in [5,10]): %.3f (SE %.3f)" % local_linear(rd_b, 10, donut=5)[:2])
