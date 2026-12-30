"""Day 5 coding drill. Extracted from the Day 5 chapter; run with: python day05_drill.py"""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, LinearRegression

rng = np.random.default_rng(11)

# ===== Part A: IPW and AIPW for a loyalty program =====
n = 50_000
tenure = rng.exponential(3, n)                    # years as customer
past = rng.normal(400, 120, n) + 30 * tenure      # past annual spend
X = np.column_stack([tenure, past / 100])
logit = -2.5 + 0.25 * tenure + 0.3 * (past / 100)
d = rng.binomial(1, 1 / (1 + np.exp(-logit)))
tau = 60
# outcome is nonlinear in tenure
y = 100 + 0.8 * past + 15 * tenure + 6 * tenure**2 + tau * d + rng.normal(0, 80, n)

naive = y[d == 1].mean() - y[d == 0].mean()

ps = LogisticRegression(C=1e6, max_iter=1000).fit(X, d).predict_proba(X)[:, 1]
ps = np.clip(ps, 0.01, 0.99)
ipw = np.mean(d * y / ps) - np.mean((1 - d) * y / (1 - ps))

# misspecified outcome model: linear, misses tenure^2
m1 = LinearRegression().fit(X[d == 1], y[d == 1]).predict(X)
m0 = LinearRegression().fit(X[d == 0], y[d == 0]).predict(X)
reg = np.mean(m1 - m0)
scores = (m1 - m0) + d * (y - m1) / ps - (1 - d) * (y - m0) / (1 - ps)
aipw, aipw_se = scores.mean(), scores.std(ddof=1) / np.sqrt(n)

print(f"Naive {naive:.1f} | Regression {reg:.1f} | IPW {ipw:.1f} | "
      f"AIPW {aipw:.1f} (SE {aipw_se:.1f})")

# ===== Part B: synthetic control for a single-country launch =====
T0, T, J = 30, 42, 15                             # 30 pre months, 12 post, 15 donors
f = np.cumsum(rng.normal(0.5, 1, T))              # common factor
loads = rng.uniform(0.5, 1.5, J + 1)
Y = 50 + np.outer(f, loads) + rng.normal(0, 0.8, (T, J + 1))
Y[:, 0] = 50 + f * loads[1:4].mean() + rng.normal(0, 0.8, T)  # treated resembles donors 1-3
effect = np.r_[np.zeros(T0), np.linspace(1, 4, T - T0)]
Y[:, 0] += effect

def synth(treated, donors):
    k = donors.shape[1]
    obj = lambda w: np.sum((treated[:T0] - donors[:T0] @ w) ** 2)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    return minimize(obj, np.ones(k) / k, bounds=[(0, 1)] * k,
                    constraints=cons, method="SLSQP").x

w = synth(Y[:, 0], Y[:, 1:])
gap = Y[:, 0] - Y[:, 1:] @ w
pre = np.sqrt(np.mean(gap[:T0] ** 2)); post = np.sqrt(np.mean(gap[T0:] ** 2))
print(f"Top weights {np.round(np.sort(w)[::-1][:4], 2)}; "
      f"avg post gap {gap[T0:].mean():.2f} (true {effect[T0:].mean():.2f}); pre RMSPE {pre:.2f}")

# placebo-in-space permutation test
ratios = [post / pre]
for j in range(1, J + 1):
    others = [k for k in range(1, J + 1) if k != j]
    g = Y[:, j] - Y[:, others] @ synth(Y[:, j], Y[:, others])
    ratios.append(np.sqrt(np.mean(g[T0:] ** 2)) / np.sqrt(np.mean(g[:T0] ** 2)))
rank = (np.array(ratios) >= ratios[0]).sum()
print(f"Rank {rank} of {J + 1}; permutation p = {rank / (J + 1):.3f}")
