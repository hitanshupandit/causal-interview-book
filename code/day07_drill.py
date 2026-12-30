"""Day 7 coding drill. Extracted from the Day 7 chapter; run with: python day07_drill.py"""
import numpy as np
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor as GBR
from sklearn.model_selection import KFold

rng = np.random.default_rng(7)

# ===== Part A: double/debiased ML, partially linear model =====
n, p, theta = 10_000, 10, 1.0
X = rng.normal(size=(n, p))
g = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + X[:, 2] * X[:, 3]     # confounding in treatment
m = np.cos(2 * X[:, 0]) + 2 * X[:, 1] ** 2 + X[:, 2] * X[:, 3]  # confounding in outcome
d = g + rng.normal(size=n)
y = theta * d + m + rng.normal(size=n)

ols = sm.OLS(y, sm.add_constant(np.column_stack([d, X]))).fit(cov_type="HC1")

# a deliberately flexible (overfitting) learner for the nuisance functions
learner = lambda: GBR(max_iter=1000, learning_rate=0.3, max_leaf_nodes=127,
                      min_samples_leaf=2, early_stopping=False)

def dml(cross_fit=True, folds=5):
    res_y, res_d = np.zeros(n), np.zeros(n)
    if cross_fit:
        for tr, te in KFold(folds, shuffle=True, random_state=0).split(X):
            res_y[te] = y[te] - learner().fit(X[tr], y[tr]).predict(X[te])
            res_d[te] = d[te] - learner().fit(X[tr], d[tr]).predict(X[te])
    else:   # same data used to fit and to residualize
        res_y = y - learner().fit(X, y).predict(X)
        res_d = d - learner().fit(X, d).predict(X)
    fit = sm.OLS(res_y, res_d).fit(cov_type="HC1")   # regress residual on residual
    return fit.params[0], fit.bse[0]

print(f"OLS with linear controls: {ols.params[1]:.3f} (SE {ols.bse[1]:.3f})")
print("DML without cross-fitting: %.3f (SE %.3f)" % dml(cross_fit=False))
print("DML with 5-fold cross-fitting: %.3f (SE %.3f)" % dml(cross_fit=True))

# ===== Part B: heterogeneous effects from a randomized coupon test =====
N = 40_000
Z = rng.normal(size=(N, 5))
w = rng.binomial(1, 0.5, N)                        # randomized coupon
tau = np.where(Z[:, 0] > 0, 3.0, -0.5)             # some respond, some don't
base = 10 + 2 * Z[:, 1] + Z[:, 2] ** 2
yb = base + tau * w + rng.normal(0, 3, N)
tr = np.arange(N) < N // 2; te = ~tr               # train / held-out halves

# T-learner
mu1 = GBR(max_iter=200).fit(Z[tr & (w == 1)], yb[tr & (w == 1)])
mu0 = GBR(max_iter=200).fit(Z[tr & (w == 0)], yb[tr & (w == 0)])
cate_t = mu1.predict(Z[te]) - mu0.predict(Z[te])
# S-learner
s = GBR(max_iter=200).fit(np.column_stack([Z[tr], w[tr]]), yb[tr])
cate_s = (s.predict(np.column_stack([Z[te], np.ones(te.sum())]))
          - s.predict(np.column_stack([Z[te], np.zeros(te.sum())])))

# Policy evaluation on held-out data: treat the top 50% by predicted CATE
yt, wt, taut = yb[te], w[te], tau[te]
def policy_value(score, cost=1.0):
    treat = score > np.median(score)
    # IPW estimate (assignment probability 0.5), net of coupon cost
    val = np.mean(np.where(treat, wt * yt / 0.5, (1 - wt) * yt / 0.5)) - cost * treat.mean()
    true = np.mean(base[te] + taut * treat) - cost * treat.mean()
    return val, true

for name, sc in [("T-learner", cate_t), ("S-learner", cate_s),
                 ("Random", rng.normal(size=te.sum()))]:
    v, t = policy_value(sc)
    print(f"{name:9s} corr with true tau {np.corrcoef(sc, taut)[0, 1]:.2f}; "
          f"policy value {v:.2f} (true {t:.2f})")
print(f"Treat everyone {np.mean(wt * yt / 0.5) - 1.0:.2f}; "
      f"treat no one {np.mean((1 - wt) * yt / 0.5):.2f}")
