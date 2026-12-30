"""Day 6 coding drill. Extracted from the Day 6 chapter; run with: python day06_drill.py"""
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss

rng = np.random.default_rng(6)

# ===== Part A: logistic vs. gradient boosting for churn =====
n, p = 30_000, 10
X = rng.normal(size=(n, p))
# churn depends on a threshold and an interaction a linear model can't see
lin = -1 + 0.8 * X[:, 0] - 0.5 * X[:, 1] + 1.2 * (X[:, 2] > 1) + 1.0 * X[:, 3] * X[:, 4]
y = rng.binomial(1, 1 / (1 + np.exp(-lin)))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
logit = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(Xtr, ytr)
for name, m in [("Logistic", logit), ("Boosting", gbm)]:
    pr = m.predict_proba(Xte)[:, 1]
    print(f"{name:9s} test AUC {roc_auc_score(yte, pr):.3f}  "
          f"Brier {brier_score_loss(yte, pr):.4f}")

# ===== Part B: leakage inflates performance =====
leak = y + rng.normal(0, 0.5, n)   # e.g. a feature built after the churn event
Xl = np.column_stack([X, leak])
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xl, y, test_size=0.3, random_state=0)
pr = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2).predict_proba(Xte2)[:, 1]
print(f"With a leaked feature: test AUC {roc_auc_score(yte2, pr):.3f}")

# ===== Part C: post-Lasso inference vs. double selection =====
def one_sim(seed):
    r = np.random.default_rng(seed)
    n, p, tau = 300, 100, 0.5
    Xs = r.normal(size=(n, p))
    beta_y = np.zeros(p); beta_y[:5] = 0.3     # weak effects on outcome
    beta_d = np.zeros(p); beta_d[:5] = 1.0     # strong effects on treatment
    d = Xs @ beta_d + r.normal(size=n)
    yy = tau * d + Xs @ beta_y + r.normal(size=n)
    # naive: Lasso of y on [d, X], keep selected X, then OLS
    las = LassoCV(cv=5, random_state=0).fit(np.column_stack([d, Xs]), yy)
    sel = np.where(las.coef_[1:] != 0)[0]
    naive = sm.OLS(yy, sm.add_constant(np.column_stack([d, Xs[:, sel]]))).fit()
    # double selection: union of controls predicting y and predicting d
    s_y = np.where(LassoCV(cv=5, random_state=0).fit(Xs, yy).coef_ != 0)[0]
    s_d = np.where(LassoCV(cv=5, random_state=0).fit(Xs, d).coef_ != 0)[0]
    u = np.union1d(s_y, s_d)
    ds = sm.OLS(yy, sm.add_constant(np.column_stack([d, Xs[:, u]]))).fit(cov_type="HC1")
    covers = lambda f: abs(f.params[1] - tau) < 1.96 * f.bse[1]
    return naive.params[1], covers(naive), ds.params[1], covers(ds)

res = np.array([one_sim(s) for s in range(200)])
print(f"Naive post-Lasso: mean {res[:, 0].mean():.3f}, coverage {res[:, 1].mean():.2f}")
print(f"Double selection: mean {res[:, 2].mean():.3f}, coverage {res[:, 3].mean():.2f}")
