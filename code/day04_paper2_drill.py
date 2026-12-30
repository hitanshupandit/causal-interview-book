"""Day 4 coding drill. Extracted from the Day 4 chapter; run with: python day04_paper2_drill.py"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GBR
from sklearn.model_selection import KFold

rng = np.random.default_rng(1)
n, delta = 20_000, 2.0

# Positivity fails: Z | X ~ Uniform(X, X + 1)
X = rng.uniform(0, 1, n)
Z = X + rng.uniform(0, 1, n)
# Threshold model (monotonicity): treated iff Z >= T
T = rng.normal(1.0 + 0.3 * X, 0.4, n)
A = (Z >= T).astype(float)
tau = 1.0 + 4.0 * (T - 1.0)                  # reluctant units (high T) gain more
Y0 = 2 * np.sin(4 * X) + rng.normal(0, 1, n)
Y = Y0 + tau * A

# True delta-tilted LATE via the quantile mapping Z_delta
u = Z - X                                    # rank within the feasible interval
Z_delta = X + np.log(1 + u * (np.exp(delta) - 1)) / delta
compliers = (Z_delta >= T) & (A == 0)
true_psi = tau[compliers].mean()

# Doubly robust, cross-fitted estimator
eZ = np.exp(delta * Z)
theta_Y, theta_A = np.zeros(n), np.zeros(n)
Xm = X.reshape(-1, 1)
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xm):
    alpha = GBR(max_iter=200).fit(Xm[tr], eZ[tr]).predict(Xm[te])
    gY = GBR(max_iter=200).fit(Xm[tr], Y[tr] * eZ[tr]).predict(Xm[te]) / alpha
    gA = GBR(max_iter=200).fit(Xm[tr], A[tr] * eZ[tr]).predict(Xm[te]) / alpha
    w = 1 - eZ[te] / alpha
    theta_Y[te] = w * (gY - Y[te])
    theta_A[te] = w * (gA - A[te])
psi_hat = theta_Y.sum() / theta_A.sum()
phi = (theta_Y - psi_hat * theta_A) / theta_A.mean()   # influence function
se = phi.std(ddof=1) / np.sqrt(n)

# Linear 2SLS for comparison
Xc = np.column_stack([np.ones(n), X])
b = np.linalg.solve(np.column_stack([Xc, Z]).T @ np.column_stack([Xc, A]),
                    np.column_stack([Xc, Z]).T @ Y)

print(f"Complier share {compliers.mean():.3f}; true psi {true_psi:.3f}")
print(f"DR estimate {psi_hat:.3f} (SE {se:.3f}); linear 2SLS {b[2]:.3f}")
print(f"Mean instrument: actual {Z.mean():.3f}, tilted {Z_delta.mean():.3f}")
