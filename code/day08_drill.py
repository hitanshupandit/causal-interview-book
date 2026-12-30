"""Day 8 coding drill. Extracted from the Day 8 chapter; run with: python day08_drill.py"""
import numpy as np
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import LinearRegression
warnings.filterwarnings("ignore")
rng = np.random.default_rng(8)

# ===== Part A: weekly demand, rolling-origin evaluation =====
T = 156                                            # 3 years of weekly sales
t = np.arange(T)
season = 1 + 0.3 * np.sin(2 * np.pi * t / 52) + 0.6 * ((t % 52) >= 46)   # holiday peak
sales = (200 + 0.8 * t) * season * np.exp(rng.normal(0, 0.08, T))

def mape(a, f): return np.mean(np.abs(a - f) / a) * 100
errs = {"Seasonal naive": [], "Holt-Winters": [], "SARIMA": []}
for origin in range(104, T - 4, 4):                # forecast 4 weeks ahead, roll by 4
    train, test = sales[:origin], sales[origin:origin + 4]
    errs["Seasonal naive"].append(mape(test, train[origin - 52:origin - 48]))
    hw = ExponentialSmoothing(np.log(train), trend="add", seasonal="add",
                              seasonal_periods=52).fit()
    errs["Holt-Winters"].append(mape(test, np.exp(hw.forecast(4))))
    sar = SARIMAX(np.log(train), order=(1, 1, 1),
                  seasonal_order=(0, 1, 0, 52)).fit(disp=False)
    errs["SARIMA"].append(mape(test, np.exp(sar.forecast(4))))
for k, v in errs.items():
    print(f"{k:15s} rolling 4-week MAPE {np.mean(v):.1f}%")

# ===== Part B: shrinking noisy product-level elasticities =====
J = 200
true_e = rng.normal(-1.5, 0.4, J)                  # true elasticities
se = rng.uniform(0.2, 1.5, J)                      # small products are noisy
est = true_e + rng.normal(0, se)
tau2 = max(np.var(est) - np.mean(se**2), 1e-6)     # method-of-moments prior variance
mu = np.average(est, weights=1 / (se**2 + tau2))
eb = mu + tau2 / (tau2 + se**2) * (est - mu)
print(f"Elasticity RMSE: raw {np.sqrt(np.mean((est - true_e)**2)):.3f}, "
      f"empirical Bayes {np.sqrt(np.mean((eb - true_e)**2)):.3f}")
print(f"Wrong sign (> 0): raw {(est > 0).mean():.2f}, after shrinkage {(eb > 0).mean():.2f}")

# ===== Part C: surrogate index for a long-run effect =====
# Historical data: 8-week orders (s1), sessions (s2), and 1-year spend
H = 50_000
s1 = rng.gamma(2, 2, H); s2 = rng.gamma(3, 3, H)
y_long = 50 + 30 * s1 + 4 * s2 + rng.normal(0, 40, H)
surrogate = LinearRegression().fit(np.column_stack([s1, s2]), y_long)

# New 8-week experiment: long-run outcome not yet observed
E = 40_000
w = rng.binomial(1, 0.5, E)
e1 = rng.gamma(2, 2, E) + 0.4 * w; e2 = rng.gamma(3, 3, E) + 1.0 * w
true_long_effect = 30 * 0.4 + 4 * 1.0
index = surrogate.predict(np.column_stack([e1, e2]))
est_long = index[w == 1].mean() - index[w == 0].mean()
se_long = np.sqrt(index[w == 1].var() / (w == 1).sum() + index[w == 0].var() / (w == 0).sum())
print(f"Surrogate-index 1-year effect: {est_long:.1f} (SE {se_long:.1f}); true {true_long_effect:.1f}")
