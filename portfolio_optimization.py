import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.optimize import LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore")

# CONFIG 
TICKERS     = ["AAPL", "MSFT", "GOOGL", "JPM", "JNJ"]
START       = "2020-01-01"
RF_RATE     = 0.045          # annual risk-free rate
N_PORTFOLIOS = 4000          # random portfolios for the cloud
RESULTS_DIR  = "results"

import os; os.makedirs(RESULTS_DIR, exist_ok=True)


# DATA 
print("Downloading prices …")
raw    = yf.download(TICKERS, start=START, auto_adjust=True, progress=False)["Close"]
prices = raw.dropna()
returns = prices.pct_change().dropna()

mu    = returns.mean() * 252          # annualised expected return
cov   = returns.cov()  * 252          # annualised covariance
n     = len(TICKERS)


# PORTFOLIO STATS 
def port_stats(w):
    w = np.array(w)
    ret   = w @ mu.values
    risk  = np.sqrt(w @ cov.values @ w)
    sharpe = (ret - RF_RATE) / risk
    return ret, risk, sharpe


# OPTIMISATION 
constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}
bounds      = Bounds(0.05, 0.50)          # min 5%, max 50% per asset
w0          = np.ones(n) / n

# Minimum Variance
res_mv = minimize(lambda w: port_stats(w)[1], w0,
                  method="SLSQP", bounds=bounds, constraints=constraints)
w_mv   = res_mv.x
r_mv, s_mv, sh_mv = port_stats(w_mv)

# Maximum Sharpe
res_ms = minimize(lambda w: -port_stats(w)[2], w0,
                  method="SLSQP", bounds=bounds, constraints=constraints)
w_ms   = res_ms.x
r_ms, s_ms, sh_ms = port_stats(w_ms)

print(f"\nMin Variance  → Return {r_mv:.1%}  Risk {s_mv:.1%}  Sharpe {sh_mv:.2f}")
print(f"Max Sharpe    → Return {r_ms:.1%}  Risk {s_ms:.1%}  Sharpe {sh_ms:.2f}")


# EFFICIENT FRONTIER 
frontier = []
for target in np.linspace(r_mv, mu.max() * 0.95, 60):
    cons = [constraints, {"type": "eq", "fun": lambda w, t=target: (w @ mu.values) - t}]
    res  = minimize(lambda w: port_stats(w)[1], w0,
                    method="SLSQP", bounds=bounds, constraints=cons)
    if res.success:
        r, s, sh = port_stats(res.x)
        frontier.append((s, r, sh))
frontier = np.array(frontier)


# MONTE CARLO CLOUD 
np.random.seed(42)
mc = np.array([port_stats(w := (r := np.random.rand(n)) / r.sum()) for _ in range(N_PORTFOLIOS)])
mc_risk, mc_ret, mc_sharpe = mc[:, 1], mc[:, 0], mc[:, 2]


# PLOTS 
plt.style.use("seaborn-v0_8-whitegrid")

# Plot Efficient Frontier
fig, ax = plt.subplots(figsize=(10, 6))
sc = ax.scatter(mc_risk * 100, mc_ret * 100, c=mc_sharpe,
                cmap="viridis", alpha=0.3, s=8)
plt.colorbar(sc, ax=ax, label="Sharpe Ratio")
ax.plot(frontier[:, 0] * 100, frontier[:, 1] * 100,
        "b-", lw=2, label="Efficient Frontier")
ax.scatter(s_mv * 100, r_mv * 100, marker="*", s=300,
           color="red", zorder=5, label="Min Variance")
ax.scatter(s_ms * 100, r_ms * 100, marker="*", s=300,
           color="gold", zorder=5, label="Max Sharpe")
for i, t in enumerate(TICKERS):
    ax.annotate(t, (np.sqrt(cov.values[i, i]) * 100, mu.values[i] * 100),
                fontsize=9, ha="left")
ax.set_title("Efficient Frontier — Markowitz Portfolio Optimization", fontweight="bold")
ax.set_xlabel("Annualised Risk (%)")
ax.set_ylabel("Annualised Return (%)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/efficient_frontier.png", dpi=150)
plt.close()
print("✓ efficient_frontier.png")

# Plot Portfolio Weights
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(n)
ax.bar(x - 0.2, w_mv * 100, 0.4, label="Min Variance", color="#3B82F6")
ax.bar(x + 0.2, w_ms * 100, 0.4, label="Max Sharpe",   color="#10B981")
ax.set_xticks(x); ax.set_xticklabels(TICKERS)
ax.set_ylabel("Weight (%)"); ax.legend()
ax.set_title("Optimal Portfolio Weights", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/portfolio_weights.png", dpi=150)
plt.close()
print("✓ portfolio_weights.png")

# Plot Rolling Sharpe (Max Sharpe portfolio)
port_ret_ts = returns.values @ w_ms
roll_sharpe = (pd.Series(port_ret_ts, index=returns.index)
               .rolling(252)
               .apply(lambda x: (x.mean() - RF_RATE/252) / x.std() * np.sqrt(252)))
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(roll_sharpe.index, roll_sharpe, color="#3B82F6", lw=1)
ax.axhline(1, color="green", linestyle="--", label="Sharpe = 1")
ax.axhline(0, color="grey",  linestyle="-",  lw=0.8)
ax.fill_between(roll_sharpe.index, roll_sharpe, 0,
                where=roll_sharpe > 0, alpha=0.15, color="#3B82F6")
ax.set_title("Rolling 1-Year Sharpe Ratio — Max Sharpe Portfolio", fontweight="bold")
ax.set_ylabel("Sharpe Ratio"); ax.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/rolling_sharpe.png", dpi=150)
plt.close()
print("✓ rolling_sharpe.png")


# SUMMARY 
summary = pd.DataFrame({
    "Portfolio": ["Min Variance", "Max Sharpe"],
    "Return_%":  [round(r_mv*100,2), round(r_ms*100,2)],
    "Risk_%":    [round(s_mv*100,2), round(s_ms*100,2)],
    "Sharpe":    [round(sh_mv,3),    round(sh_ms,3)],
    **{f"w_{t}": [round(w_mv[i]*100,1), round(w_ms[i]*100,1)]
       for i, t in enumerate(TICKERS)}
})
summary.to_csv(f"{RESULTS_DIR}/portfolio_summary.csv", index=False)
print("✓ portfolio_summary.csv")
print(f"\nAll results saved to {RESULTS_DIR}/")
