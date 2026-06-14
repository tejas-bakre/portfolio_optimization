# Portfolio Optimization — Markowitz Mean-Variance

Builds the Efficient Frontier, finds the Minimum-Variance and Maximum-Sharpe portfolios, and generates three charts using live Yahoo Finance data.

## Quickstart
```bash
pip install -r requirements.txt
python portfolio_optimization.py
```

## What it does
1. Downloads daily prices for 5 stocks (configurable at the top of the script)
2. Runs portfolio optimisation via `scipy.optimize.minimize`
3. Simulates 4 000 random portfolios for the scatter cloud
4. Saves charts and a CSV summary to `results/`

## Outputs
| File | Description |
|------|-------------|
| `efficient_frontier.png` | Frontier + Monte Carlo cloud |
| `portfolio_weights.png` | Min-Var vs Max-Sharpe weights |
| `rolling_sharpe.png` | 252-day rolling Sharpe ratio |
| `portfolio_summary.csv` | Weights and metrics |

## Configuration
Edit the variables at the top of the script:
```python
TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "JNJ"]
START   = "2020-01-01"
RF_RATE = 0.045   # risk-free rate
```

## Dependencies
`yfinance`, `numpy`, `pandas`, `matplotlib`, `scipy`
