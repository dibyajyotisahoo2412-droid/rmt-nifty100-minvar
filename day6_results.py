import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.covariance import LedoitWolf

df = pd.read_csv("returns_clean.csv", index_col=0, parse_dates=True)
R = df.values
dates = df.index
T_total, N = R.shape

def get_rmt_cov(window):
    T_w, N_w = window.shape
    stds = np.std(window, axis=0, ddof=1)
    C = np.corrcoef(window, rowvar=False)
    vals, vecs = np.linalg.eigh(C)

    q = N_w / T_w
    sigma2 = 1.0 - vals.max() / N_w
    lam_plus = sigma2 * (1.0 + np.sqrt(q)) ** 2

    noise_mask = vals <= lam_plus
    vals_clean = vals.copy()
    if np.any(noise_mask):
        vals_clean[noise_mask] = vals[noise_mask].mean()

    C_clean = vecs @ np.diag(vals_clean) @ vecs.T
    d_inv = 1.0 / np.sqrt(np.diag(C_clean))
    C_clean = C_clean * np.outer(d_inv, d_inv)
    return C_clean * np.outer(stds, stds)

def gmv_weights(cov):
    ones = np.ones(cov.shape[0])
    w = np.linalg.solve(cov, ones)
    return w / np.sum(w)

def run_experiment(window_len, rebal_step=21, tc_bps=15):
    methods = ["Sample", "Ledoit-Wolf", "RMT-Clipped"]
    port_rets = {m: [] for m in methods}
    turnovers = {m: [] for m in methods}
    prev_w = {m: None for m in methods}
    out_dates = []
    tc_rate = tc_bps / 10000.0  # 15 bps = 0.0015

    for t in range(window_len, T_total, rebal_step):
        train = R[t - window_len : t]
        test = R[t : min(t + rebal_step, T_total)]
        out_dates.extend(dates[t : min(t + rebal_step, T_total)])

        covs = {
            "Sample": np.cov(train, rowvar=False),
            "Ledoit-Wolf": LedoitWolf().fit(train).covariance_,
            "RMT-Clipped": get_rmt_cov(train),
        }

        for m in methods:
            w = gmv_weights(covs[m])
            to = np.sum(np.abs(w - prev_w[m])) if prev_w[m] is not None else 0.0
            if prev_w[m] is not None:
                turnovers[m].append(to)
            prev_w[m] = w

            # Subtract transaction cost on the first day of each rebalance month
            daily_r = test @ w
            daily_r[0] -= tc_rate * to
            port_rets[m].extend(daily_r)

    print(f"\n=== Window T = {window_len} days (q = {N/window_len:.2f}, TC = {tc_bps} bps) ===")
    for m in methods:
        r = np.array(port_rets[m])
        ann_ret = np.mean(r) * 252
        ann_vol = np.std(r, ddof=1) * np.sqrt(252)
        sharpe = ann_ret / ann_vol
        avg_to = np.mean(turnovers[m])
        print(f"{m:12s} | Ann Vol: {ann_vol*100:5.2f}% | Sharpe: {sharpe:5.2f} | Turnover: {avg_to:5.2f}")

    return out_dates, port_rets

# Run all 3 windows for Table 1
for W in [100, 125, 250]:
    out_dates, port_rets = run_experiment(window_len=W, rebal_step=21, tc_bps=15)

# Plot Figure 2 using the T = 250 window (net of 15 bps transaction costs)
plt.figure(figsize=(8, 4.5))
for m, color in zip(["Sample", "Ledoit-Wolf", "RMT-Clipped"], ["gray", "darkorange", "steelblue"]):
    cum_ret = np.exp(np.cumsum(port_rets[m]))
    plt.plot(out_dates, cum_ret, label=m, linewidth=1.8, color=color)

plt.title("Figure 2: Cumulative Wealth of Minimum-Variance Portfolios (T = 250, Net of 15 bps TC)")
plt.xlabel("Date")
plt.ylabel("Growth of ₹1 Invested")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figure2_cumulative_returns.png", dpi=300)
plt.show()