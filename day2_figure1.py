import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load data, drop the 4 corporate-action tickers, and save clean CSV
df = pd.read_csv("returns.csv", index_col=0, parse_dates=True)
bad_tickers = ["VEDL.NS", "TMPV.NS", "IDEA.NS", "TRENT.NS"]
df = df.drop(columns=bad_tickers, errors="ignore")
df.to_csv("returns_clean.csv")

T, N = df.shape
q = N / T

# 2. Compute empirical correlation matrix and its eigenvalues
C = df.corr().values
eigvals = np.linalg.eigh(C)[0]  # eigh is for symmetric matrices (returns real values)

# 3. Marchenko-Pastur theoretical bounds and density curve (adjusted for market mode)
sigma2 = 1 - eigvals.max() / N
lam_minus = sigma2 * (1 - np.sqrt(q)) ** 2
lam_plus = sigma2 * (1 + np.sqrt(q)) ** 2

x = np.linspace(lam_minus, lam_plus, 500)
mp_pdf = np.sqrt((lam_plus - x) * (x - lam_minus)) / (2 * np.pi * q * sigma2 * x)

# 4. Print key numbers for your paper
n_signal = np.sum(eigvals > lam_plus)
n_noise = N - n_signal
print(f"Clean shape: T={T} days, N={N} stocks, q={q:.4f}")
print(f"MP bounds: lambda_minus={lam_minus:.4f}, lambda_plus={lam_plus:.4f}")
print(f"Largest eigenvalue (market mode): {eigvals.max():.2f}")
print(f"Signal eigenvalues (> lambda_plus): {n_signal} ({100*n_signal/N:.1f}%)")
print(f"Noise eigenvalues (<= lambda_plus): {n_noise} ({100*n_noise/N:.1f}%)")

# 5. Plot Figure 1 (zoomed into bulk so MP curve is clearly visible)
plt.figure(figsize=(8, 4.5))
plt.hist(eigvals[eigvals <= 4.0], bins=30, density=True, alpha=0.6,
         color="steelblue", edgecolor="black", label="Empirical eigenvalues")
plt.plot(x, mp_pdf, "r-", linewidth=2, label="Marchenko–Pastur density")
plt.axvline(lam_plus, color="darkred", linestyle="--", label=f"$\\lambda_+$ = {lam_plus:.2f}")

plt.title("Figure 1: NIFTY 100 Eigenvalue Spectrum vs. Marchenko–Pastur Density")
plt.xlabel("Eigenvalue ($\\lambda$)")
plt.ylabel("Probability Density")
plt.legend()
plt.tight_layout()
plt.savefig("figure1_mp_spectrum.png", dpi=300)
plt.show()