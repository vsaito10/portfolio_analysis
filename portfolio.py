from datetime import datetime, timezone

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, to_tree
from scipy.optimize import linprog, minimize
from scipy.spatial.distance import squareform
from scipy.stats import chi2


def get_ohlc_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLC data for a single ticker."""
    data = yf.download(ticker, start=start, end=end, auto_adjust=True)
    return data[["Open", "High", "Low", "Close", "Volume"]].dropna()


def get_close_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers."""
    data = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0])
    return data.dropna(how="all")


def build_portfolio_returns(prices: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Compute daily weighted portfolio returns."""
    tickers = list(weights.keys())
    w = pd.Series(weights)
    w = w / w.sum()  # normalise to 1
    daily_returns = prices[tickers].pct_change(fill_method=None).dropna()
    portfolio_returns = (daily_returns * w).sum(axis=1)
    return portfolio_returns


def build_portfolio_returns_dynamic(
    prices: pd.DataFrame,
    slices: list[dict],
    fallback_start: str,
    fallback_end: str,
) -> pd.Series:
    """
    Build daily portfolio returns for a time-sliced allocation.

    slices : list of {"start": str|None, "end": str|None, "weights": {ticker: float}}
             start/end None → fallback_start / fallback_end
    Slices are processed in order; overlapping days keep the first occurrence.
    """
    if not slices:
        return pd.Series(dtype=float)

    all_dates = prices.index
    parts: list[pd.Series] = []

    for sl in slices:
        s = sl.get("start") or fallback_start
        e = sl.get("end")   or fallback_end
        w = {t: v for t, v in sl.get("weights", {}).items() if t in prices.columns}
        if not w:
            continue

        # Include one trading day of context before the slice start so
        # pct_change() produces a return on the first day of the slice.
        start_pos = all_dates.searchsorted(pd.Timestamp(s))
        ctx_pos   = max(0, start_pos - 1)
        end_pos   = all_dates.searchsorted(pd.Timestamp(e), side="right")
        slice_prices = prices.iloc[ctx_pos:end_pos][list(w.keys())]
        if slice_prices.empty:
            continue

        ret = build_portfolio_returns(slice_prices, w)
        ret = ret.loc[pd.Timestamp(s): pd.Timestamp(e)]
        parts.append(ret)

    if not parts:
        return pd.Series(dtype=float)

    combined = pd.concat(parts)
    return combined[~combined.index.duplicated(keep="first")].sort_index()


def cumulative_returns(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod() - 1


def annualised_return(returns: pd.Series) -> float:
    n_years = len(returns) / 252
    total = (1 + returns).prod()
    return total ** (1 / n_years) - 1 if n_years > 0 else float("nan")


def annualised_volatility(returns: pd.Series) -> float:
    return returns.std() * (252 ** 0.5)


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / 252
    vol = annualised_volatility(returns)
    return (annualised_return(excess) / vol) if vol != 0 else float("nan")


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    drawdown = (cum - peak) / peak
    return drawdown.min()


def calmar_ratio(returns: pd.Series) -> float:
    """Compute Calmar Ratio: annualised return / absolute max drawdown."""
    md = abs(max_drawdown(returns))
    return annualised_return(returns) / md if md != 0 else float("nan")


def drawdown_recovery_days(returns: pd.Series) -> int | None:
    """Trading days to recover from the maximum drawdown trough. None if not yet recovered."""
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    drawdown = (cum - peak) / peak

    trough_date = drawdown.idxmin()
    peak_level = peak[trough_date]

    after_trough = cum[trough_date:]
    recovered = after_trough[after_trough >= peak_level]

    if recovered.empty:
        return None

    return len(cum[trough_date : recovered.index[0]]) - 1


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Compute Sortino Ratio: (Rp - Rf) / downside deviation."""
    excess = returns - risk_free_rate / 252
    downside = excess[excess < 0].std() * (252 ** 0.5)
    return annualised_return(excess) / downside if downside != 0 else float("nan")


def var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical VaR: worst daily loss not exceeded with given confidence."""
    return -np.percentile(returns.dropna(), (1 - confidence) * 100)


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical CVaR (Expected Shortfall): mean loss beyond the VaR threshold."""
    r = returns.dropna()
    threshold = np.percentile(r, (1 - confidence) * 100)
    return -r[r <= threshold].mean()


def tail_ratio(returns: pd.Series, confidence: float = 0.95) -> float:
    """Tail asymmetry: mean loss in the left tail / mean gain in the right tail.

    A robust stand-in for skewness. Values above 1 mean the extreme losses are
    larger than the extreme gains, i.e. the kind of negative asymmetry that
    matters for risk, measured without a third moment (which need not exist for
    fat-tailed series).
    """
    r = returns.dropna()
    upper = r[r >= np.percentile(r, confidence * 100)].mean()
    return cvar(r, confidence) / upper if upper != 0 else float("nan")


def skewness_ci(
    returns: pd.Series,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Sample skewness with a bootstrap 95 % confidence interval.

    Returns (skew, lo, hi). Daily-return skewness is dominated by a handful of
    observations, so the interval usually straddles zero -- report it alongside
    the point estimate rather than reading the estimate on its own.
    """
    r = returns.dropna()
    n = len(r)
    if n < 3:
        return float("nan"), float("nan"), float("nan")

    values = r.to_numpy()
    rng = np.random.default_rng(seed)
    # Resample every replicate at once; a Python loop costs ~1 s per ticker.
    samples = values[rng.integers(0, n, (n_boot, n))]
    centred = samples - samples.mean(axis=1, keepdims=True)
    sigma = centred.std(axis=1, ddof=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (centred ** 3).mean(axis=1) / sigma ** 3
    lo, hi = np.percentile(boot[np.isfinite(boot)], [2.5, 97.5])
    return float(r.skew()), float(lo), float(hi)


def portfolio_correlation(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Compute Pearson correlation between portfolio and benchmark daily returns."""
    aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
    return aligned.iloc[:, 0].corr(aligned.iloc[:, 1])


def portfolio_beta(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Compute beta of portfolio returns against a benchmark using OLS covariance."""
    aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
    cov_matrix = aligned.cov()
    return cov_matrix.iloc[0, 1] / cov_matrix.iloc[1, 1]


def portfolio_alpha(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    beta: float,
    risk_free_rate: float = 0.0428,
) -> float:
    """Compute Jensen's Alpha (annualised): α = Rp - [Rf + β × (Rm - Rf)]."""
    rp = annualised_return(returns)
    rm = annualised_return(benchmark_returns)
    return rp - (risk_free_rate + beta * (rm - risk_free_rate))


def coskewness(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Coskewness (systematic skewness) of an asset against a benchmark.

        coskew = E[(Ri - mu_i)(Rm - mu_m)^2] / (sigma_i * sigma_m^2)

    Negative values mean the asset delivers its worst returns precisely when the
    market moves most violently -- the asymmetry that does not diversify away.
    Unlike plain skewness this is only second order in the asset's own returns,
    so it stays finite for the fat-tailed series equities actually have.
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
    r = aligned.iloc[:, 0]
    m = aligned.iloc[:, 1]
    denom = r.std() * m.var()
    if denom == 0:
        return float("nan")
    return float(((r - r.mean()) * (m - m.mean()) ** 2).mean() / denom)


def conditional_betas(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    quantile: float = 0.20,
) -> tuple[float, float]:
    """Beta measured separately on the benchmark's worst and best days.

    Returns (beta_down, beta_up), using the days where the benchmark sits in its
    lower and upper `quantile` respectively. beta_down > beta_up is coskewness
    made legible: the asset falls with the market but does not rise with it.
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
    r = aligned.iloc[:, 0]
    m = aligned.iloc[:, 1]

    def _beta(mask: pd.Series) -> float:
        sub = aligned[mask]
        if len(sub) < 2:
            return float("nan")
        var_m = sub.iloc[:, 1].var()
        return float(sub.cov().iloc[0, 1] / var_m) if var_m != 0 else float("nan")

    return _beta(m <= m.quantile(quantile)), _beta(m >= m.quantile(1 - quantile))


def coskewness_jackknife(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Coskewness recomputed without the single most influential observation.

    Coskewness is a sum of per-day terms, and one violent session can dominate
    it: a market-wide melt-up counts as "violent" just as a crash does, because
    the benchmark term is squared. Compare this against `coskewness()` -- a wide
    gap, or a change of sign, means the estimate rests on one day rather than on
    the asset's usual behaviour.
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 3:
        return float("nan")

    r = aligned.iloc[:, 0]
    m = aligned.iloc[:, 1]
    contribution = ((r - r.mean()) * (m - m.mean()) ** 2).abs()
    kept = aligned.drop(index=contribution.idxmax())
    return coskewness(kept.iloc[:, 0], kept.iloc[:, 1])


def hill_estimator(returns: pd.Series, k_max: int | None = None) -> pd.DataFrame:
    """
    Compute the Hill estimator for the tail index across a range of k values.

    The Hill estimator ξ̂(k) = (1/k) Σ_{i=1}^{k} log(X_(i) / X_(k+1))
    where X_(1) ≥ X_(2) ≥ ... ≥ X_(n) are the ordered losses (positive values).

    A larger ξ (closer to 1) signals a heavier tail and higher extreme-event risk.
    Rule of thumb:  ξ < 0.25 → thin tail
                    0.25 ≤ ξ < 0.5 → moderate tail
                    ξ ≥ 0.5 → heavy tail (variance may be infinite)

    Parameters
    ----------
    returns : daily return series
    k_max   : maximum number of upper-order statistics to consider
               (defaults to min(200, n//4))

    Returns
    -------
    DataFrame with columns ['k', 'xi'] where xi = Hill tail-index estimate
    """
    losses = -returns.dropna()
    losses = losses[losses > 0].sort_values(ascending=False).values
    n = len(losses)

    if k_max is None:
        k_max = min(200, n // 4)
    k_max = max(k_max, 10)

    ks, xis = [], []
    for k in range(1, k_max + 1):
        if k >= n:
            break
        xi = np.mean(np.log(losses[:k]) - np.log(losses[k]))
        ks.append(k)
        xis.append(xi)

    return pd.DataFrame({"k": ks, "xi": xis})


def stable_tail_index(returns: pd.Series, k_max: int | None = None) -> float:
    """Single tail-index estimate read off the plateau of the Hill plot.

    Hill's xi(k) is noisy for small k and biased for large k (the body of the
    distribution creeps in), so take the median over the middle 40 % of the k
    range rather than trusting any single k.
    """
    df = hill_estimator(returns, k_max=k_max)
    if df.empty:
        return float("nan")
    lo = int(len(df) * 0.30)
    hi = int(len(df) * 0.70)
    window = df["xi"].iloc[lo:hi]
    return float(window.median()) if not window.empty else float("nan")


def compare_portfolios(
    portfolios: dict[str, dict[str, float]],
    start: str,
    end: str,
    risk_free_rate: float = 0.0,
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """
    Compare multiple portfolios and return a metrics DataFrame.

    Parameters
    ----------
    portfolios     : dict mapping portfolio name -> {ticker: weight}
    start          : start date string, e.g. "2020-01-01"
    end            : end date string,   e.g. "2024-12-31"
    risk_free_rate : annual risk-free rate (default 0.0)
    benchmark      : ticker used as market benchmark for beta (default "SPY")
    """
    all_tickers = list({t for w in portfolios.values() for t in w} | {benchmark})
    prices = get_close_prices(all_tickers, start, end)
    benchmark_returns = prices[benchmark].pct_change().dropna()

    metrics = {}
    cum_returns_all = {}
    daily_returns_all = {}

    for name, weights in portfolios.items():
        ret = build_portfolio_returns(prices, weights)
        cum = cumulative_returns(ret)
        cum_returns_all[name] = cum
        daily_returns_all[name] = ret

        beta = portfolio_beta(ret, benchmark_returns)
        alpha = portfolio_alpha(ret, benchmark_returns, beta, risk_free_rate)

        metrics[name] = {
            "Ann. Return (%)":                  round(annualised_return(ret) * 100, 2),
            "Cumulative Return (%)":            round(cum.iloc[-1] * 100, 2),
            "Ann. Volatility (%)":              round(annualised_volatility(ret) * 100, 2),
            "Sharpe Ratio":                     round(sharpe_ratio(ret, risk_free_rate), 4),
            "Sortino Ratio":                    round(sortino_ratio(ret, risk_free_rate), 4),
            "Max Drawdown (%)":                 round(max_drawdown(ret) * 100, 2),
            "Calmar Ratio":                     round(calmar_ratio(ret), 4),
            "Max DD Recovery (days)":           drawdown_recovery_days(ret) or "Not recovered",
            "VaR 95% (%)":                      round(var(ret, 0.95) * 100, 2),
            "CVaR 95% (%)":                     round(cvar(ret, 0.95) * 100, 2),
            f"Beta (vs. {benchmark})":          round(beta, 4),
            f"Correlation (vs. {benchmark})":   round(portfolio_correlation(ret, benchmark_returns), 4),
            f"Alpha (%) (vs. {benchmark})":     round(alpha * 100, 2),
        }

    metrics_df = pd.DataFrame(metrics).T
    plot_cumulative_returns(cum_returns_all, start, end)
    plot_underwater(daily_returns_all)
    plot_monthly_returns(daily_returns_all)
    plot_monte_carlo(daily_returns_all)
    return metrics_df


def plot_monthly_returns(portfolio_returns: dict[str, pd.Series]):
    """Plot a monthly returns heatmap (year × month) for each portfolio."""
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    col_labels = month_labels + ["Ann."]

    n = len(portfolio_returns)
    _fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]

    norm = mcolors.TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10)
    cmap = plt.get_cmap("RdYlGn")

    for ax, (name, daily_ret) in zip(axes, portfolio_returns.items()):
        monthly = (1 + daily_ret).resample("ME").prod() - 1
        monthly_pct = monthly * 100

        pivot = monthly_pct.groupby([monthly_pct.index.year, monthly_pct.index.month]).first()
        pivot = pivot.unstack(level=1)  # columns = months (1..12)
        pivot.columns = [month_labels[m - 1] for m in pivot.columns]
        pivot = pivot.reindex(columns=month_labels)

        annual = monthly_pct.groupby(monthly_pct.index.year).apply(
            lambda x: (1 + x / 100).prod() - 1
        ) * 100
        pivot["Ann."] = annual

        im = ax.imshow(pivot.values, cmap=cmap, norm=norm, aspect="auto")

        ax.set_xticks(range(13))
        ax.set_xticklabels(col_labels)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"{name} — Monthly Returns (%)", fontsize=13, fontweight="bold")

        for row in range(pivot.shape[0]):
            for col in range(pivot.shape[1]):
                val = pivot.values[row, col]
                if not np.isnan(val):
                    color = "white" if abs(val) > 6 else "black"
                    ax.text(col, row, f"{val:.1f}%", ha="center", va="center",
                            fontsize=9, color=color)

        plt.colorbar(im, ax=ax, label="Return (%)", fraction=0.02, pad=0.02)

    plt.tight_layout()
    plt.show()


def plot_monte_carlo(
    portfolio_returns: dict[str, pd.Series],
    n_simulations: int = 500,
    n_days: int = 252,
):
    """Monte Carlo simulation: project each portfolio forward using bootstrapped daily returns."""
    n = len(portfolio_returns)
    _fig, axes = plt.subplots(n, 1, figsize=(14, 5 * n))
    if n == 1:
        axes = [axes]

    rng = np.random.default_rng(42)

    for ax, (name, daily_ret) in zip(axes, portfolio_returns.items()):
        r = daily_ret.dropna().values

        # Bootstrap: sample with replacement from historical daily returns
        sampled = rng.choice(r, size=(n_simulations, n_days), replace=True)
        paths = np.cumprod(1 + sampled, axis=1) - 1  # shape (n_simulations, n_days)

        final_values = paths[:, -1] * 100
        p5  = np.percentile(paths, 5,  axis=0) * 100
        p25 = np.percentile(paths, 25, axis=0) * 100
        p50 = np.percentile(paths, 50, axis=0) * 100
        p75 = np.percentile(paths, 75, axis=0) * 100
        p95 = np.percentile(paths, 95, axis=0) * 100

        days = np.arange(1, n_days + 1)

        # Draw a thin line per simulation (low alpha)
        for i in range(n_simulations):
            ax.plot(days, paths[i] * 100, color="steelblue", alpha=0.04, linewidth=0.5)

        # Confidence bands
        ax.fill_between(days, p5,  p95, alpha=0.15, color="steelblue", label="5–95th pct")
        ax.fill_between(days, p25, p75, alpha=0.30, color="steelblue", label="25–75th pct")
        ax.plot(days, p50, color="navy", linewidth=2, label="Median")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

        # Annotate final percentile values
        for pct_val, label in [(p5[-1], "5th"), (p50[-1], "50th"), (p95[-1], "95th")]:
            ax.annotate(f"{pct_val:.1f}%", xy=(n_days, pct_val),
                        xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color="navy")

        # VaR annotation
        var_val = np.percentile(final_values, 5)
        ax.set_title(
            f"{name} — Monte Carlo ({n_simulations} paths, {n_days} days)   "
            f"|   5th pct final: {var_val:.1f}%   Median: {np.median(final_values):.1f}%   "
            f"95th pct final: {np.percentile(final_values, 95):.1f}%",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlabel("Trading Days")
        ax.set_ylabel("Cumulative Return (%)")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_cumulative_returns(cum_returns: dict[str, pd.Series], start: str, end: str):
    plt.figure(figsize=(12, 6))
    for name, cr in cum_returns.items():
        plt.plot(cr.index, cr * 100, label=name)
    plt.title(f"Portfolio Cumulative Returns ({start} to {end})")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_underwater(daily_returns: dict[str, pd.Series]):
    """Plot the underwater (drawdown) chart for each portfolio.

    Shows the percentage distance from the running peak at every point in time.
    Values are always <= 0; the shaded area highlights how deep and how long
    each portfolio stays below its previous high-water mark.
    """
    n = len(daily_returns)
    _fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, (name, ret) in zip(axes, daily_returns.items()):
        cum = (1 + ret).cumprod()
        peak = cum.cummax()
        drawdown = (cum - peak) / peak * 100  # percentage, always <= 0

        ax.fill_between(drawdown.index, drawdown, 0, color="crimson", alpha=0.55)
        ax.plot(drawdown.index, drawdown, color="darkred", linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()
        ax.annotate(
            f"Max DD: {max_dd:.1f}%",
            xy=(max_dd_date, max_dd),
            xytext=(10, -15),
            textcoords="offset points",
            fontsize=9,
            color="darkred",
            arrowprops={"arrowstyle": "->", "color": "darkred", "lw": 0.8},
        )

        ax.set_title(f"{name} — Underwater Chart (Drawdown from Peak)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Drawdown (%)")
        ax.set_xlabel("Date")
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    START = "2025-01-01"
    END = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

    # --- US portfolios vs SPY ---
    us_portfolios = {
        "US Portfolio": {
            "MSFT": 0.10,
            "GOOGL": 0.10,
            "NVDA": 0.10,
            "AVGO": 0.10,
            "CEG": 0.10,
            "NRG": 0.10,
            "MELI": 0.10,
            "AMZN": 0.10,
            "NFLX": 0.10,
            "JPM": 0.10,
        }
    }

    us_results = compare_portfolios(us_portfolios, start=START, end=END,
                                    risk_free_rate=0.04, benchmark="SPY")

    print("\n=== US Portfolio Comparison ===\n")
    print(us_results.to_string())


# ---------------------------------------------------------------------------
# Forward price simulation
# ---------------------------------------------------------------------------
FORWARD_METHODS = ("block_bootstrap", "gbm", "student_t")
_TRADING_DAYS_PER_MONTH = 21


def _student_t_dof(log_ret: np.ndarray) -> float:
    """Degrees of freedom for a multivariate-t, from pooled excess kurtosis.

    For a Student-t, excess kurtosis = 6 / (nu - 4), so nu = 4 + 6 / k. Clipped
    to [3, 30]: below 3 the variance barely exists, above 30 it is ~normal.
    """
    z = (log_ret - log_ret.mean(0)) / log_ret.std(0, ddof=1)
    k = float(np.mean(z**4) - 3.0)
    return 30.0 if k <= 0.2 else float(np.clip(4.0 + 6.0 / k, 3.0, 30.0))


def simulate_forward_prices(
    prices: pd.DataFrame,
    shares: dict[str, float],
    n_sims: int,
    n_days: int,
    method: str = "block_bootstrap",
    block_size: int = 10,
    mu_override: dict[str, float] | None = None,
    vol_mult: float = 1.0,
    monthly_contribution: float = 0.0,
    rebalance: str = "none",
    seed: int = 42,
) -> dict:
    """Simulate forward prices for every asset jointly and aggregate into portfolio value.

    prices        — historical close prices used for calibration (columns = tickers).
    shares        — open shares per ticker; S_0 is the last close in `prices`.
    method        — "block_bootstrap": resample blocks of whole days of the joint
                    log-return matrix (keeps cross-correlation and some vol clustering);
                    "gbm": correlated normal shocks via Cholesky of the sample covariance;
                    "student_t": same covariance, multivariate-t shocks (fat tails).
    mu_override   — expected annual growth (CAGR, decimal) per ticker; replaces the
                    historical drift of that asset.
    vol_mult      — scales deviations around the drift (1.0 = historical volatility).
    monthly_contribution — cash added every 21 trading days, split by target weights.
    rebalance     — "none" or "monthly" (back to the initial value weights every 21 days).

    Returns a dict with tickers, s0, target weights, value_paths (n_sims, n_days+1),
    asset_final (n_sims, n_assets), asset_pct (5 percentiles × n_days+1 × n_assets
    for P5/P25/P50/P75/P95), invested (n_days+1,) and, for student_t, nu.
    Simulation streams day by day, so memory is O(n_sims × n_days), not × n_assets.
    """
    if method not in FORWARD_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {FORWARD_METHODS}")
    if rebalance not in ("none", "monthly"):
        raise ValueError(f"Unknown rebalance {rebalance!r}; expected 'none' or 'monthly'")

    tickers = [t for t in shares if t in prices.columns and shares[t] > 0]
    if not tickers:
        raise ValueError("None of the open positions has price history.")
    px = prices[tickers].dropna()
    log_ret = np.log(px / px.shift(1)).dropna().to_numpy()
    n_obs, n_assets = log_ret.shape
    if n_obs < max(30, block_size + 1):
        raise ValueError(f"Not enough common price history ({n_obs} days) to calibrate.")

    s0 = px.iloc[-1].to_numpy(dtype=float)
    holdings0 = np.array([shares[t] for t in tickers], dtype=float)
    v0 = float(holdings0 @ s0)
    w_target = holdings0 * s0 / v0

    # Daily log drift per asset: historical, optionally replaced by the user's CAGR.
    mu_hist = log_ret.mean(0)
    mu = mu_hist.copy()
    for j, t in enumerate(tickers):
        if mu_override and t in mu_override and mu_override[t] is not None:
            mu[j] = np.log1p(mu_override[t]) / 252
    resid = log_ret - mu_hist  # de-meaned history, reused by every method

    rng = np.random.default_rng(seed)
    nu = None
    if method == "block_bootstrap":
        n_blocks = int(np.ceil(n_days / block_size))
        starts = rng.integers(0, n_obs - block_size + 1, size=(n_sims, n_blocks))
        day_idx = (starts[..., None] + np.arange(block_size)).reshape(n_sims, -1)[:, :n_days]
    else:
        cov = np.atleast_2d(np.cov(resid, rowvar=False))
        chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n_assets))
        if method == "student_t":
            nu = _student_t_dof(log_ret)
            t_scale = np.sqrt((nu - 2) / nu)  # unit variance, so cov is preserved

    log_price = np.tile(np.log(s0), (n_sims, 1))   # (S, A)
    holdings = np.tile(holdings0, (n_sims, 1))     # (S, A)
    value_paths = np.empty((n_sims, n_days + 1))
    value_paths[:, 0] = v0
    invested = np.empty(n_days + 1)
    invested[0] = v0
    pct_levels = [5, 25, 50, 75, 95]
    asset_pct = np.empty((len(pct_levels), n_days + 1, n_assets))
    asset_pct[:, 0, :] = s0

    for d in range(1, n_days + 1):
        if method == "block_bootstrap":
            shock = resid[day_idx[:, d - 1]]
        else:
            shock = rng.standard_normal((n_sims, n_assets))
            if method == "student_t":
                w = rng.chisquare(nu, size=(n_sims, 1)) / nu
                shock = shock / np.sqrt(w) * t_scale
            shock = shock @ chol.T
        log_price += mu + vol_mult * shock
        price = np.exp(log_price)
        invested[d] = invested[d - 1]

        if d % _TRADING_DAYS_PER_MONTH == 0 and (monthly_contribution or rebalance == "monthly"):
            value = (holdings * price).sum(1, keepdims=True) + monthly_contribution
            invested[d] += monthly_contribution
            if rebalance == "monthly":
                holdings = value * w_target / price
            else:
                holdings = holdings + monthly_contribution * w_target / price

        value_paths[:, d] = (holdings * price).sum(1)
        asset_pct[:, d, :] = np.percentile(price, pct_levels, axis=0)

    return {
        "tickers": tickers,
        "s0": s0,
        "weights": w_target,
        "value_paths": value_paths,
        "asset_final": price,
        "asset_pct": asset_pct,
        "invested": invested,
        "nu": nu,
    }


def forward_summary(value_paths: np.ndarray, invested: np.ndarray, confidence: float = 0.95) -> dict:
    """Summary of a forward simulation, in currency, against the capital invested."""
    final = value_paths[:, -1]
    pnl = final - invested[-1]
    q = np.percentile(pnl, (1 - confidence) * 100)
    running_peak = np.maximum.accumulate(value_paths, axis=1)
    path_mdd = (value_paths / running_peak - 1).min(axis=1)
    return {
        "percentiles": dict(zip(["P5", "P25", "P50", "P75", "P95"],
                                np.percentile(final, [5, 25, 50, 75, 95]))),
        "mean": float(final.mean()),
        "prob_loss": float((pnl < 0).mean()),
        "var": float(-q),
        "cvar": float(-pnl[pnl <= q].mean()),
        "median_max_drawdown": float(np.median(path_mdd)),
        "p95_max_drawdown": float(np.percentile(path_mdd, 5)),
    }


# ---------------------------------------------------------------------------
# Portfolio allocation / optimisation algorithms
# ---------------------------------------------------------------------------
def _cluster_variance(cov: pd.DataFrame, items: list[str]) -> float:
    """Inverse-variance portfolio variance for a subset of assets (HRP helper)."""
    cov_sub = cov.loc[items, items].values
    diag = np.clip(np.diag(cov_sub), 1e-12, None)
    ivp = 1.0 / diag
    ivp = ivp / ivp.sum()
    return float(ivp @ cov_sub @ ivp)


def _correlation_distance_and_linkage(
    clean: pd.DataFrame,
    linkage_method: str = "single",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (distance_matrix, linkage_matrix) from daily asset returns."""
    corr = clean.corr().fillna(0.0).clip(-1.0, 1.0)
    np.fill_diagonal(corr.values, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr.values), 0.0, 1.0))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method=linkage_method)
    return dist, link


def _silhouette_score(dist: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette score on a precomputed distance matrix (pure NumPy)."""
    n = len(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= n:
        return -1.0
    scores = np.zeros(n, dtype=float)
    for i in range(n):
        same = (labels == labels[i])
        same[i] = False
        a = float(dist[i, same].mean()) if same.any() else 0.0
        b = min(float(dist[i, labels == c].mean()) for c in unique if c != labels[i])
        denom = max(a, b)
        scores[i] = (b - a) / denom if denom > 0 else 0.0
    return float(scores.mean())


def _optimal_cluster_labels(dist: np.ndarray, link: np.ndarray, max_k: int = 6) -> np.ndarray:
    """Select cluster assignments maximising silhouette score (for N >= 4)."""
    n = dist.shape[0]
    if n <= 2:
        return np.arange(1, n + 1)
    if n == 3:
        return fcluster(link, t=2, criterion="maxclust")
    upper = min(n - 1, max_k)
    best_k, best_score = 2, -2.0
    best_labels = fcluster(link, t=2, criterion="maxclust")
    for k in range(2, upper + 1):
        lbl = fcluster(link, t=k, criterion="maxclust")
        if len(np.unique(lbl)) < 2:
            continue
        score = _silhouette_score(dist, lbl)
        if score > best_score:
            best_score, best_k, best_labels = score, k, lbl
    return best_labels


def _min_var_from_cov(cov: np.ndarray) -> np.ndarray:
    """Long-only minimum-variance weights for a given covariance matrix."""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    cov_reg = cov + 1e-10 * np.eye(n)
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        lambda w: float(w @ cov_reg @ w),
        w0,
        jac=lambda w: 2.0 * (cov_reg @ w),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if not res.success:
        diag = np.clip(np.diag(cov_reg), 1e-12, None)
        inv = 1.0 / diag
        return inv / inv.sum()
    w = np.clip(res.x, 0.0, None)
    s = float(w.sum())
    return (w / s) if s > 0 else w0


def hrp_weights(
    returns: pd.DataFrame,
    linkage_method: str = "single",
) -> tuple[pd.Series, list[str], np.ndarray]:
    """Hierarchical Risk Parity (Marcos López de Prado, 2016).

    Steps:
      1. Tree clustering on correlation distance d_ij = sqrt(0.5 * (1 - rho_ij)).
      2. Quasi-diagonalisation via hierarchical leaf ordering.
      3. Recursive bisection allocating inversely to cluster variance.

    Returns (weights, sorted_tickers, linkage_matrix).
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n == 0:
        raise ValueError("returns must contain at least one asset")
    if n == 1:
        return pd.Series([1.0], index=tickers), tickers, np.empty((0, 4))
    if len(clean) < 10:
        raise ValueError("Need at least 10 overlapping observations to compute HRP")

    _dist, link = _correlation_distance_and_linkage(clean, linkage_method=linkage_method)
    order_idx = leaves_list(link)
    sorted_tickers = [tickers[i] for i in order_idx]

    cov = clean.cov()
    w = pd.Series(1.0, index=sorted_tickers, dtype=float)
    clusters: list[list[str]] = [sorted_tickers]

    while clusters:
        next_clusters: list[list[str]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            v_left = _cluster_variance(cov, left)
            v_right = _cluster_variance(cov, right)
            denom = v_left + v_right
            alpha = (1.0 - v_left / denom) if denom > 0 else 0.5
            w.loc[left] *= alpha
            w.loc[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    w = w / w.sum()
    return w.reindex(tickers), sorted_tickers, link


def herc_weights(
    returns: pd.DataFrame,
    linkage_method: str = "ward",
) -> pd.Series:
    """Hierarchical Equal Risk Contribution (Thomas Raffinot, 2018).

    Splits top-down along the actual dendrogram branches down to optimal clusters,
    allocating across branches inversely to cluster variance, then applies naive
    inverse-variance risk parity inside each cluster.
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)
    if len(clean) < 10:
        return inverse_variance_weights(clean)

    dist, link = _correlation_distance_and_linkage(clean, linkage_method=linkage_method)
    labels = _optimal_cluster_labels(dist, link)
    cov = clean.cov()
    diag_var = np.clip(np.diag(cov.values), 1e-12, None)

    w = np.ones(n, dtype=float)
    root = to_tree(link)

    def _recurse(node, weight_budget: float):
        leaves = node.pre_order()
        leaf_clusters = {int(labels[idx]) for idx in leaves}
        # Stop at a single cluster or singleton leaf: apply Naive Risk Parity (IVP) inside
        if len(leaf_clusters) <= 1 or node.is_leaf():
            inv_v = 1.0 / diag_var[leaves]
            inv_v = inv_v / inv_v.sum()
            for idx, wi in zip(leaves, inv_v):
                w[idx] = weight_budget * wi
            return

        left_leaves = node.left.pre_order()
        right_leaves = node.right.pre_order()
        v_left = _cluster_variance(cov, [tickers[i] for i in left_leaves])
        v_right = _cluster_variance(cov, [tickers[i] for i in right_leaves])
        denom = v_left + v_right
        alpha = (1.0 - v_left / denom) if denom > 0 else 0.5
        _recurse(node.left, weight_budget * alpha)
        _recurse(node.right, weight_budget * (1.0 - alpha))

    _recurse(root, 1.0)
    w = np.clip(w, 0.0, None)
    return pd.Series(w / w.sum(), index=tickers)


def nco_weights(
    returns: pd.DataFrame,
    linkage_method: str = "ward",
) -> pd.Series:
    """Nested Clustered Optimization (Marcos López de Prado, 2019).

    1. Cluster assets using hierarchical correlation clustering.
    2. Compute minimum-variance weights within each cluster (intra-cluster).
    3. Compute minimum-variance weights across the reduced cluster covariance matrix.
    4. Multiply intra-cluster by inter-cluster weights.
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 2:
        return min_variance_weights(clean)
    if len(clean) < 10:
        return inverse_variance_weights(clean)

    dist, link = _correlation_distance_and_linkage(clean, linkage_method=linkage_method)
    labels = _optimal_cluster_labels(dist, link)
    unique_clusters = sorted(np.unique(labels))
    k = len(unique_clusters)
    if k <= 1 or k >= n:
        return min_variance_weights(clean)

    cov_full = clean.cov().values * 252
    w_intra = np.zeros((n, k), dtype=float)
    for col_idx, cl_id in enumerate(unique_clusters):
        members = np.where(labels == cl_id)[0]
        cov_sub = cov_full[np.ix_(members, members)]
        w_intra[members, col_idx] = _min_var_from_cov(cov_sub)

    cov_reduced = w_intra.T @ cov_full @ w_intra
    w_inter = _min_var_from_cov(cov_reduced)
    w = np.clip(w_intra @ w_inter, 0.0, None)
    s = float(w.sum())
    return pd.Series((w / s) if s > 0 else np.full(n, 1.0 / n), index=tickers)


def inverse_volatility_weights(returns: pd.DataFrame) -> pd.Series:
    """Inverse-volatility allocation: w_i proportional to 1 / sigma_i."""
    clean = returns.dropna()
    vol = clean.std().clip(lower=1e-12)
    inv = 1.0 / vol
    return inv / inv.sum()


def inverse_variance_weights(returns: pd.DataFrame) -> pd.Series:
    """Inverse-variance portfolio (IVP): w_i proportional to 1 / sigma_i^2."""
    clean = returns.dropna()
    var_s = clean.var().clip(lower=1e-12)
    inv = 1.0 / var_s
    return inv / inv.sum()


def min_variance_weights(returns: pd.DataFrame) -> pd.Series:
    """Long-only Global Minimum Variance Portfolio (GMVP) weights."""
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)
    cov = clean.cov().values * 252
    return pd.Series(_min_var_from_cov(cov), index=tickers)


def max_sharpe_weights(returns: pd.DataFrame, risk_free_rate: float = 0.0) -> pd.Series:
    """Long-only Markowitz maximum Sharpe ratio (tangency) portfolio weights."""
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)
    mu = clean.mean().values * 252
    cov = clean.cov().values * 252 + 1e-10 * np.eye(n)
    w0 = np.full(n, 1.0 / n)

    def _neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(max(float(w @ cov @ w), 1e-16))
        return -float((w @ mu - risk_free_rate) / vol)

    res = minimize(
        _neg_sharpe,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if not res.success:
        return min_variance_weights(clean)
    w = np.clip(res.x, 0.0, None)
    return pd.Series(w / w.sum(), index=tickers)


def black_litterman_weights(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    prior_weights: dict[str, float] | None = None,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> pd.Series:
    """Empirical Black-Litterman long-only portfolio weights.

    Shrinks noisy historical sample excess returns (views Q) toward equilibrium
    implied excess returns Pi = delta * Sigma * w_prior using uncertainty
    Omega = diag(tau * Sigma), then solves for the long-only tangency portfolio
    under the posterior (mu_BL, Sigma_BL).
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)

    cov = clean.cov().values * 252 + 1e-10 * np.eye(n)
    if prior_weights:
        w_eq = np.array([max(float(prior_weights.get(t, 0.0)), 0.0) for t in tickers], dtype=float)
        w_eq = (w_eq / w_eq.sum()) if w_eq.sum() > 0 else np.full(n, 1.0 / n)
    else:
        w_eq = np.full(n, 1.0 / n)

    pi = risk_aversion * (cov @ w_eq)                       # implied equilibrium excess return
    q = clean.mean().values * 252 - risk_free_rate          # historical excess return views
    tau_cov = tau * cov
    omega_diag = np.clip(np.diag(tau_cov), 1e-10, None)     # view uncertainty diagonal

    tau_cov_inv = np.linalg.inv(tau_cov)
    omega_inv = np.diag(1.0 / omega_diag)
    m_post = np.linalg.inv(tau_cov_inv + omega_inv)
    mu_bl = m_post @ (tau_cov_inv @ pi + omega_inv @ q)
    cov_bl = cov + m_post + 1e-10 * np.eye(n)

    w0 = np.full(n, 1.0 / n)

    def _neg_bl_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(max(float(w @ cov_bl @ w), 1e-16))
        return -float((w @ mu_bl) / vol)

    res = minimize(
        _neg_bl_sharpe,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if not res.success:
        return min_variance_weights(clean)
    w = np.clip(res.x, 0.0, None)
    return pd.Series(w / w.sum(), index=tickers)


def kelly_weights(returns: pd.DataFrame) -> pd.Series:
    """Long-only multivariate Kelly Criterion (maximises expected log-growth rate).

    Solves max_{w >= 0, sum(w)=1} (1/T) * sum_t log(1 + w^T r_t).
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)

    r_mat = clean.values
    w0 = np.full(n, 1.0 / n)

    def _neg_log_growth(w: np.ndarray) -> float:
        gross = np.clip(1.0 + r_mat @ w, 1e-8, None)
        return -float(np.mean(np.log(gross)))

    def _grad(w: np.ndarray) -> np.ndarray:
        gross = np.clip(1.0 + r_mat @ w, 1e-8, None)
        return -np.mean(r_mat / gross[:, None], axis=0)

    res = minimize(
        _neg_log_growth,
        w0,
        jac=_grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if not res.success:
        return min_variance_weights(clean)
    w = np.clip(res.x, 0.0, None)
    return pd.Series(w / w.sum(), index=tickers)


def risk_parity_weights(returns: pd.DataFrame) -> pd.Series:
    """Equal Risk Contribution (ERC / Risk Parity) via Spinu's convex formulation."""
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)
    cov = clean.cov().values * 252 + 1e-10 * np.eye(n)
    inv_vol = 1.0 / np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    x0 = inv_vol / inv_vol.sum()

    def _obj(x: np.ndarray) -> float:
        return 0.5 * float(x @ cov @ x) - float(np.sum(np.log(x)) / n)

    def _grad(x: np.ndarray) -> np.ndarray:
        return (cov @ x) - (1.0 / (n * x))

    res = minimize(
        _obj,
        x0,
        jac=_grad,
        method="L-BFGS-B",
        bounds=[(1e-8, None)] * n,
    )
    if not res.success:
        return inverse_volatility_weights(clean)
    w = np.clip(res.x, 0.0, None)
    return pd.Series(w / w.sum(), index=tickers)


def mean_cvar_weights(
    returns: pd.DataFrame,
    confidence: float = 0.95,
) -> pd.Series:
    """Long-only Mean-CVaR optimisation (Rockafellar & Uryasev, 2000).

    Minimises daily Conditional Value-at-Risk at `confidence` via exact linear
    programming (HiGHS) subject to expected return >= equal-weight mean return.
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)
    r_mat = clean.values
    t_obs = r_mat.shape[0]
    if t_obs < 20:
        return min_variance_weights(clean)

    alpha_tail = max(1.0 - confidence, 1e-4)
    # Variables: [w_0..w_{n-1}, zeta, u_0..u_{T-1}]
    n_vars = n + 1 + t_obs
    c = np.zeros(n_vars, dtype=float)
    c[n] = 1.0
    c[n + 1:] = 1.0 / (alpha_tail * t_obs)

    # CVaR constraints: -R @ w - zeta - I @ u <= 0
    a_cvar = sparse.hstack([
        sparse.csc_matrix(-r_mat),
        sparse.csc_matrix(-np.ones((t_obs, 1))),
        -sparse.eye(t_obs, format="csc"),
    ], format="csc")

    # Mean-return floor: -mu^T w <= -mu_ew (always feasible since 1/N attains it)
    mu = r_mat.mean(axis=0)
    mu_target = float(mu.mean())
    row_ret = sparse.hstack([
        sparse.csc_matrix(-mu.reshape(1, -1)),
        sparse.csc_matrix((1, 1 + t_obs)),
    ], format="csc")

    a_ub = sparse.vstack([a_cvar, row_ret], format="csc")
    b_ub = np.zeros(t_obs + 1, dtype=float)
    b_ub[-1] = -mu_target

    a_eq = sparse.hstack([
        sparse.csc_matrix(np.ones((1, n))),
        sparse.csc_matrix((1, 1 + t_obs)),
    ], format="csc")
    b_eq = np.array([1.0], dtype=float)

    bounds = [(0.0, 1.0)] * n + [(None, None)] + [(0.0, None)] * t_obs
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        # Fallback to pure Min-CVaR without return floor
        res = linprog(c, A_ub=a_cvar, b_ub=np.zeros(t_obs), A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return min_variance_weights(clean)

    w = np.clip(res.x[:n], 0.0, None)
    s = float(w.sum())
    return pd.Series((w / s) if s > 0 else np.full(n, 1.0 / n), index=tickers)


def robust_optimization_weights(
    returns: pd.DataFrame,
    risk_aversion: float = 2.5,
    uncertainty_conf: float = 0.90,
    cov_shrinkage: float = 0.20,
) -> pd.Series:
    """Worst-case Mean-Variance Robust Optimization with ellipsoidal uncertainty.

    Combines diagonal covariance shrinkage with an ellipsoidal uncertainty set
    around sample expected returns:
      max_{w >= 0, sum(w)=1}  w^T mu - kappa * sqrt(w^T Sigma_rob w) - (lambda/2) w^T Sigma_rob w
    where kappa = sqrt(chi2_{N, conf} / T_years).
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)

    t_obs = len(clean)
    t_years = max(t_obs / 252.0, 1.0 / 12.0)
    mu = clean.mean().values * 252
    cov_raw = clean.cov().values * 252
    cov_diag = np.diag(np.diag(cov_raw))
    cov_rob = (1.0 - cov_shrinkage) * cov_raw + cov_shrinkage * cov_diag + 1e-10 * np.eye(n)

    kappa = float(np.sqrt(chi2.ppf(uncertainty_conf, df=n) / t_years))
    w0 = np.full(n, 1.0 / n)

    def _neg_robust_util(w: np.ndarray) -> float:
        var_w = max(float(w @ cov_rob @ w), 1e-16)
        vol_w = np.sqrt(var_w)
        util = float(w @ mu) - kappa * vol_w - 0.5 * risk_aversion * var_w
        return -util

    def _grad(w: np.ndarray) -> np.ndarray:
        cov_w = cov_rob @ w
        var_w = max(float(w @ cov_w), 1e-16)
        vol_w = np.sqrt(var_w)
        return -(mu - (kappa / vol_w) * cov_w - risk_aversion * cov_w)

    res = minimize(
        _neg_robust_util,
        w0,
        jac=_grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if not res.success:
        return min_variance_weights(clean)
    w = np.clip(res.x, 0.0, None)
    s = float(w.sum())
    return pd.Series((w / s) if s > 0 else w0, index=tickers)


def resampled_efficiency_weights(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    n_resamples: int = 100,
    seed: int = 42,
) -> pd.Series:
    """Michaud Resampled Efficiency (Richard Michaud, 1998).

    Draws `n_resamples` Monte Carlo return histories of the same length T from
    N(mu_hat, Sigma_hat), solves the long-only tangency portfolio on each
    resample, and averages the resulting optimal weights.
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    if n <= 1:
        return pd.Series([1.0] * n, index=tickers)

    t_obs = len(clean)
    mu_daily = clean.mean().values
    cov_daily = clean.cov().values
    chol = np.linalg.cholesky(cov_daily + 1e-12 * np.eye(n))
    rng = np.random.default_rng(seed)

    bounds = [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    w0 = np.full(n, 1.0 / n)

    acc = np.zeros(n, dtype=float)
    valid_runs = 0
    for _ in range(n_resamples):
        sim_r = mu_daily + rng.standard_normal((t_obs, n)) @ chol.T
        mu_s = sim_r.mean(axis=0) * 252
        cov_s = np.cov(sim_r, rowvar=False) * 252 + 1e-10 * np.eye(n)

        if np.all(mu_s <= risk_free_rate):
            w_m = _min_var_from_cov(cov_s)
        else:
            def _neg_sr(w: np.ndarray, _mu=mu_s, _cov=cov_s) -> float:
                vol = np.sqrt(max(float(w @ _cov @ w), 1e-16))
                return -float((w @ _mu - risk_free_rate) / vol)

            res = minimize(_neg_sr, w0, method="SLSQP", bounds=bounds, constraints=cons)
            if res.success:
                w_m = np.clip(res.x, 0.0, None)
                s = float(w_m.sum())
                w_m = (w_m / s) if s > 0 else w0
            else:
                w_m = _min_var_from_cov(cov_s)

        acc += w_m
        valid_runs += 1

    w_avg = acc / max(valid_runs, 1)
    w_avg = np.clip(w_avg, 0.0, None)
    return pd.Series(w_avg / w_avg.sum(), index=tickers)


def compute_allocation_strategies(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    hrp_linkage: str = "single",
    prior_weights: dict[str, float] | None = None,
) -> dict:
    """Compute weights across Classic, Risk-Based, Hierarchical/ML and Tail/Robust families.

    Returns dict with keys:
      'weights'     : DataFrame (index=tickers, columns=strategy names, values sum to 1)
      'hrp_order'   : list[str] quasi-diagonalised asset order from HRP
      'hrp_linkage' : linkage matrix from scipy.cluster.hierarchy.linkage
    """
    clean = returns.dropna()
    tickers = list(clean.columns)
    n = len(tickers)
    w_hrp, hrp_order, link = hrp_weights(clean, linkage_method=hrp_linkage)
    weights_df = pd.DataFrame({
        # Clássicos (Baseados em Retorno e Risco)
        "Markowitz (Máximo Sharpe)":                  max_sharpe_weights(clean, risk_free_rate=risk_free_rate),
        "Black-Litterman":                            black_litterman_weights(clean, risk_free_rate=risk_free_rate, prior_weights=prior_weights),
        "Kelly Criterion":                            kelly_weights(clean),
        # Baseados em Risco (Ignoram Retornos Esperados)
        "Equal Weight (1/N)":                         pd.Series(1.0 / n, index=tickers),
        "Global Minimum Variance (GMVP)":             min_variance_weights(clean),
        "Inverse Volatility / Inverse Variance (IVP)": inverse_variance_weights(clean),
        "Risk Parity / ERC":                          risk_parity_weights(clean),
        # Família Hierárquica e Machine Learning
        "HRP (Hierarchical Risk Parity)":             w_hrp,
        "HERC (Hierarchical Equal Risk Contribution)": herc_weights(clean, linkage_method=hrp_linkage),
        "NCO (Nested Clustered Optimization)":        nco_weights(clean, linkage_method=hrp_linkage),
        # Foco em Risco de Cauda e Robustez
        "Mean-CVaR (Conditional Value at Risk)":      mean_cvar_weights(clean, confidence=0.95),
        "Otimização Robusta (Robust Optimization)":   robust_optimization_weights(clean),
        "Resampled Efficiency (Michaud)":             resampled_efficiency_weights(clean, risk_free_rate=risk_free_rate),
    }).reindex(tickers)
    return {
        "weights": weights_df,
        "hrp_order": hrp_order,
        "hrp_linkage": link,
    }
