from datetime import date, datetime, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats
import streamlit as st
from plotly.subplots import make_subplots

from portfolio import (
    annualised_return,
    annualised_volatility,
    build_portfolio_returns,
    calmar_ratio,
    conditional_betas,
    coskewness,
    coskewness_jackknife,
    cumulative_returns,
    cvar,
    drawdown_recovery_days,
    forward_summary,
    get_close_prices,
    hill_estimator,
    max_drawdown,
    portfolio_alpha,
    portfolio_beta,
    portfolio_correlation,
    sharpe_ratio,
    simulate_forward_prices,
    skewness_ci,
    sortino_ratio,
    stable_tail_index,
    tail_ratio,
    var,
)

# ---------------------------------------------------------------------------
# Price-download failure modes
# ---------------------------------------------------------------------------
# yfinance returns an empty frame for most bad inputs (unknown ticker, inverted
# or unparseable dates), so the cases that actually raise are:
#   OSError    — network/HTTP failure (requests' exceptions subclass OSError)
#   KeyError   — the response has no "Close" column
#   ValueError — nothing to concatenate (e.g. an empty ticker list)
#   IndexError — ticker list indexed while empty
PRICE_FETCH_ERRORS = (OSError, KeyError, ValueError, IndexError)


# ---------------------------------------------------------------------------
# Sample-size floors for the per-stock tail table
# ---------------------------------------------------------------------------
# Tail statistics need history. A 50-session sample produced conditional betas of
# 4.4 and 8.9 in testing — noise, not risk — so anything under a year of trading
# days is shown apart from the comparable names instead of alongside them.
MIN_TAIL_OBSERVATIONS = 252
# Below this, percentile-based measures stop meaning anything at all: VaR 99 %
# would be read off a single observation.
MIN_COMPUTABLE_OBSERVATIONS = 30


# ---------------------------------------------------------------------------
# Date helper
# ---------------------------------------------------------------------------
def today() -> date:
    """Current date in the machine's local timezone.

    Built from a tz-aware datetime rather than date.today() so the value is
    unambiguous (and so ruff's DTZ011 stays quiet).
    """
    return datetime.now(timezone.utc).astimezone().date()


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Portfolio Analyser", page_icon="📈", layout="wide")
st.title("📈 Portfolio Analyser")

# ---------------------------------------------------------------------------
# Sidebar — analysis settings only
# ---------------------------------------------------------------------------
st.sidebar.header("Settings")
start_date  = st.sidebar.date_input("Start date", value=date(2023, 1, 1))
end_date    = st.sidebar.date_input("End date",   value=today())
benchmark   = st.sidebar.text_input("Benchmark ticker", value="SPY")
rfr         = st.sidebar.number_input("Risk-free rate (%)", value=4.0, step=0.25) / 100
roll_window = st.sidebar.number_input("Rolling vol. window (days)", min_value=5, max_value=252, value=21, step=1)
mc_sims     = st.sidebar.number_input("Monte Carlo simulations", min_value=100, max_value=2000, value=500, step=100)
mc_days     = st.sidebar.number_input("Monte Carlo horizon (days)", min_value=21, max_value=1260, value=252, step=21)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "portfolios" not in st.session_state:
    st.session_state.portfolios = {"My Portfolio": []}

# ---------------------------------------------------------------------------
# Heatmap helpers (used in both Analysis and Stock Analysis tabs)
# ---------------------------------------------------------------------------
_month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_col_labels = _month_labels + ["Ann.", "Cum."]

def build_heatmap_pivot(daily_ret):
    monthly     = (1 + daily_ret).resample("ME").prod() - 1
    monthly_pct = monthly * 100
    pivot = monthly_pct.groupby([monthly_pct.index.year, monthly_pct.index.month]).first()
    pivot = pivot.unstack(level=1)
    pivot.columns = [_month_labels[m - 1] for m in pivot.columns]
    pivot = pivot.reindex(columns=_month_labels)
    annual = monthly_pct.groupby(monthly_pct.index.year).apply(
        lambda x: (1 + x / 100).prod() - 1
    ) * 100
    pivot["Ann."] = annual
    monthly_sorted = monthly_pct.sort_index()
    cum_factors = (1 + monthly_sorted / 100).cumprod()
    cum_by_year = cum_factors.groupby(cum_factors.index.year).last()
    pivot["Cum."] = (cum_by_year - 1) * 100
    return pivot

def draw_heatmap_plotly(name, daily_ret):
    pivot = build_heatmap_pivot(daily_ret)
    z     = pivot.values
    text  = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:.1f}%")(z))
    fig = go.Figure(go.Heatmap(
        z=z,
        x=_col_labels,
        y=[str(yr) for yr in pivot.index],
        colorscale="RdYlGn",
        zmid=0,
        zmin=-10,
        zmax=10,
        text=text,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorbar={"title": "Return (%)"},
        hovertemplate="Year: %{y}<br>Period: %{x}<br>Return: %{z:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title={"text": f"{name} — Monthly Returns (%)", "font": {"size": 14}},
        xaxis={"side": "bottom"},
        yaxis={"autorange": "reversed"},
        height=max(250, 60 * len(pivot.index) + 100),
        margin={"l": 60, "r": 60, "t": 60, "b": 40},
    )
    st.plotly_chart(fig, width='stretch')

def _fan_chart(fig, x, paths, *, fill_rgb, path_color, median_color,
               row=None, col=None, show_legend=True, max_lines=None):
    """Add simulated paths, 5–95 / 25–75 percentile bands and the median to `fig`.

    `paths` has shape (n_sims, len(x)). Returns the (p5, p50, p95) arrays so the
    caller can annotate end values. `max_lines` caps how many raw paths are drawn.
    Pass `row` only for figures built with make_subplots.
    """
    pos = {} if row is None else {"row": row, "col": col or 1}
    p5, p25, p50, p75, p95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    x_list = list(x)

    # Batch all simulation paths into one trace with None separators
    xs, ys = [], []
    for path in paths[:max_lines]:
        xs.extend([*x_list, None])
        ys.extend([*path.tolist(), None])
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines",
        line={"color": path_color, "width": 0.5},
        opacity=0.08, name="Simulations", showlegend=show_legend,
    ), **pos)

    for hi, lo, alpha, label in [(p95, p5, 0.15, "5–95th pct"), (p75, p25, 0.30, "25–75th pct")]:
        fig.add_trace(go.Scatter(x=x_list, y=hi, mode="lines", line={"width": 0},
                                 showlegend=False), **pos)
        fig.add_trace(go.Scatter(x=x_list, y=lo, fill="tonexty",
                                 fillcolor=f"rgba({fill_rgb},{alpha})", line={"width": 0},
                                 name=label, showlegend=show_legend), **pos)

    fig.add_trace(go.Scatter(x=x_list, y=p50, mode="lines",
                             line={"color": median_color, "width": 2},
                             name="Median", showlegend=show_legend), **pos)
    return p5, p50, p95


# ---------------------------------------------------------------------------
# Portfolio helpers
# ---------------------------------------------------------------------------
def _portfolio_weights(purchases: list[dict]) -> dict[str, float]:
    """Derive normalised weights using remaining cost basis (net shares × avg buy price)."""
    buy_shares: dict[str, float] = {}
    buy_cost:   dict[str, float] = {}
    sell_shares: dict[str, float] = {}
    for p in purchases:
        t = p["ticker"]
        if p.get("type", "buy") == "buy":
            buy_shares[t] = buy_shares.get(t, 0.0) + p["shares"]
            buy_cost[t]   = buy_cost.get(t, 0.0)   + p["total"]
        else:
            sell_shares[t] = sell_shares.get(t, 0.0) + p["shares"]
    net: dict[str, float] = {}
    for t, bs in buy_shares.items():
        ns = bs - sell_shares.get(t, 0.0)
        if ns > 0 and bs > 0:
            net[t] = ns * (buy_cost[t] / bs)
    s = sum(net.values())
    return {t: v / s for t, v in net.items()} if s > 0 else {}


def _net_shares(purchases: list[dict]) -> dict[str, float]:
    """Net open shares per ticker (buys − sells)."""
    net: dict[str, float] = {}
    for p in purchases:
        sign = 1.0 if p.get("type", "buy") == "buy" else -1.0
        net[p["ticker"]] = net.get(p["ticker"], 0.0) + sign * p["shares"]
    return {t: s for t, s in net.items() if s > 1e-9}


def _close_price_on(ticker: str, date_str: str) -> float | None:
    """Close price of `ticker` on the first trading day on/after `date_str`."""
    end = (pd.Timestamp(date_str) + timedelta(days=10)).strftime("%Y-%m-%d")
    try:
        px = get_close_prices([ticker], date_str, end)
    except PRICE_FETCH_ERRORS:
        return None
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    if ticker in px.columns:
        s = px[ticker].dropna()
        if not s.empty:
            return float(s.iloc[0])
    return None

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_builder, tab_analysis, tab_forward = st.tabs(
    ["Portfolio Builder", "Analysis", "Forward Simulator"]
)

# ===========================================================================
# TAB 1 — Portfolio Builder
# ===========================================================================
with tab_builder:
    st.header("Build your portfolios")

    # --- Add / remove portfolios ---
    col_add, col_del = st.columns(2)
    with col_add:
        new_name = st.text_input("New portfolio name", placeholder="e.g. Balanced")
        if st.button("Add portfolio", width='stretch') and new_name:
            if new_name not in st.session_state.portfolios:
                st.session_state.portfolios[new_name] = []
                st.rerun()
            else:
                st.warning("Name already exists.")
    with col_del:
        del_name = st.selectbox("Remove portfolio", ["—"] + list(st.session_state.portfolios))
        if st.button("Remove portfolio", width='stretch') and del_name != "—":
            st.session_state.portfolios.pop(del_name, None)
            st.rerun()

    st.divider()

    if not st.session_state.portfolios:
        st.info("No portfolios yet — add one above.")
    else:
        port_tabs = st.tabs(list(st.session_state.portfolios.keys()))
        for ptab, port_name in zip(port_tabs, list(st.session_state.portfolios.keys())):
            with ptab:
                purchases = st.session_state.portfolios[port_name]

                # ── Input mode selector ──────────────────────────────────────
                mode = st.radio(
                    "Input mode",
                    ["Detailed", "Simple"],
                    horizontal=True,
                    key=f"mode_{port_name}",
                    help=(
                        "Detailed: enter shares, price and date for each buy/sell. "
                        "Simple: enter just a ticker and a date — the app fetches the "
                        "close price on that date and invests a fixed amount per position."
                    ),
                )
                st.divider()

                if mode == "Detailed":
                    # ── Add purchase form ────────────────────────────────────
                    st.markdown("#### Add Purchase")
                    r1c1, r1c2 = st.columns([2, 2])
                    with r1c1:
                        new_ticker = st.text_input(
                            "Ticker", key=f"tick_{port_name}", placeholder="e.g. AAPL",
                        ).upper().strip()
                    with r1c2:
                        new_date = st.date_input(
                            "Purchase date", key=f"date_{port_name}", value=today(),
                        )

                    r2c1, r2c2, r2c3 = st.columns([2, 2, 2])
                    with r2c1:
                        new_shares = st.number_input(
                            "Number of shares", key=f"shares_{port_name}",
                            min_value=0.0001, value=1.0, step=1.0, format="%.4g",
                        )
                    with r2c2:
                        new_price = st.number_input(
                            "Price per share", key=f"price_{port_name}",
                            min_value=0.0001, value=100.0, step=0.01, format="%.2f",
                        )
                    with r2c3:
                        st.metric("Total invested", f"${new_shares * new_price:,.2f}")

                    if st.button("Add Purchase", key=f"add_{port_name}", width='stretch') \
                            and new_ticker:
                        purchases.append({
                            "type":   "buy",
                            "ticker": new_ticker,
                            "date":   new_date.strftime("%Y-%m-%d"),
                            "shares": new_shares,
                            "price":  new_price,
                            "total":  round(new_shares * new_price, 2),
                        })
                        st.rerun()

                    st.divider()

                    # ── Add sale form ────────────────────────────────────────
                    st.markdown("#### Add Sale")
                    s1c1, s1c2 = st.columns([2, 2])
                    with s1c1:
                        sell_ticker = st.text_input(
                            "Ticker", key=f"sell_tick_{port_name}", placeholder="e.g. AAPL",
                        ).upper().strip()
                    with s1c2:
                        sell_date = st.date_input(
                            "Sale date", key=f"sell_date_{port_name}", value=today(),
                        )

                    s2c1, s2c2, s2c3 = st.columns([2, 2, 2])
                    with s2c1:
                        sell_shares = st.number_input(
                            "Number of shares", key=f"sell_shares_{port_name}",
                            min_value=0.0001, value=1.0, step=1.0, format="%.4g",
                        )
                    with s2c2:
                        sell_price = st.number_input(
                            "Sale price per share", key=f"sell_price_{port_name}",
                            min_value=0.0001, value=100.0, step=0.01, format="%.2f",
                        )
                    with s2c3:
                        st.metric("Total received", f"${sell_shares * sell_price:,.2f}")

                    if st.button("Add Sale", key=f"addsell_{port_name}", width='stretch') \
                            and sell_ticker:
                        purchases.append({
                            "type":   "sell",
                            "ticker": sell_ticker,
                            "date":   sell_date.strftime("%Y-%m-%d"),
                            "shares": sell_shares,
                            "price":  sell_price,
                            "total":  round(sell_shares * sell_price, 2),
                        })
                        st.rerun()

                else:
                    # ── Simple mode: ticker + date only ──────────────────────
                    st.markdown("#### Add Position (simple)")
                    st.caption(
                        "Enter a ticker and a date. The app fetches the close price "
                        "on that date and buys the configured amount per position."
                    )
                    invest_amt = st.number_input(
                        "Investment per position ($)", key=f"simp_amt_{port_name}",
                        min_value=0.01, value=5000.0, step=100.0, format="%.2f",
                    )

                    sp1, sp2 = st.columns([2, 2])
                    with sp1:
                        simp_ticker = st.text_input(
                            "Ticker", key=f"simp_tick_{port_name}", placeholder="e.g. AAPL",
                        ).upper().strip()
                    with sp2:
                        simp_date = st.date_input(
                            "Start date", key=f"simp_date_{port_name}", value=today(),
                        )

                    if st.button("Add Position", key=f"simp_add_{port_name}", width='stretch') \
                            and simp_ticker:
                        with st.spinner(f"Fetching {simp_ticker} price…"):
                            px = _close_price_on(simp_ticker, simp_date.strftime("%Y-%m-%d"))
                        if px is None or px <= 0:
                            st.error(
                                f"Could not fetch a price for {simp_ticker} on/after "
                                f"{simp_date:%Y-%m-%d}. Check the ticker and date."
                            )
                        else:
                            shares = invest_amt / px
                            purchases.append({
                                "type":   "buy",
                                "ticker": simp_ticker,
                                "date":   simp_date.strftime("%Y-%m-%d"),
                                "shares": shares,
                                "price":  round(px, 4),
                                "total":  round(shares * px, 2),
                            })
                            st.success(
                                f"Bought ${invest_amt:,.2f} of {simp_ticker} "
                                f"({shares:.4g} shares @ ${px:,.2f})."
                            )
                            st.rerun()

                    st.divider()

                    # ── Simple sale: sell full position by ticker + date ─────
                    st.markdown("#### Close Position (simple)")
                    st.caption(
                        "Select an open position and a date. The app sells all its "
                        "shares at the close price on that date."
                    )
                    open_positions = _net_shares(purchases)
                    ss1, ss2 = st.columns([2, 2])
                    with ss1:
                        simp_sell_ticker = st.selectbox(
                            "Position to close", ["—"] + list(open_positions.keys()),
                            key=f"simp_sell_tick_{port_name}",
                        )
                    with ss2:
                        simp_sell_date = st.date_input(
                            "Sale date", key=f"simp_sell_date_{port_name}", value=today(),
                        )

                    if st.button("Close Position", key=f"simp_sell_{port_name}", width='stretch') \
                            and simp_sell_ticker != "—":
                        with st.spinner(f"Fetching {simp_sell_ticker} price…"):
                            px = _close_price_on(simp_sell_ticker, simp_sell_date.strftime("%Y-%m-%d"))
                        if px is None or px <= 0:
                            st.error(
                                f"Could not fetch a price for {simp_sell_ticker} on/after "
                                f"{simp_sell_date:%Y-%m-%d}. Check the date."
                            )
                        else:
                            shares = open_positions[simp_sell_ticker]
                            purchases.append({
                                "type":   "sell",
                                "ticker": simp_sell_ticker,
                                "date":   simp_sell_date.strftime("%Y-%m-%d"),
                                "shares": shares,
                                "price":  round(px, 4),
                                "total":  round(shares * px, 2),
                            })
                            st.success(
                                f"Sold {shares:.4g} shares of {simp_sell_ticker} "
                                f"@ ${px:,.2f} (${shares * px:,.2f})."
                            )
                            st.rerun()

                st.divider()

                # ── Allocation summary + pie ─────────────────────────────────
                if not purchases:
                    st.info("No transactions yet — add one above.")
                else:
                    head_l, head_r = st.columns([4, 1])
                    with head_l:
                        st.markdown("#### Allocation (net open positions)")
                    with head_r:
                        if st.button("🗑️ Reset portfolio", key=f"reset_{port_name}",
                                     width='stretch', help="Remove all transactions from this portfolio"):
                            st.session_state.portfolios[port_name] = []
                            st.rerun()
                    _buy_s: dict[str, float] = {}
                    _buy_c: dict[str, float] = {}
                    _sell_s: dict[str, float] = {}
                    for p in purchases:
                        t = p["ticker"]
                        if p.get("type", "buy") == "buy":
                            _buy_s[t] = _buy_s.get(t, 0.0) + p["shares"]
                            _buy_c[t] = _buy_c.get(t, 0.0) + p["total"]
                        else:
                            _sell_s[t] = _sell_s.get(t, 0.0) + p["shares"]
                    totals_by_ticker: dict[str, float] = {}
                    net_shares_by_ticker: dict[str, float] = {}
                    avg_price_by_ticker: dict[str, float] = {}
                    for t, bs in _buy_s.items():
                        ns = bs - _sell_s.get(t, 0.0)
                        if ns > 0 and bs > 0:
                            avg = _buy_c[t] / bs
                            totals_by_ticker[t]     = ns * avg
                            net_shares_by_ticker[t] = ns
                            avg_price_by_ticker[t]  = avg
                    total_portfolio = sum(totals_by_ticker.values())

                    if totals_by_ticker:
                        # Fetch latest close price for open tickers
                        open_tickers = list(totals_by_ticker.keys())
                        latest_prices: dict[str, float] = {}
                        _price_start = (today() - timedelta(days=7)).strftime("%Y-%m-%d")
                        _price_end   = today().strftime("%Y-%m-%d")
                        try:
                            with st.spinner("Fetching latest prices…"):
                                _px = get_close_prices(open_tickers, _price_start, _price_end)
                            for t in open_tickers:
                                if t in _px.columns and not _px[t].dropna().empty:
                                    latest_prices[t] = float(_px[t].dropna().iloc[-1])
                        except PRICE_FETCH_ERRORS:
                            pass  # latest_prices stays empty; column shows N/A

                        left, right = st.columns([3, 2])
                        with left:
                            alloc_rows = []
                            for t, v in sorted(totals_by_ticker.items(), key=lambda x: -x[1]):
                                avg = avg_price_by_ticker[t]
                                cur = latest_prices.get(t)
                                ret = ((cur - avg) / avg * 100) if cur else None
                                alloc_rows.append({
                                    "Ticker":        t,
                                    "Shares":        round(net_shares_by_ticker[t], 2),
                                    "Avg Buy ($)":   avg,
                                    "Net Value ($)": v,
                                    "Weight (%)":    v / total_portfolio * 100,
                                    "Last ($)":      cur,
                                    "Return (%)":    ret,
                                })

                            def _color_return(val):
                                if isinstance(val, (int, float)):
                                    return ("color: #2e7d32; font-weight: bold" if val >= 0
                                            else "color: #c62828; font-weight: bold")
                                return ""

                            _fmt = {
                                "Avg Buy ($)":   "{:.2f}",
                                "Last ($)":      "{:.2f}",
                                "Return (%)":    "{:.2f}",
                                "Net Value ($)": "{:,.2f}",
                                "Weight (%)":    "{:.2f}",
                            }
                            st.dataframe(
                                pd.DataFrame(alloc_rows)
                                  .style
                                  .map(_color_return, subset=["Return (%)"])
                                  .format(_fmt, na_rep="N/A"),
                                width='stretch',
                                hide_index=True,
                            )
                            st.caption(f"Portfolio total: **${total_portfolio:,.2f}**")

                        with right:
                            fig_pie, ax_pie = plt.subplots(figsize=(3.5, 3.5))
                            ax_pie.pie(
                                list(totals_by_ticker.values()),
                                labels=list(totals_by_ticker.keys()),
                                autopct="%1.1f%%",
                                startangle=90,
                                textprops={"fontsize": 9},
                            )
                            ax_pie.axis("equal")
                            plt.tight_layout()
                            st.pyplot(fig_pie)
                            plt.close(fig_pie)
                    else:
                        st.info("All positions are closed (net value = 0).")

                    st.divider()

                    # ── Portfolio value evolution ────────────────────────────
                    st.markdown("#### Portfolio Value Evolution")

                    sorted_txns = sorted(purchases, key=lambda p: p["date"])
                    evo_tickers = sorted({p["ticker"] for p in sorted_txns})
                    first_date  = pd.Timestamp(sorted_txns[0]["date"])
                    today_ts    = pd.Timestamp(today())

                    evo_prices = None
                    try:
                        with st.spinner("Computing portfolio value history…"):
                            evo_prices = get_close_prices(
                                evo_tickers,
                                first_date.strftime("%Y-%m-%d"),
                                (today_ts + timedelta(days=1)).strftime("%Y-%m-%d"),
                            )
                    except PRICE_FETCH_ERRORS as e:
                        st.warning(f"Could not fetch price history: {e}")

                    if evo_prices is not None and not evo_prices.empty:
                        if isinstance(evo_prices.columns, pd.MultiIndex):
                            evo_prices.columns = evo_prices.columns.get_level_values(0)
                        evo_prices = evo_prices.ffill()

                        # Build cumulative shares-held & cost-basis time series
                        shares_held = pd.DataFrame(0.0, index=evo_prices.index, columns=evo_tickers)
                        cost_basis  = pd.Series(0.0, index=evo_prices.index)
                        for p in sorted_txns:
                            sign    = 1.0 if p.get("type", "buy") == "buy" else -1.0
                            tx_date = pd.Timestamp(p["date"])
                            mask    = shares_held.index >= tx_date
                            if p["ticker"] in shares_held.columns:
                                shares_held.loc[mask, p["ticker"]] += sign * p["shares"]
                            cost_basis.loc[mask] += sign * p["total"]

                        # Market value = Σ (shares × close price)
                        market_value = (shares_held * evo_prices[evo_tickers]).sum(axis=1)

                        fig_evo = go.Figure()
                        fig_evo.add_trace(go.Scatter(
                            x=market_value.index, y=market_value.round(2),
                            mode="lines", name="Market Value",
                            line={"color": "steelblue", "width": 2},
                            fill="tozeroy", fillcolor="rgba(70,130,180,0.18)",
                            hovertemplate="%{x|%Y-%m-%d}<br>Value: $%{y:,.2f}<extra></extra>",
                        ))
                        fig_evo.add_trace(go.Scatter(
                            x=cost_basis.index, y=cost_basis.round(2),
                            mode="lines", name="Net Invested (cost basis)",
                            line={"color": "darkorange", "width": 1.5, "dash": "dash"},
                            hovertemplate="%{x|%Y-%m-%d}<br>Cost: $%{y:,.2f}<extra></extra>",
                        ))

                        # Buy/Sell markers on the market-value line
                        marker_x, marker_y, marker_colors, marker_labels = [], [], [], []
                        for p in sorted_txns:
                            tx_date = pd.Timestamp(p["date"])
                            pos     = min(market_value.index.searchsorted(tx_date),
                                          len(market_value.index) - 1)
                            marker_x.append(market_value.index[pos])
                            marker_y.append(market_value.iloc[pos])
                            is_buy  = p.get("type", "buy") == "buy"
                            marker_colors.append("#2e7d32" if is_buy else "#c62828")
                            marker_labels.append(
                                f"{'Buy' if is_buy else 'Sell'} {p['shares']:g} {p['ticker']}"
                                f" @ ${p['price']:.2f}"
                            )
                        fig_evo.add_trace(go.Scatter(
                            x=marker_x, y=marker_y,
                            mode="markers", name="Transactions",
                            marker={"size": 10, "color": marker_colors, "line": {"color": "white", "width": 1.5}},
                            customdata=marker_labels,
                            hovertemplate="<b>%{customdata}</b><br>%{x|%Y-%m-%d}<extra></extra>",
                        ))

                        fig_evo.add_hline(y=0, line={"color": "gray", "dash": "dash", "width": 0.8})
                        fig_evo.update_layout(
                            xaxis_title="Date",
                            yaxis_title="Portfolio Value ($)",
                            yaxis_tickprefix="$",
                            yaxis_tickformat=",.0f",
                            hovermode="x unified",
                            height=400,
                            margin={"t": 20},
                            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
                        )
                        st.plotly_chart(fig_evo, width='stretch')

                        # ── % variation of portfolio vs. cost basis ──────────
                        st.markdown("#### Portfolio Return (%) — Market Value vs. Cost Basis")
                        pct_return = pd.Series(np.nan, index=market_value.index)
                        valid = cost_basis > 0
                        pct_return.loc[valid] = (
                            (market_value.loc[valid] - cost_basis.loc[valid])
                            / cost_basis.loc[valid] * 100
                        )
                        pct_return = pct_return.dropna()

                        if not pct_return.empty:
                            last_pct = pct_return.iloc[-1]
                            line_clr = "#2e7d32" if last_pct >= 0 else "#c62828"
                            fill_clr = ("rgba(46,125,50,0.18)" if last_pct >= 0
                                        else "rgba(198,40,40,0.18)")

                            fig_pct = go.Figure()
                            fig_pct.add_trace(go.Scatter(
                                x=pct_return.index, y=pct_return.round(2),
                                mode="lines", name="Return (%)",
                                line={"color": line_clr, "width": 2},
                                fill="tozeroy", fillcolor=fill_clr,
                                hovertemplate="%{x|%Y-%m-%d}<br>Return: %{y:+.2f}%<extra></extra>",
                            ))
                            fig_pct.add_hline(y=0, line={"color": "gray", "dash": "dash", "width": 0.8})
                            fig_pct.update_layout(
                                xaxis_title="Date",
                                yaxis_title="Return (%)",
                                yaxis_ticksuffix="%",
                                hovermode="x unified",
                                height=300,
                                margin={"t": 20},
                            )
                            st.plotly_chart(fig_pct, width='stretch')

                            pmin = pct_return.min()
                            pmax = pct_return.max()
                            pc1, pc2, pc3 = st.columns(3)
                            pc1.metric("Current Return", f"{last_pct:+.2f}%")
                            pc2.metric("Peak Return",    f"{pmax:+.2f}%",
                                       delta=f"on {pct_return.idxmax().strftime('%Y-%m-%d')}")
                            pc3.metric("Lowest Return",  f"{pmin:+.2f}%",
                                       delta=f"on {pct_return.idxmin().strftime('%Y-%m-%d')}")
                    else:
                        st.info("No price data available to build the evolution chart.")

                    # Summary metrics + realized P&L
                    total_bought = sum(p["total"] for p in purchases if p.get("type","buy")=="buy")
                    total_sold   = sum(p["total"] for p in purchases if p.get("type","buy")!="buy")
                    net_deployed = total_bought - total_sold

                    # Realized P&L via average cost method (chronological)
                    _avg_cost:    dict[str, float] = {}
                    _pos_shares:  dict[str, float] = {}
                    realized_pnl      = 0.0
                    cost_basis_sold   = 0.0
                    for p in sorted(purchases, key=lambda x: x["date"]):
                        t = p["ticker"]
                        if p.get("type", "buy") == "buy":
                            prev_s = _pos_shares.get(t, 0.0)
                            prev_c = _avg_cost.get(t, 0.0)
                            new_s  = prev_s + p["shares"]
                            _avg_cost[t]   = (prev_s * prev_c + p["total"]) / new_s
                            _pos_shares[t] = new_s
                        else:
                            avg  = _avg_cost.get(t, 0.0)
                            realized_pnl    += (p["price"] - avg) * p["shares"]
                            cost_basis_sold += avg * p["shares"]
                            _pos_shares[t]   = _pos_shares.get(t, 0.0) - p["shares"]

                    realized_pct = (realized_pnl / cost_basis_sold * 100
                                    if cost_basis_sold > 0 else 0.0)
                    pnl_sign = "+" if realized_pnl >= 0 else ""

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Total Bought",    f"${total_bought:,.2f}")
                    m2.metric("Total Sold",      f"${total_sold:,.2f}")
                    m3.metric("Net Deployed",    f"${net_deployed:,.2f}")
                    m4.metric("Realized P&L",
                              f"{pnl_sign}${realized_pnl:,.2f}",
                              delta=f"{realized_pct:+.2f}% on sold positions")
                    m5.metric("Realized Return", f"{realized_pct:+.2f}%",
                              delta=f"{pnl_sign}${realized_pnl:,.2f}")

                    st.divider()

                    # ── Transaction history ──────────────────────────────────
                    st.markdown("#### Transaction History")

                    # Sort by date; build running share balance per ticker
                    sorted_idx = sorted(range(len(purchases)),
                                        key=lambda i: purchases[i]["date"])
                    running: dict[str, float] = {}
                    history_rows = []
                    for i in sorted_idx:
                        p    = purchases[i]
                        is_buy = p.get("type", "buy") == "buy"
                        sign = 1.0 if is_buy else -1.0
                        running[p["ticker"]] = running.get(p["ticker"], 0.0) + sign * p["shares"]
                        history_rows.append({
                            "_orig_idx":       i,
                            "Date":            p["date"],
                            "Type":            "Buy" if is_buy else "Sell",
                            "Ticker":          p["ticker"],
                            "Shares":          p["shares"],
                            "Price ($)":       p["price"],
                            "Total ($)":       p["total"],
                            "Balance (shares)": round(running[p["ticker"]], 4),
                        })

                    df_hist = pd.DataFrame(history_rows).drop(columns=["_orig_idx"])
                    df_hist.index = range(1, len(df_hist) + 1)

                    def _style_type(val):
                        return ("color: #2e7d32; font-weight: bold" if val == "Buy"
                                else "color: #c62828; font-weight: bold")

                    st.dataframe(
                        df_hist.style
                            .map(_style_type, subset=["Type"])
                            .format({
                                "Price ($)":        "{:,.2f}",
                                "Total ($)":        "{:,.2f}",
                                "Shares":           "{:,.4g}",
                                "Balance (shares)": "{:,.4g}",
                            }),
                        width='stretch',
                    )

                    # Remove a specific transaction
                    remove_opts = [
                        f"#{sorted_idx[j] + 1} — "
                        f"{'Buy' if purchases[sorted_idx[j]].get('type','buy') == 'buy' else 'Sell'}"
                        f"  {purchases[sorted_idx[j]]['ticker']}"
                        f"  |  {purchases[sorted_idx[j]]['date']}"
                        f"  |  {purchases[sorted_idx[j]]['shares']:g}"
                        f" @ ${purchases[sorted_idx[j]]['price']:.2f}"
                        for j in range(len(sorted_idx))
                    ]
                    rc1, rc2 = st.columns([4, 1])
                    with rc1:
                        to_remove = st.selectbox(
                            "Remove transaction", ["—"] + remove_opts, key=f"del_{port_name}",
                        )
                    with rc2:
                        st.write("")
                        st.write("")
                        if st.button("Remove", key=f"rem_{port_name}", width='stretch') \
                                and to_remove != "—":
                            orig_idx = sorted_idx[remove_opts.index(to_remove)]
                            purchases.pop(orig_idx)
                            st.rerun()

    st.divider()
    if st.button("▶ Run Analysis", type="primary", width='stretch'):
        st.session_state["run_analysis"] = True
        st.rerun()

# ===========================================================================
# TAB 3 — Forward Simulator
# ===========================================================================
# Rendered before the Analysis tab on purpose: Analysis calls st.stop() when it
# has not been run, which would end the script before this tab is drawn.
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_close_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return get_close_prices(list(tickers), start, end)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_forward_sim(prices, shares, n_sims, n_days, method, block_size,
                        mu_override, vol_mult, contribution, rebalance):
    return simulate_forward_prices(
        prices, shares, n_sims, n_days, method=method, block_size=block_size,
        mu_override=mu_override, vol_mult=vol_mult,
        monthly_contribution=contribution, rebalance=rebalance,
    )


_FWD_METHOD_LABELS = {
    "Block bootstrap (histórico conjunto)": "block_bootstrap",
    "GBM correlacionado (normal)":          "gbm",
    "Student-t multivariada (caudas gordas)": "student_t",
}

# A fragment: changing a control here reruns only this function, not the whole
# script. Without it every tweak re-downloaded prices in Portfolio Builder and
# recomputed the entire Analysis tab, so this tab looked frozen for seconds.
@st.fragment
def _forward_simulator():
    st.header("🔮 Forward Price Simulator")
    st.caption(
        "Projeta o preço de cada ativo em conjunto (preservando correlações) a partir "
        "do último fechamento e reagrega no valor da carteira atual (ações em aberto × preço)."
    )

    fwd_ports = {k: v for k, v in st.session_state.portfolios.items() if _net_shares(v)}
    if not fwd_ports:
        st.info("Adicione posições em aberto em **Portfolio Builder** para simular.")
    else:
        st.caption("Ajuste os parâmetros e as premissas e clique em "
                   "**🔄 Atualizar simulação** para recalcular.")
        with st.form("fwd_form"):
            c1, c2, c3, c4 = st.columns(4)
            fwd_name   = c1.selectbox("Portfolio", list(fwd_ports))
            fwd_method = _FWD_METHOD_LABELS[c2.selectbox("Modelo", list(_FWD_METHOD_LABELS))]
            fwd_days   = c3.number_input("Horizonte (pregões)", min_value=21, max_value=1260,
                                         value=252, step=21, key="fwd_days")
            fwd_sims   = c4.number_input("Simulações", min_value=100, max_value=5000,
                                         value=1000, step=100, key="fwd_sims")

            c5, c6, c7, c8, c9 = st.columns(5)
            fwd_calib_start = c5.date_input("Calibrar desde",
                                            value=today() - timedelta(days=3 * 365), key="fwd_calib")
            fwd_vol_mult = c6.slider("Multiplicador de volatilidade", 0.0, 3.0, 1.0, 0.1,
                                     help="1.0 = vol histórica; 1.5 = cenário de estresse.")
            fwd_contrib = c7.number_input("Aporte mensal", min_value=0.0, value=0.0, step=100.0,
                                          help="Somado a cada 21 pregões, dividido pelos pesos-alvo.")
            fwd_rebal = c8.selectbox("Rebalanceamento", ["none", "monthly"],
                                     format_func=lambda s: "Nenhum" if s == "none" else "Mensal")
            fwd_block = c9.number_input("Bloco do bootstrap (pregões)", min_value=1, max_value=63,
                                        value=10, step=1,
                                        help="Só usado no block bootstrap. Blocos maiores preservam "
                                             "mais clustering de volatilidade.")

            fwd_shares = _net_shares(fwd_ports[fwd_name])
            fwd_tickers = tuple(sorted(fwd_shares))
            currency = "R$" if all(t.upper().endswith(".SA") for t in fwd_tickers) else "$"

            with st.spinner("Baixando preços…"):
                try:
                    fwd_prices = _cached_close_prices(
                        fwd_tickers, fwd_calib_start.strftime("%Y-%m-%d"),
                        (today() + timedelta(days=1)).strftime("%Y-%m-%d"),
                    )
                except PRICE_FETCH_ERRORS as e:
                    st.error(f"Falha ao baixar preços: {e}")
                    fwd_prices = None

            if fwd_prices is not None:
                if isinstance(fwd_prices.columns, pd.MultiIndex):
                    fwd_prices.columns = fwd_prices.columns.get_level_values(0)
                missing = [t for t in fwd_tickers if t not in fwd_prices.columns
                           or fwd_prices[t].dropna().empty]
                if missing:
                    st.warning(f"Sem histórico de preço, ignorados: {', '.join(missing)}")
                fwd_shares = {t: s for t, s in fwd_shares.items() if t not in missing}
                calib = fwd_prices[[t for t in fwd_tickers if t not in missing]].dropna()

            ready = fwd_prices is not None and bool(fwd_shares) and len(calib) > 30
            mu_override = {}
            if ready:
                # --- Per-asset assumptions (editable) ---
                log_r = np.log(calib / calib.shift(1)).dropna()
                last_px = calib.iloc[-1]
                pos_val = pd.Series(fwd_shares) * last_px
                assump = pd.DataFrame({
                    "Ações": pd.Series(fwd_shares),
                    "Último preço": last_px,
                    "Peso (%)": pos_val / pos_val.sum() * 100,
                    "Vol. anual hist. (%)": log_r.std() * np.sqrt(252) * 100,
                    "CAGR hist. (%)": np.expm1(log_r.mean() * 252) * 100,
                }).loc[list(fwd_shares)]
                assump["CAGR esperado (%)"] = assump["CAGR hist. (%)"]

                st.markdown("**Premissas por ativo** — edite *CAGR esperado* para montar um cenário.")
                edited = st.data_editor(
                    assump.round(2),
                    disabled=[c for c in assump.columns if c != "CAGR esperado (%)"],
                    width='stretch', key=f"fwd_assump_{fwd_name}",
                )
                st.caption(
                    f"Calibração: {calib.index[0]:%d/%m/%Y} → {calib.index[-1]:%d/%m/%Y} "
                    f"({len(calib)} pregões em comum)."
                )
                mu_override = {t: float(edited.loc[t, "CAGR esperado (%)"]) / 100 for t in edited.index}

            st.form_submit_button("🔄 Atualizar simulação", type="primary")

        if fwd_prices is not None and not ready:
            st.warning("Histórico em comum insuficiente para calibrar (mínimo de 30 pregões).")

        if ready:
            with st.spinner("Simulando…"):
                try:
                    sim = _cached_forward_sim(
                        calib, fwd_shares, int(fwd_sims), int(fwd_days), fwd_method,
                        int(fwd_block), mu_override, float(fwd_vol_mult),
                        float(fwd_contrib), fwd_rebal,
                    )
                except ValueError as e:
                    st.error(str(e))
                    sim = None

            if sim is not None:
                vp, invested = sim["value_paths"], sim["invested"]
                summ = forward_summary(vp, invested)
                v0 = vp[0, 0]
                pct = summ["percentiles"]

                # --- Headline metrics ---
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Valor atual", f"{currency} {v0:,.0f}")
                m2.metric("Mediana no horizonte", f"{currency} {pct['P50']:,.0f}",
                          f"{(pct['P50'] / invested[-1] - 1) * 100:+.1f}% vs investido")
                m3.metric("Prob. de perda", f"{summ['prob_loss'] * 100:.1f}%")
                m4.metric("CVaR 95% (horizonte)", f"{currency} {summ['cvar']:,.0f}",
                          help=f"VaR 95%: {currency} {summ['var']:,.0f}. Perda média nos 5% piores cenários.")
                m5.metric("Max drawdown mediano", f"{summ['median_max_drawdown'] * 100:.1f}%",
                          help=f"Pior 5% dos caminhos: {summ['p95_max_drawdown'] * 100:.1f}%")
                if sim["nu"] is not None:
                    st.caption(f"Graus de liberdade da t estimados pela curtose: ν = {sim['nu']:.1f}")
                if fwd_contrib and fwd_rebal == "none":
                    st.caption("Drawdown inclui o efeito dos aportes, que amortecem quedas.")

                # --- Fan chart of portfolio value ---
                x_dates = pd.bdate_range(calib.index[-1], periods=int(fwd_days) + 1)
                fig_fwd = go.Figure()
                p5, p50, p95 = _fan_chart(fig_fwd, x_dates, vp, fill_rgb="46,139,87",
                                          path_color="seagreen", median_color="darkgreen",
                                          max_lines=200)
                fig_fwd.add_trace(go.Scatter(
                    x=x_dates, y=invested, mode="lines", name="Capital investido",
                    line={"color": "black", "dash": "dash", "width": 1},
                ))
                for val in (p5[-1], p50[-1], p95[-1]):
                    fig_fwd.add_annotation(x=x_dates[-1], y=val, text=f"{currency} {val:,.0f}",
                                           showarrow=False, xanchor="left",
                                           font={"color": "darkgreen", "size": 10})
                fig_fwd.update_layout(height=520, yaxis_title=f"Valor da carteira ({currency})",
                                      xaxis_title="Data (pregões projetados)")
                st.plotly_chart(fig_fwd, width='stretch')

                # --- Final value distribution ---
                final = vp[:, -1]
                fig_hist = go.Figure(go.Histogram(x=final, nbinsx=60,
                                                  marker_color="seagreen", opacity=0.75,
                                                  name="Valor final"))
                for val, lbl, color in [
                    (invested[-1], "Investido", "black"),
                    (invested[-1] - summ["var"], "VaR 95%", "orange"),
                    (invested[-1] - summ["cvar"], "CVaR 95%", "red"),
                    (pct["P50"], "Mediana", "darkgreen"),
                ]:
                    # Labels go in the legend, not on the lines: VaR/CVaR (and
                    # Investido/Mediana) are often close enough for text to overlap.
                    fig_hist.add_vline(x=val, line={"color": color, "dash": "dash"})
                    fig_hist.add_trace(go.Scatter(
                        x=[None], y=[None], mode="lines",
                        line={"color": color, "dash": "dash"},
                        name=f"{lbl}: {currency} {val:,.0f}",
                    ))
                fig_hist.data[0].showlegend = False
                fig_hist.update_layout(
                    height=380, xaxis_title=f"Valor final ({currency})",
                    yaxis_title="Nº de cenários",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                            "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig_hist, width='stretch')

                # --- Per-asset forward prices ---
                st.markdown("**Preço projetado por ativo no horizonte**")
                a_pct = sim["asset_pct"][:, -1, :]  # (5 percentiles, n_assets)
                final_contrib = (np.median(sim["asset_final"], axis=0)
                                 * np.array([fwd_shares[t] for t in sim["tickers"]]))
                per_asset = pd.DataFrame({
                    "Preço atual": sim["s0"],
                    "P5": a_pct[0], "P25": a_pct[1], "P50": a_pct[2],
                    "P75": a_pct[3], "P95": a_pct[4],
                    "Retorno P50 (%)": (a_pct[2] / sim["s0"] - 1) * 100,
                    "Prob. abaixo do atual (%)": (sim["asset_final"] < sim["s0"]).mean(0) * 100,
                }, index=sim["tickers"])
                if not fwd_contrib and fwd_rebal == "none":
                    per_asset["Valor P50 da posição"] = final_contrib
                st.dataframe(per_asset.round(2), width='stretch')

                sel_asset = st.selectbox("Ver bandas de preço do ativo", sim["tickers"])
                j = sim["tickers"].index(sel_asset)
                band = sim["asset_pct"][:, :, j]
                fig_a = go.Figure()
                for hi, lo, alpha, label in [(4, 0, 0.15, "5–95th pct"), (3, 1, 0.30, "25–75th pct")]:
                    fig_a.add_trace(go.Scatter(x=x_dates, y=band[hi], line={"width": 0},
                                               showlegend=False))
                    fig_a.add_trace(go.Scatter(x=x_dates, y=band[lo], fill="tonexty",
                                               fillcolor=f"rgba(46,139,87,{alpha})",
                                               line={"width": 0}, name=label))
                fig_a.add_trace(go.Scatter(x=x_dates, y=band[2], name="Mediana",
                                           line={"color": "darkgreen", "width": 2}))
                hist_tail = calib[sel_asset].iloc[-252:]
                fig_a.add_trace(go.Scatter(x=hist_tail.index, y=hist_tail.values,
                                           name="Histórico", line={"color": "gray", "width": 1.5}))
                fig_a.update_layout(height=400, yaxis_title=f"Preço {sel_asset}")
                st.plotly_chart(fig_a, width='stretch')


with tab_forward:
    _forward_simulator()

# ===========================================================================
# TAB 2 — Analysis
# ===========================================================================
with tab_analysis:
    if not st.session_state.get("run_analysis"):
        st.info("Configure your portfolios in **Portfolio Builder**, then click **▶ Run Analysis**.")
        st.stop()

    portfolios = {k: v for k, v in st.session_state.portfolios.items() if v}
    if not portfolios:
        st.error("Add at least one portfolio with tickers before running.")
        st.stop()

    start_str = start_date.strftime("%Y-%m-%d")
    end_str   = end_date.strftime("%Y-%m-%d")

    with st.spinner("Downloading prices…"):
        all_tickers = list(
            {p["ticker"] for purchases in portfolios.values() for p in purchases} | {benchmark}
        )
        try:
            prices = get_close_prices(all_tickers, start_str, end_str)
        except PRICE_FETCH_ERRORS as e:
            st.error(f"Failed to download prices: {e}")
            st.stop()

    benchmark_returns = prices[benchmark].pct_change(fill_method=None).dropna()

    metrics       = {}
    cum_ret_all   = {}
    daily_ret_all = {}

    for name, purchases in portfolios.items():
        weights = _portfolio_weights(purchases)
        if not weights:
            continue
        ret = build_portfolio_returns(prices, weights)
        cum = cumulative_returns(ret)
        cum_ret_all[name]   = cum
        daily_ret_all[name] = ret

        beta  = portfolio_beta(ret, benchmark_returns)
        alpha = portfolio_alpha(ret, benchmark_returns, beta, rfr)
        rec   = drawdown_recovery_days(ret)

        bm_cagr = annualised_return(benchmark_returns)

        # Volatility drag: arithmetic ann. return − geometric ann. return (CAGR).
        # Exact form, not the σ²/2 approximation — works for fat-tailed series too.
        arith_ann_return = ret.mean() * 252
        geom_ann_return  = annualised_return(ret)
        vol_drag         = arith_ann_return - geom_ann_return

        metrics[name] = {
            "Ann. Return (%)":                round(annualised_return(ret) * 100, 2),
            "CAGR (%)":                       round(annualised_return(ret) * 100, 2),
            f"CAGR {benchmark} (%)":          round(bm_cagr * 100, 2),
            "Ann. Volatility (%)":            round(annualised_volatility(ret) * 100, 2),
            "Volatility Drag (%)":            round(vol_drag * 100, 2),
            "Sharpe Ratio":                   round(sharpe_ratio(ret, rfr), 4),
            "Sortino Ratio":                  round(sortino_ratio(ret, rfr), 4),
            "Calmar Ratio":                   round(calmar_ratio(ret), 4),
            "Max Drawdown (%)":               round(max_drawdown(ret) * 100, 2),
            "Max DD Recovery (days)":         rec if rec is not None else "Not recovered",
            "VaR 95% (%)":                    round(var(ret, 0.95) * 100, 2),
            "CVaR 95% (%)":                   round(cvar(ret, 0.95) * 100, 2),
            f"Beta (vs. {benchmark})":        round(beta, 4),
            f"Correlation (vs. {benchmark})": round(portfolio_correlation(ret, benchmark_returns), 4),
            f"Alpha (%) (vs. {benchmark})":   round(alpha * 100, 2),
            "Cumulative Return (%)":          round(cum.iloc[-1] * 100, 2),
        }

    metrics_df = pd.DataFrame(metrics).T
    cols = list(metrics_df.columns)
    cols.insert(1, cols.pop(cols.index("Cumulative Return (%)")))
    corr_col = f"Correlation (vs. {benchmark})"
    if corr_col in cols:
        cols.append(cols.pop(cols.index(corr_col)))
    metrics_df = metrics_df[cols]
    n = len(daily_ret_all)

    # -----------------------------------------------------------------------
    # Metrics table
    # -----------------------------------------------------------------------
    st.subheader("📊 Metrics")
    st.dataframe(metrics_df, width='stretch')

    # -----------------------------------------------------------------------
    # Cumulative returns
    # -----------------------------------------------------------------------
    st.subheader("📈 Cumulative Returns")
    benchmark_cum = cumulative_returns(benchmark_returns)
    fig_cum = go.Figure()
    for name, cr in cum_ret_all.items():
        fig_cum.add_trace(go.Scatter(x=cr.index, y=(cr * 100).round(2), mode="lines", name=name))
    fig_cum.add_trace(go.Scatter(
        x=benchmark_cum.index, y=(benchmark_cum * 100).round(2),
        mode="lines", name=benchmark,
        line={"color": "gray", "dash": "dash"},
    ))
    fig_cum.add_hline(y=0, line={"color": "red", "dash": "dash", "width": 1})
    fig_cum.update_layout(
        title=f"Cumulative Returns ({start_str} → {end_str})",
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_cum, width='stretch')

    # -----------------------------------------------------------------------
    # Rolling annualised volatility
    # -----------------------------------------------------------------------
    fig_vol = go.Figure()
    for name, daily_ret in daily_ret_all.items():
        roll_vol = daily_ret.rolling(roll_window).std() * np.sqrt(252) * 100
        fig_vol.add_trace(go.Scatter(x=roll_vol.index, y=roll_vol.round(2), mode="lines", name=name))
    bm_roll_vol = benchmark_returns.rolling(roll_window).std() * np.sqrt(252) * 100
    fig_vol.add_trace(go.Scatter(
        x=bm_roll_vol.index, y=bm_roll_vol.round(2),
        mode="lines", name=benchmark,
        line={"color": "gray", "dash": "dash"},
    ))
    fig_vol.update_layout(
        title=f"Rolling Annualised Volatility ({roll_window}-day window)",
        xaxis_title="Date",
        yaxis_title="Annualised Volatility (%)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_vol, width='stretch')

    # -----------------------------------------------------------------------
    # Underwater chart
    # -----------------------------------------------------------------------
    st.subheader("🌊 Underwater Chart (Drawdown from Peak)")
    fig_uw = make_subplots(rows=n, cols=1, shared_xaxes=False,
                           subplot_titles=[f"{nm} — Underwater Chart" for nm in daily_ret_all])
    for i, (name, daily_ret) in enumerate(daily_ret_all.items(), start=1):
        cum      = (1 + daily_ret).cumprod()
        peak     = cum.cummax()
        drawdown = (cum - peak) / peak * 100

        max_dd      = drawdown.min()
        max_dd_date = drawdown.idxmin()

        fig_uw.add_trace(go.Scatter(
            x=drawdown.index, y=drawdown.round(2),
            fill="tozeroy", fillcolor="rgba(220,20,60,0.35)",
            line={"color": "darkred", "width": 0.8},
            name=name, showlegend=False,
        ), row=i, col=1)
        fig_uw.add_hline(y=0, line={"color": "black", "dash": "dash", "width": 0.8}, row=i, col=1)
        fig_uw.add_annotation(
            x=max_dd_date, y=max_dd,
            text=f"Max DD: {max_dd:.1f}%",
            showarrow=True, arrowhead=2, arrowcolor="darkred",
            font={"color": "darkred", "size": 9},
            row=i, col=1,
        )
        fig_uw.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=i, col=1)
        fig_uw.update_xaxes(title_text="Date", row=i, col=1)

    fig_uw.update_layout(height=400 * n)
    st.plotly_chart(fig_uw, width='stretch')

    # -----------------------------------------------------------------------
    # Monthly returns heatmap
    # -----------------------------------------------------------------------
    st.subheader("🗓️ Monthly Returns Heatmap")
    heatmap_items = list(daily_ret_all.items()) + [(benchmark, benchmark_returns)]
    for name, daily_ret in heatmap_items:
        draw_heatmap_plotly(name, daily_ret)

    # -----------------------------------------------------------------------
    # Consistency table
    # -----------------------------------------------------------------------
    st.subheader("📅 Consistency")
    bm_monthly_pct = ((1 + benchmark_returns).resample("ME").prod() - 1) * 100
    consistency_rows = {}
    for name, daily_ret in daily_ret_all.items():
        monthly = (1 + daily_ret).resample("ME").prod() - 1
        monthly_pct = monthly * 100
        aligned = monthly_pct.align(bm_monthly_pct, join="inner")
        port_aligned, bm_aligned = aligned
        consistency_rows[name] = {
            "Positive Months":            int((monthly_pct > 0).sum()),
            "Negative Months":            int((monthly_pct < 0).sum()),
            "Best Month (%)":             round(monthly_pct.max(), 2),
            "Worst Month (%)":            round(monthly_pct.min(), 2),
            f"Months above {benchmark}":   int((port_aligned > bm_aligned).sum()),
            f"Months below {benchmark}":   int((port_aligned < bm_aligned).sum()),
        }
    st.dataframe(pd.DataFrame(consistency_rows).T, width='stretch')

    # -----------------------------------------------------------------------
    # Top-performing stock per month
    # -----------------------------------------------------------------------
    st.subheader("🏆 Top-Performing Stock per Month")

    # All portfolio tickers (excluding benchmark)
    port_tickers = list({p["ticker"] for purchases in portfolios.values() for p in purchases})
    ticker_prices = prices[port_tickers]
    monthly_ticker = ticker_prices.resample("ME").last().pct_change(fill_method=None).dropna() * 100

    top_rows = []
    for dt, row in monthly_ticker.iterrows():
        valid = row.dropna()
        if valid.empty:
            continue
        best_ticker = valid.idxmax()
        top_rows.append({
            "Month": dt.strftime("%b %Y"),
            "Top Stock": best_ticker,
            "Return (%)": round(valid[best_ticker], 2),
            "Worst Stock": valid.idxmin(),
            "Worst Return (%)": round(valid.min(), 2),
        })

    if top_rows:
        top_df = pd.DataFrame(top_rows).set_index("Month")

        def color_return(val):
            color = "green" if val > 0 else "red"
            return f"color: {color}"

        st.dataframe(
            top_df.style
                .map(color_return, subset=["Return (%)", "Worst Return (%)"])
                .format({"Return (%)": "{:+.2f}%", "Worst Return (%)": "{:+.2f}%"}),
            width='stretch',
        )

    # -----------------------------------------------------------------------
    # Stock correlation heatmap
    # -----------------------------------------------------------------------
    st.subheader("🔗 Stock Correlation")
    for port_name, purchases in portfolios.items():
        tickers = list({p["ticker"] for p in purchases})
        if len(tickers) < 2:
            st.caption(f"{port_name}: need at least 2 tickers for correlation.")
            continue

        corr = prices[tickers].pct_change(fill_method=None).dropna().corr()
        z    = corr.values
        text = np.vectorize(lambda v: f"{v:.2f}")(z)

        fig_corr = go.Figure(go.Heatmap(
            z=z,
            x=tickers,
            y=tickers,
            zmin=-1, zmax=1, zmid=0,
            colorscale="RdYlGn",
            text=text,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorbar={"title": "Correlation"},
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
        ))
        fig_corr.update_layout(
            title={"text": f"{port_name} — Stock Correlation", "font": {"size": 14}},
            xaxis={"side": "bottom"},
            yaxis={"autorange": "reversed"},
            height=max(300, 55 * len(tickers) + 100),
            margin={"l": 60, "r": 60, "t": 60, "b": 60},
        )
        st.plotly_chart(fig_corr, width='stretch')

    # -----------------------------------------------------------------------
    # Monte Carlo
    # -----------------------------------------------------------------------
    st.subheader("🎲 Monte Carlo Simulation")
    rng = np.random.default_rng(42)
    fig_mc = make_subplots(rows=n, cols=1,
                           subplot_titles=[f"{nm} — Monte Carlo" for nm in daily_ret_all])
    for i, (name, daily_ret) in enumerate(daily_ret_all.items(), start=1):
        r       = daily_ret.dropna().values
        sampled = rng.choice(r, size=(mc_sims, mc_days), replace=True)
        paths   = np.cumprod(1 + sampled, axis=1) - 1

        days = np.arange(1, mc_days + 1)
        p5, p50, p95 = _fan_chart(fig_mc, days, paths * 100, fill_rgb="70,130,180",
                                  path_color="steelblue", median_color="navy",
                                  row=i, show_legend=(i == 1))

        # Zero reference line
        fig_mc.add_hline(y=0, line={"color": "black", "dash": "dash", "width": 0.8}, row=i, col=1)

        # Annotations for final percentile values
        for pct_val, lbl in [(p5[-1], "5th"), (p50[-1], "50th"), (p95[-1], "95th")]:
            fig_mc.add_annotation(
                x=mc_days, y=pct_val,
                text=f"{pct_val:.1f}%", showarrow=False,
                xanchor="left", font={"color": "navy", "size": 9},
                row=i, col=1,
            )

        fig_mc.update_yaxes(title_text="Cumulative Return (%)", row=i, col=1)
        fig_mc.update_xaxes(title_text="Trading Days", row=i, col=1)

    fig_mc.update_layout(height=500 * n)
    st.plotly_chart(fig_mc, width='stretch')

    # -----------------------------------------------------------------------
    # Monte Carlo — Student-t
    # -----------------------------------------------------------------------
    st.subheader("🎲 Monte Carlo Simulation (Student-t)")
    rng_t = np.random.default_rng(42)
    fig_mct = make_subplots(rows=n, cols=1,
                            subplot_titles=[f"{nm} — Monte Carlo (Student-t)" for nm in daily_ret_all])
    for i, (name, daily_ret) in enumerate(daily_ret_all.items(), start=1):
        r = daily_ret.dropna().values
        mu, sigma = r.mean(), r.std(ddof=1)
        df_t, loc_t, scale_t = scipy.stats.t.fit(r)

        sampled = scipy.stats.t.rvs(df=df_t, loc=loc_t, scale=scale_t,
                                     size=(mc_sims, mc_days), random_state=rng_t)
        paths = np.cumprod(1 + sampled, axis=1) - 1

        days = np.arange(1, mc_days + 1)
        p5, p50, p95 = _fan_chart(fig_mct, days, paths * 100, fill_rgb="255,140,0",
                                  path_color="darkorange", median_color="saddlebrown",
                                  row=i, show_legend=(i == 1))

        fig_mct.add_hline(y=0, line={"color": "black", "dash": "dash", "width": 0.8}, row=i, col=1)

        for pct_val, lbl in [(p5[-1], "5th"), (p50[-1], "50th"), (p95[-1], "95th")]:
            fig_mct.add_annotation(
                x=mc_days, y=pct_val,
                text=f"{pct_val:.1f}%", showarrow=False,
                xanchor="left", font={"color": "saddlebrown", "size": 9},
                row=i, col=1,
            )

        fig_mct.add_annotation(
            x=0.01, y=0.98, xref="paper", yref="paper",
            text=f"Fitted ν = {df_t:.1f}", showarrow=False,
            font={"size": 10, "color": "saddlebrown"},
            xanchor="left", yanchor="top",
            row=i, col=1,
        )

        fig_mct.update_yaxes(title_text="Cumulative Return (%)", row=i, col=1)
        fig_mct.update_xaxes(title_text="Trading Days", row=i, col=1)

    fig_mct.update_layout(height=500 * n)
    st.plotly_chart(fig_mct, width='stretch')

    # -----------------------------------------------------------------------
    # Monte Carlo — Cauchy
    # -----------------------------------------------------------------------
    st.subheader("🎲 Monte Carlo Simulation (Cauchy)")
    rng_c = np.random.default_rng(42)
    fig_mcc = make_subplots(rows=n, cols=1,
                            subplot_titles=[f"{nm} — Monte Carlo (Cauchy)" for nm in daily_ret_all])
    for i, (name, daily_ret) in enumerate(daily_ret_all.items(), start=1):
        r = daily_ret.dropna().values
        loc_c, scale_c = scipy.stats.cauchy.fit(r)

        sampled = scipy.stats.cauchy.rvs(loc=loc_c, scale=scale_c,
                                          size=(mc_sims, mc_days), random_state=rng_c)
        sampled = np.clip(sampled, -0.5, 0.5)
        paths = np.cumprod(1 + sampled, axis=1) - 1

        days = np.arange(1, mc_days + 1)
        p5, p50, p95 = _fan_chart(fig_mcc, days, paths * 100, fill_rgb="128,0,128",
                                  path_color="purple", median_color="indigo",
                                  row=i, show_legend=(i == 1))

        fig_mcc.add_hline(y=0, line={"color": "black", "dash": "dash", "width": 0.8}, row=i, col=1)

        for pct_val in [p5[-1], p50[-1], p95[-1]]:
            fig_mcc.add_annotation(
                x=mc_days, y=pct_val,
                text=f"{pct_val:.1f}%", showarrow=False,
                xanchor="left", font={"color": "indigo", "size": 9},
                row=i, col=1,
            )

        fig_mcc.add_annotation(
            x=0.01, y=0.98, xref="paper", yref="paper",
            text=f"Fitted loc={loc_c:.4f}, scale={scale_c:.4f}", showarrow=False,
            font={"size": 10, "color": "indigo"},
            xanchor="left", yanchor="top",
            row=i, col=1,
        )

        fig_mcc.update_yaxes(title_text="Cumulative Return (%)", row=i, col=1)
        fig_mcc.update_xaxes(title_text="Trading Days", row=i, col=1)

    fig_mcc.update_layout(height=500 * n)
    st.plotly_chart(fig_mcc, width='stretch')

    # -----------------------------------------------------------------------
    # Hill Estimator — Extreme Value Analysis
    # -----------------------------------------------------------------------
    st.subheader("⛰️ Hill Estimator — Extreme Tail Risk")
    st.caption(
        "The Hill estimator ξ measures the heaviness of the loss tail. "
        "Higher ξ → heavier tail → greater probability of extreme losses. "
        "The Hill plot shows ξ across different numbers of upper-order statistics (k); "
        "a stable plateau region indicates a reliable estimate."
    )

    k_max_hill = st.slider(
        "Max k (order statistics)", min_value=10, max_value=300, value=150, step=10,
        help="Number of largest losses used in the Hill plot.",
    )

    fig_hill = go.Figure()
    hill_summary = {}

    for name, daily_ret in daily_ret_all.items():
        df_hill = hill_estimator(daily_ret, k_max=k_max_hill)
        fig_hill.add_trace(go.Scatter(
            x=df_hill["k"],
            y=df_hill["xi"].round(4),
            mode="lines",
            name=name,
            hovertemplate="k=%{x}<br>ξ=%{y:.4f}<extra>" + name + "</extra>",
        ))

        xi_stable = stable_tail_index(daily_ret, k_max=k_max_hill)

        if xi_stable < 0.25:
            risk_label = "Thin tail — low extreme-event risk"
            risk_color = "green"
        elif xi_stable < 0.50:
            risk_label = "Moderate tail — some extreme-event risk"
            risk_color = "orange"
        else:
            risk_label = "Heavy tail — high extreme-event risk (variance may be infinite)"
            risk_color = "red"

        hill_summary[name] = {
            "Tail Index ξ (stable)": round(xi_stable, 4),
            "Tail exponent α = 1/ξ": round(1 / xi_stable, 4) if xi_stable != 0 else float("nan"),
            "Risk Assessment": risk_label,
        }

    # Reference lines
    fig_hill.add_hline(y=0.25, line={"color": "green", "dash": "dot", "width": 1},
                       annotation_text="ξ = 0.25 (thin/moderate boundary)",
                       annotation_position="bottom right")
    fig_hill.add_hline(y=0.50, line={"color": "orange", "dash": "dot", "width": 1},
                       annotation_text="ξ = 0.50 (moderate/heavy boundary)",
                       annotation_position="bottom right")

    fig_hill.update_layout(
        title="Hill Plot — Tail Index ξ vs Number of Order Statistics (k)",
        xaxis_title="k (number of largest losses)",
        yaxis_title="ξ (tail index)",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig_hill, width='stretch')

    summary_df = pd.DataFrame(hill_summary).T

    def _color_risk(val):
        if "Heavy" in str(val):
            return "color: red; font-weight: bold"
        if "Moderate" in str(val):
            return "color: darkorange; font-weight: bold"
        return "color: green; font-weight: bold"

    st.dataframe(
        summary_df.style.map(_color_risk, subset=["Risk Assessment"]),
        width='stretch',
    )

    # -----------------------------------------------------------------------
    # Per-stock tail risk
    # -----------------------------------------------------------------------
    st.subheader("⚖️ Per-Stock Tail Risk")
    st.caption(
        "Tabela ordenada por coassimetria, da pior para a melhor. O que cada coluna mede:\n\n"
        "- **n** — pregões usados no cálculo. Estatística de cauda precisa de amostra: "
        f"ações com menos de {MIN_TAIL_OBSERVATIONS} pregões vão para uma tabela separada, "
        "porque os números delas não são comparáveis aos das demais.\n"
        "- **Coskew** — coassimetria: como a ação se comporta nos dias de maior movimento "
        "do mercado. Negativa significa que os piores retornos dela caem justamente na "
        "turbulência — a assimetria que a diversificação não elimina.\n"
        "- **Coskew (jack)** — a mesma coassimetria recalculada sem o único pregão de "
        "maior influência. Se os dois valores forem muito diferentes, ou trocarem de "
        "sinal, o indicador está apoiado em um dia só e não descreve o comportamento "
        "típico da ação. Leia sempre os dois juntos.\n"
        "- **β⁻** — beta medido só nos 20% piores dias do benchmark: quanto a ação cai "
        "quando o mercado cai.\n"
        "- **β⁺** — beta nos 20% melhores dias: quanto ela sobe quando o mercado sobe.\n"
        "- **Δβ** — β⁻ menos β⁺. Positivo quer dizer que a ação cai mais do que sobe, a "
        "pior assimetria possível dentro de uma carteira.\n"
        "- **VaR 95% (%)** — perda diária superada em apenas 5% dos pregões, cerca de um "
        "dia a cada vinte.\n"
        "- **CVaR 95% (%)** — perda média nesses 5% piores dias. Sempre maior que o VaR.\n"
        "- **VaR 99% (%)** — o mesmo a 1%, dois ou três dias por ano. É aqui que a cauda "
        "de fato começa.\n"
        "- **CVaR 99% (%)** — perda média no 1% pior: o número de dia de pânico.\n"
        "- **CVaR⁻/⁺** — razão entre a perda média extrema e o ganho médio extremo. Acima "
        "de 1, as quedas extremas são maiores que as altas extremas.\n"
        "- **Skew (95% CI)** — assimetria simples com intervalo bootstrap, só como "
        "referência: ela se apoia em um punhado de dias, e \"n.s.\" marca os casos em que "
        "o intervalo contém zero, ou seja, indistinguíveis de uma distribuição simétrica.\n"
        "- **ξ** — índice de cauda de Hill. Quanto maior, mais gorda a cauda: abaixo de "
        "0,25 é leve, entre 0,25 e 0,50 moderada, e de 0,50 para cima é pesada (α = 1/ξ ≤ "
        "2, variância possivelmente infinita).\n"
        "- **Período** — primeiro e último pregão com preço disponível. Ações com janelas "
        "diferentes viveram mercados diferentes, então comparar as linhas entre si só faz "
        "sentido quando os períodos coincidem."
    )

    def _grey(_val):
        return "color: gray"

    def _tail_table(rows: dict) -> pd.DataFrame:
        # Worst coskewness first — the assets that hurt the portfolio in a crisis.
        return pd.DataFrame.from_dict(rows, orient="index").sort_values("Coskew")

    for port_name, purchases in portfolios.items():
        rows: dict[str, dict] = {}
        short_rows: dict[str, dict] = {}
        skipped: list[str] = []

        for ticker in sorted({p["ticker"] for p in purchases}):
            if ticker not in prices.columns:
                skipped.append(ticker)
                continue
            stock_ret = prices[ticker].pct_change(fill_method=None).dropna()
            if len(stock_ret) < MIN_COMPUTABLE_OBSERVATIONS:
                skipped.append(ticker)
                continue

            beta_dn, beta_up = conditional_betas(stock_ret, benchmark_returns)
            skew, skew_lo, skew_hi = skewness_ci(stock_ret)
            skew_text = f"{skew:+.2f} [{skew_lo:+.2f}, {skew_hi:+.2f}]"
            if skew_lo <= 0 <= skew_hi:
                skew_text += " n.s."

            span = prices[ticker].dropna().index
            record = {
                "n":              len(stock_ret),
                "Coskew":         round(coskewness(stock_ret, benchmark_returns), 3),
                "Coskew (jack)":  round(coskewness_jackknife(stock_ret, benchmark_returns), 3),
                "β⁻":             round(beta_dn, 3),
                "β⁺":             round(beta_up, 3),
                "Δβ":             round(beta_dn - beta_up, 3),
                "VaR 95% (%)":    round(var(stock_ret, 0.95) * 100, 2),
                "CVaR 95% (%)":   round(cvar(stock_ret, 0.95) * 100, 2),
                "VaR 99% (%)":    round(var(stock_ret, 0.99) * 100, 2),
                "CVaR 99% (%)":   round(cvar(stock_ret, 0.99) * 100, 2),
                "CVaR⁻/⁺":        round(tail_ratio(stock_ret), 3),
                "Skew (95% CI)":  skew_text,
                "ξ":              round(stable_tail_index(stock_ret), 3),
                "Período":        f"{span.min():%Y-%m} → {span.max():%Y-%m}",
            }

            target = rows if len(stock_ret) >= MIN_TAIL_OBSERVATIONS else short_rows
            target[ticker] = record

        if not rows and not short_rows:
            st.caption(f"{port_name}: sem histórico suficiente para métricas de cauda.")
            continue

        st.markdown(f"**{port_name}**")

        if rows:
            st.dataframe(_tail_table(rows), width='stretch')

        if short_rows:
            st.warning(
                f"Histórico curto (menos de {MIN_TAIL_OBSERVATIONS} pregões): "
                f"**{', '.join(sorted(short_rows))}**. Os números abaixo são "
                "instáveis e não se comparam aos da tabela acima."
            )
            st.dataframe(_tail_table(short_rows).style.map(_grey), width='stretch')

        if skipped:
            st.caption(
                f"Sem dados suficientes para calcular ({MIN_COMPUTABLE_OBSERVATIONS} "
                f"pregões no mínimo): {', '.join(sorted(skipped))}."
            )
