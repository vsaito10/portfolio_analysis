import io
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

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
    compute_allocation_strategies,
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
# Dark-theme palette constants (matches .streamlit/config.toml dark base)
# ---------------------------------------------------------------------------
_CLR_POS = "#4ade80"
_CLR_NEG = "#f87171"
_CLR_WARN = "#fbbf24"
_CLR_MUTED = "#94a3b8"
_CLR_REF = "rgba(250,250,250,0.40)"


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
# Cached data & simulation helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_close_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    px = get_close_prices(list(tickers), start, end)
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    return px


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_forward_sim(prices, shares, n_sims, n_days, method, block_size,
                        mu_override, vol_mult, contribution, rebalance):
    return simulate_forward_prices(
        prices, shares, n_sims, n_days, method=method, block_size=block_size,
        mu_override=mu_override, vol_mult=vol_mult,
        monthly_contribution=contribution, rebalance=rebalance,
    )


def _detect_currency(tickers) -> str:
    """Return 'R$' when all non-empty tickers are B3 (.SA), otherwise '$'."""
    t_list = [t for t in tickers if t]
    return "R$" if t_list and all(t.upper().endswith(".SA") for t in t_list) else "$"


def _txn_sort_key(p: dict) -> tuple[str, int]:
    """Chronological sort key; buys precede sells on the same date."""
    return (p["date"], 0 if p.get("type", "buy") == "buy" else 1)


_BACKUP_COLUMNS = ["portfolio", "date", "type", "ticker", "shares", "price", "total"]

_COL_ALIASES: dict[str, set[str]] = {
    "portfolio": {"portfolio", "carteira", "nome_carteira", "nome da carteira"},
    "date":      {"date", "data", "dt", "data_operacao", "data operacao"},
    "type":      {"type", "tipo", "operacao", "lado", "side"},
    "ticker":    {"ticker", "ativo", "codigo", "papel", "symbol", "acao"},
    "shares":    {"shares", "quantidade", "qtd", "qtde", "acoes", "qty", "cotas"},
    "price":     {"price", "preco", "valor_unitario", "preco_unitario", "valor unitario", "preco unitario"},
    "total":     {"total", "valor_total", "valor total", "valor"},
}

_GENERIC_SHEET_NAMES = {"sheet", "sheet1", "planilha", "planilha1", "plan1", "carteira", "carteiras", "portfolios"}


def _norm_col(name: object) -> str:
    """Lowercase, strip accents and punctuation/currency tags from a column header."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\([^)]*\)", "", text).strip().lower()
    return re.sub(r"\s+", " ", text)


def _parse_number(val: object) -> float:
    """Parse int/float or US/BR formatted numeric string (e.g. '1.234,56' or 'R$ 35,50')."""
    if isinstance(val, (int, float, np.number)):
        if pd.isna(val):
            raise ValueError("valor numérico ausente")
        return float(val)
    s = str(val).strip()
    s = re.sub(r"[R$\s]", "", s)
    if not s:
        raise ValueError("valor numérico ausente")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def _parse_date_str(val: object) -> str:
    """Parse Excel dates, ISO dates (YYYY-MM-DD) or BR dates (DD/MM/YYYY) into YYYY-MM-DD."""
    if isinstance(val, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(val).strftime("%Y-%m-%d")
    s = str(val).strip()
    if not s or s.lower() == "nan":
        raise ValueError("data ausente")
    dayfirst = bool(re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}$", s))
    ts = pd.to_datetime(s, dayfirst=dayfirst)
    if pd.isna(ts):
        raise ValueError(f"data inválida: '{s}'")
    return ts.strftime("%Y-%m-%d")


def _portfolios_to_dataframe(portfolios: dict[str, list[dict]]) -> pd.DataFrame:
    """Flatten portfolios dict into a clean tabular DataFrame for Excel/CSV export."""
    rows: list[dict] = []
    for port_name, txns in portfolios.items():
        for p in sorted(txns, key=_txn_sort_key):
            rows.append({
                "portfolio": port_name,
                "date":      p["date"],
                "type":      p.get("type", "buy"),
                "ticker":    p["ticker"],
                "shares":    p["shares"],
                "price":     p["price"],
                "total":     p["total"],
            })
    return pd.DataFrame(rows, columns=_BACKUP_COLUMNS)


def _portfolios_to_excel_bytes(portfolios: dict[str, list[dict]]) -> bytes:
    """Serialise portfolios to an .xlsx workbook in memory."""
    df = _portfolios_to_dataframe(portfolios)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Carteiras")
        ws = writer.sheets["Carteiras"]
        for col_idx, col_name in enumerate(_BACKUP_COLUMNS, start=1):
            max_len = max([len(col_name), *(len(str(v)) for v in df[col_name])], default=len(col_name))
            ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = min(max_len + 4, 28)
    return buf.getvalue()


def _portfolios_to_csv_bytes(portfolios: dict[str, list[dict]]) -> bytes:
    """Serialise portfolios to UTF-8 BOM CSV bytes (opens cleanly in Excel)."""
    df = _portfolios_to_dataframe(portfolios)
    return df.to_csv(index=False).encode("utf-8-sig")


def _parse_portfolio_dataframe(df: pd.DataFrame, default_portfolio: str) -> dict[str, list[dict]]:
    """Validate and normalise a DataFrame of transactions into {portfolio: [txns]}."""
    if df.empty:
        return {}

    col_map: dict[str, str] = {}
    for orig_col in df.columns:
        norm = _norm_col(orig_col)
        for canonical, aliases in _COL_ALIASES.items():
            if norm in aliases and canonical not in col_map:
                col_map[canonical] = orig_col
                break

    required = ("ticker", "date", "shares", "price")
    missing_req = [c for c in required if c not in col_map]
    if missing_req:
        raise ValueError(
            f"Colunas obrigatórias ausentes: {', '.join(missing_req)}. "
            "Esperado: ticker (ativo), date (data), shares (quantidade) e price (preço)."
        )

    cleaned: dict[str, list[dict]] = {}
    for row_num, (_, row) in enumerate(df.iterrows(), start=2):
        # Skip completely blank rows common at the bottom of Excel sheets
        if all(pd.isna(row[col_map[c]]) or str(row[col_map[c]]).strip() == "" for c in required):
            continue

        port_name = default_portfolio
        if "portfolio" in col_map and not pd.isna(row[col_map["portfolio"]]):
            raw_port = str(row[col_map["portfolio"]]).strip()
            if raw_port:
                port_name = raw_port

        ticker = str(row[col_map["ticker"]]).strip().upper()
        if not ticker or ticker == "NAN":
            raise ValueError(f"Linha {row_num}: ticker ausente.")

        raw_type = "buy"
        if "type" in col_map and not pd.isna(row[col_map["type"]]):
            raw_type = _norm_col(row[col_map["type"]])
        if raw_type in ("", "buy", "compra", "c", "b"):
            tx_type = "buy"
        elif raw_type in ("sell", "venda", "v", "s"):
            tx_type = "sell"
        else:
            raise ValueError(f"Linha {row_num}: tipo inválido '{row[col_map['type']]}' (use buy/compra ou sell/venda).")

        try:
            tx_date = _parse_date_str(row[col_map["date"]])
            shares = _parse_number(row[col_map["shares"]])
            price = _parse_number(row[col_map["price"]])
        except ValueError as exc:
            raise ValueError(f"Linha {row_num} ({ticker}): {exc}.") from exc

        if shares <= 0 or price <= 0:
            raise ValueError(f"Linha {row_num} ({ticker}): quantidade e preço devem ser positivos.")

        if "total" in col_map and not pd.isna(row[col_map["total"]]) and str(row[col_map["total"]]).strip() != "":
            try:
                total = _parse_number(row[col_map["total"]])
            except ValueError:
                total = shares * price
        else:
            total = shares * price

        cleaned.setdefault(port_name, []).append({
            "type":   tx_type,
            "ticker": ticker,
            "date":   tx_date,
            "shares": shares,
            "price":  price,
            "total":  round(total, 2),
        })

    return cleaned


def _parse_uploaded_portfolios(file_bytes: bytes, filename: str) -> dict[str, list[dict]]:
    """Read an uploaded .xlsx, .xls or .csv file into {portfolio_name: [transactions]}."""
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem.strip() or "Carteira Importada"

    if ext in (".xlsx", ".xls"):
        try:
            sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
        except Exception as exc:
            raise ValueError(f"Não foi possível ler a planilha Excel: {exc}") from exc
        if not sheets:
            raise ValueError("A planilha Excel está vazia.")
        combined: dict[str, list[dict]] = {}
        for sheet_name, df_sheet in sheets.items():
            if df_sheet.dropna(how="all").empty:
                continue
            default_name = (
                stem
                if len(sheets) == 1 and _norm_col(sheet_name) in _GENERIC_SHEET_NAMES
                else str(sheet_name).strip() or stem
            )
            parsed = _parse_portfolio_dataframe(df_sheet, default_portfolio=default_name)
            for pname, txns in parsed.items():
                combined.setdefault(pname, []).extend(txns)
        if not combined:
            raise ValueError("Nenhuma transação encontrada na planilha.")
        return combined

    if ext == ".csv":
        text = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = file_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("Não foi possível decodificar o arquivo CSV.")
        try:
            df_csv = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as exc:
            raise ValueError(f"Não foi possível ler o arquivo CSV: {exc}") from exc
        parsed = _parse_portfolio_dataframe(df_csv, default_portfolio=stem)
        if not parsed:
            raise ValueError("Nenhuma transação encontrada no arquivo CSV.")
        return parsed

    raise ValueError("Formato não suportado. Envie um arquivo .xlsx, .xls ou .csv.")


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Portfolio Analyser", page_icon="📈", layout="wide")
st.title("📈 Portfolio Analyser")

# ---------------------------------------------------------------------------
# Session state defaults & deferred toast notifications
# ---------------------------------------------------------------------------
if "portfolios" not in st.session_state:
    st.session_state.portfolios = {"Minha Carteira": []}

if _toast_msg := st.session_state.pop("_pending_toast", None):
    st.toast(_toast_msg)

# ---------------------------------------------------------------------------
# Sidebar — global settings & portfolio backup
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configurações")

    _today = today()
    period_preset = st.segmented_control(
        "Período de análise",
        ["YTD", "1A", "3A", "5A", "Custom"],
        default="3A",
        key="period_preset",
    ) or "3A"

    if period_preset == "YTD":
        start_date = date(_today.year, 1, 1)
        end_date = _today
        st.caption(f"Janela: {start_date:%d/%m/%Y} → {end_date:%d/%m/%Y}")
    elif period_preset == "1A":
        start_date = _today - timedelta(days=365)
        end_date = _today
        st.caption(f"Janela: {start_date:%d/%m/%Y} → {end_date:%d/%m/%Y}")
    elif period_preset == "3A":
        start_date = _today - timedelta(days=3 * 365)
        end_date = _today
        st.caption(f"Janela: {start_date:%d/%m/%Y} → {end_date:%d/%m/%Y}")
    elif period_preset == "5A":
        start_date = _today - timedelta(days=5 * 365)
        end_date = _today
        st.caption(f"Janela: {start_date:%d/%m/%Y} → {end_date:%d/%m/%Y}")
    else:
        start_date = st.date_input("Data inicial", value=date(2023, 1, 1), key="sb_start_date")
        end_date = st.date_input("Data final", value=_today, key="sb_end_date")

    benchmark = st.text_input(
        "Ticker do Benchmark", value="SPY", key="sb_benchmark",
        help="Ex.: SPY, QQQ, ^BVSP, BOVA11.SA",
    ).strip().upper()
    rfr = st.number_input(
        "Taxa livre de risco (% a.a.)", value=4.0, step=0.25, key="sb_rfr",
    ) / 100

    with st.expander("Parâmetros avançados", expanded=False):
        roll_window = st.number_input(
            "Janela de vol. móvel (pregões)", min_value=5, max_value=252,
            value=21, step=1, key="sb_roll_window",
        )
        if st.button("🔄 Limpar cache de cotações", width="stretch"):
            _cached_close_prices.clear()
            _cached_forward_sim.clear()
            st.session_state["_pending_toast"] = "Cache de cotações limpo."
            st.rerun()

    st.divider()
    st.subheader("💾 Backup de Carteiras")
    exp_c1, exp_c2 = st.columns(2)
    exp_c1.download_button(
        "⬇️ Excel",
        data=_portfolios_to_excel_bytes(st.session_state.portfolios),
        file_name=f"carteiras_{_today:%Y%m%d}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    exp_c2.download_button(
        "⬇️ CSV",
        data=_portfolios_to_csv_bytes(st.session_state.portfolios),
        file_name=f"carteiras_{_today:%Y%m%d}.csv",
        mime="text/csv",
        width="stretch",
    )
    with st.popover("⬆️ Importar Excel / CSV", width="stretch"):
        st.caption(
            "Colunas aceitas: **portfolio** (ou *carteira*, opcional), **date** (*data*), "
            "**type** (*compra/venda*, opcional), **ticker** (*ativo*), **shares** (*quantidade*), "
            "**price** (*preço*) e **total** (opcional)."
        )
        uploaded = st.file_uploader(
            "Selecione um arquivo .xlsx ou .csv",
            type=["xlsx", "xls", "csv"],
            key="import_table_file",
        )
        import_mode = st.radio(
            "Modo de importação",
            ["Mesclar com existentes", "Substituir todas"],
            key="import_table_mode",
        )
        if uploaded is not None and st.button("Importar carteiras", type="primary", width="stretch"):
            try:
                loaded = _parse_uploaded_portfolios(uploaded.getvalue(), uploaded.name)
            except ValueError as exc:
                st.error(f"Arquivo inválido: {exc}")
            else:
                if import_mode == "Substituir todas":
                    st.session_state.portfolios = loaded
                else:
                    st.session_state.portfolios.update(loaded)
                n_tx = sum(len(v) for v in loaded.values())
                st.session_state["_pending_toast"] = (
                    f"{len(loaded)} carteira(s) importada(s) ({n_tx} transação(ões))."
                )
                st.rerun()

# ---------------------------------------------------------------------------
# Heatmap helpers
# ---------------------------------------------------------------------------
_month_labels = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                 "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
_col_labels = _month_labels + ["Ano", "Acum."]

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
    pivot["Ano"] = annual
    monthly_sorted = monthly_pct.sort_index()
    cum_factors = (1 + monthly_sorted / 100).cumprod()
    cum_by_year = cum_factors.groupby(cum_factors.index.year).last()
    pivot["Acum."] = (cum_by_year - 1) * 100
    return pivot

def draw_heatmap_plotly(name, daily_ret):
    pivot = build_heatmap_pivot(daily_ret)
    if pivot.empty:
        st.caption(f"{name}: sem dados mensais disponíveis.")
        return
    z     = pivot.values
    text  = [["" if np.isnan(v) else f"{v:.1f}%" for v in row] for row in z]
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
        colorbar={"title": "Retorno (%)"},
        hovertemplate="Ano: %{y}<br>Período: %{x}<br>Retorno: %{z:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title={"text": f"{name} — Retornos Mensais (%)", "font": {"size": 14}},
        xaxis={"side": "bottom"},
        yaxis={"autorange": "reversed"},
        height=max(250, 60 * len(pivot.index) + 100),
        margin={"l": 60, "r": 60, "t": 60, "b": 40},
    )
    st.plotly_chart(fig, width="stretch")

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
        opacity=0.08, name="Simulações", showlegend=show_legend,
    ), **pos)

    for hi, lo, alpha, label in [(p95, p5, 0.15, "Percentil 5–95"), (p75, p25, 0.30, "Percentil 25–75")]:
        fig.add_trace(go.Scatter(x=x_list, y=hi, mode="lines", line={"width": 0},
                                 showlegend=False), **pos)
        fig.add_trace(go.Scatter(x=x_list, y=lo, fill="tonexty",
                                 fillcolor=f"rgba({fill_rgb},{alpha})", line={"width": 0},
                                 name=label, showlegend=show_legend), **pos)

    fig.add_trace(go.Scatter(x=x_list, y=p50, mode="lines",
                             line={"color": median_color, "width": 2},
                             name="Mediana", showlegend=show_legend), **pos)
    return p5, p50, p95


# ---------------------------------------------------------------------------
# Portfolio helpers
# ---------------------------------------------------------------------------
def _summarize_positions(purchases: list[dict]) -> dict:
    """Chronological average-cost position summary (open holdings + realized P&L)."""
    pos_shares: dict[str, float] = {}
    avg_cost:   dict[str, float] = {}
    realized_pnl    = 0.0
    cost_basis_sold = 0.0
    total_bought    = 0.0
    total_sold      = 0.0

    for p in sorted(purchases, key=_txn_sort_key):
        t = p["ticker"]
        if p.get("type", "buy") == "buy":
            total_bought += p["total"]
            prev_s = pos_shares.get(t, 0.0)
            prev_c = avg_cost.get(t, 0.0) if prev_s > 1e-9 else 0.0
            new_s  = prev_s + p["shares"]
            avg_cost[t]   = (prev_s * prev_c + p["total"]) / new_s if new_s > 0 else 0.0
            pos_shares[t] = new_s
        else:
            total_sold += p["total"]
            avg = avg_cost.get(t, 0.0)
            realized_pnl    += (p["price"] - avg) * p["shares"]
            cost_basis_sold += avg * p["shares"]
            rem = pos_shares.get(t, 0.0) - p["shares"]
            pos_shares[t] = rem if rem > 1e-9 else 0.0
            if pos_shares[t] == 0.0:
                avg_cost[t] = 0.0

    net_shares = {t: s for t, s in pos_shares.items() if s > 1e-9}
    open_avg   = {t: avg_cost[t] for t in net_shares}
    cost_basis = {t: net_shares[t] * open_avg[t] for t in net_shares}
    return {
        "net_shares":      net_shares,
        "avg_cost":        open_avg,
        "cost_basis":      cost_basis,
        "realized_pnl":    realized_pnl,
        "cost_basis_sold": cost_basis_sold,
        "total_bought":    total_bought,
        "total_sold":      total_sold,
    }


def _portfolio_weights(purchases: list[dict]) -> dict[str, float]:
    """Derive normalised weights using remaining cost basis (net shares × avg buy price)."""
    net = _summarize_positions(purchases)["cost_basis"]
    s = sum(net.values())
    return {t: v / s for t, v in net.items()} if s > 0 else {}


def _net_shares(purchases: list[dict]) -> dict[str, float]:
    """Net open shares per ticker (buys − sells)."""
    return _summarize_positions(purchases)["net_shares"]


def _close_price_on(ticker: str, date_str: str) -> float | None:
    """Close price of `ticker` on the first trading day on/after `date_str`."""
    end = (pd.Timestamp(date_str) + timedelta(days=10)).strftime("%Y-%m-%d")
    try:
        px = _cached_close_prices((ticker,), date_str, end)
    except PRICE_FETCH_ERRORS:
        return None
    if ticker in px.columns:
        s = px[ticker].dropna()
        if not s.empty:
            return float(s.iloc[0])
    return None

@st.cache_data(show_spinner=False, max_entries=16)
def _cached_allocations(
    returns: pd.DataFrame,
    risk_free_rate: float,
    hrp_linkage: str,
    prior_weights: tuple[tuple[str, float], ...] | None = None,
) -> dict:
    return compute_allocation_strategies(
        returns,
        risk_free_rate=risk_free_rate,
        hrp_linkage=hrp_linkage,
        prior_weights=dict(prior_weights) if prior_weights else None,
    )


_ALLOC_FAMILIES: dict[str, list[str]] = {
    "Clássicos (Baseados em Retorno e Risco)": [
        "Markowitz (Máximo Sharpe)",
        "Black-Litterman",
        "Kelly Criterion",
    ],
    "Baseados em Risco (Ignoram Retornos Esperados)": [
        "Equal Weight (1/N)",
        "Global Minimum Variance (GMVP)",
        "Inverse Volatility / Inverse Variance (IVP)",
        "Risk Parity / ERC",
    ],
    "Família Hierárquica e Machine Learning": [
        "HRP (Hierarchical Risk Parity)",
        "HERC (Hierarchical Equal Risk Contribution)",
        "NCO (Nested Clustered Optimization)",
    ],
    "Foco em Risco de Cauda e Robustez": [
        "Mean-CVaR (Conditional Value at Risk)",
        "Otimização Robusta (Robust Optimization)",
        "Resampled Efficiency (Michaud)",
    ],
}

_ALGO_TO_FAMILY: dict[str, str] = {
    algo: fam for fam, algos in _ALLOC_FAMILIES.items() for algo in algos
}

_ALGO_SHORT_NAMES: dict[str, str] = {
    "Markowitz (Máximo Sharpe)":                  "Markowitz",
    "Black-Litterman":                            "Black-Litterman",
    "Kelly Criterion":                            "Kelly",
    "Equal Weight (1/N)":                         "1/N",
    "Global Minimum Variance (GMVP)":             "GMVP",
    "Inverse Volatility / Inverse Variance (IVP)": "IVP",
    "Risk Parity / ERC":                          "ERC",
    "HRP (Hierarchical Risk Parity)":             "HRP",
    "HERC (Hierarchical Equal Risk Contribution)": "HERC",
    "NCO (Nested Clustered Optimization)":        "NCO",
    "Mean-CVaR (Conditional Value at Risk)":      "Mean-CVaR",
    "Otimização Robusta (Robust Optimization)":   "Robusta",
    "Resampled Efficiency (Michaud)":             "Michaud",
}

_ALLOC_DESCRIPTIONS: dict[str, str] = {
    "Markowitz (Máximo Sharpe)": (
        "**Markowitz (Máximo Sharpe / Tangência):** maximiza o retorno excedente histórico por "
        "unidade de risco usando a taxa livre de risco da barra lateral (sensível a estimativas de retorno)."
    ),
    "Black-Litterman": (
        "**Black-Litterman:** combina os retornos implícitos de equilíbrio da sua carteira atual "
        "(prior) com os retornos históricos observados (visões) ponderados pela incerteza, gerando "
        "pesos mais estáveis e menos extremos que Markowitz puro."
    ),
    "Kelly Criterion": (
        "**Kelly Criterion (multivariado, long-only):** maximiza a taxa de crescimento geométrico "
        "esperada (log-retorno médio) da carteira sem alavancagem."
    ),
    "Equal Weight (1/N)": (
        "**Equal Weight (1/N):** distribui exatamente a mesma fração de capital em cada ativo."
    ),
    "Global Minimum Variance (GMVP)": (
        "**Global Minimum Variance (GMVP):** encontra a combinação long-only de menor volatilidade "
        "histórica total na fronteira eficiente, ignorando retornos esperados."
    ),
    "Inverse Volatility / Inverse Variance (IVP)": (
        "**Inverse Variance Portfolio (IVP):** pondera cada ativo inversamente à sua variância "
        "histórica ($1/\\sigma_i^2$), dando mais peso a ativos menos voláteis sem usar correlações."
    ),
    "Risk Parity / ERC": (
        "**Risk Parity / Equal Risk Contribution (ERC):** calibra os pesos para que cada ativo "
        "contribua com exatamente a mesma parcela da volatilidade total da carteira."
    ),
    "HRP (Hierarchical Risk Parity)": (
        "**Hierarchical Risk Parity (López de Prado, 2016):** agrupa ativos correlacionados em "
        "uma árvore hierárquica e distribui o capital por bisseção recursiva inversa à variância "
        "de cada cluster — evita a instabilidade da inversão da matriz de covariância."
    ),
    "HERC (Hierarchical Equal Risk Contribution)": (
        "**Hierarchical Equal Risk Contribution (Raffinot, 2018):** percorre os ramos reais do "
        "dendrograma até o número ótimo de clusters (via silhouette), aloca risco entre ramos e "
        "aplica paridade de risco ingênua (IVP) dentro de cada cluster."
    ),
    "NCO (Nested Clustered Optimization)": (
        "**Nested Clustered Optimization (López de Prado, 2019):** otimiza a variância mínima "
        "primeiro dentro de cada cluster de ativos correlacionados e depois entre os clusters "
        "reduzidos, eliminando a instabilidade numérica de Markowitz."
    ),
    "Mean-CVaR (Conditional Value at Risk)": (
        "**Mean-CVaR (Rockafellar & Uryasev, 2000):** minimiza diretamente a perda média nos 5% "
        "piores pregões (CVaR 95%) via programação linear exata, preservando retorno esperado "
        "pelo menos igual ao de pesos iguais (1/N)."
    ),
    "Otimização Robusta (Robust Optimization)": (
        "**Otimização Robusta (pior caso elipsoidal):** penaliza explicitamente o erro de estimação "
        "dos retornos esperados (elipsoide de confiança 90%) e aplica *shrinkage* na matriz de "
        "covariância, evitando apostas concentradas em estimativas ruidosas."
    ),
    "Resampled Efficiency (Michaud)": (
        "**Resampled Efficiency (Richard Michaud, 1998):** gera 100 reamostragens Monte Carlo "
        "dos retornos históricos, resolve a carteira tangente de Markowitz em cada cenário e "
        "calcula a média dos pesos ótimos — suavizando soluções extremas."
    ),
}


@st.fragment
def _allocation_optimizer_section(
    port_name: str,
    net_shares: dict[str, float],
    cost_basis: dict[str, float],
    latest_prices: dict[str, float],
    cur_sym: str,
    rfr_rate: float,
):
    """Compare current portfolio weights against Classic, Risk-Based and Hierarchical/ML algorithms."""
    st.markdown("#### 🧠 Alocação Sugerida — Algoritmos de Otimização")
    open_tickers = tuple(sorted(net_shares.keys()))
    if len(open_tickers) < 2:
        st.caption("Adicione pelo menos **2 ativos em aberto** para calcular os algoritmos de alocação.")
        return

    family_names = list(_ALLOC_FAMILIES.keys())
    r1_fam, r1_algo = st.columns([1.6, 1.6], vertical_alignment="bottom")
    sel_family = r1_fam.selectbox(
        "Família de algoritmos",
        family_names,
        index=2,  # Família Hierárquica e Machine Learning (HRP) por padrão
        key=f"alloc_fam_{port_name}",
    )
    family_algos = _ALLOC_FAMILIES[sel_family]
    sel_algo = r1_algo.selectbox(
        "Algoritmo em destaque",
        family_algos,
        index=0,
        key=f"alloc_algo_{port_name}_{sel_family}",
    )

    r2_win, r2_link = st.columns([1.8, 1.4], vertical_alignment="bottom")
    win_label = r2_win.segmented_control(
        "Janela de calibração",
        ["1A", "2A", "3A", "5A"],
        default="2A",
        key=f"alloc_win_{port_name}",
    ) or "2A"
    years = int(win_label[0])
    is_hier = sel_family == "Família Hierárquica e Machine Learning"
    hrp_linkage = r2_link.selectbox(
        "Linkage (HRP / HERC / NCO)",
        ["single", "ward", "average", "complete"],
        index=0,
        disabled=not is_hier,
        key=f"alloc_link_{port_name}",
        help="Critério de agrupamento hierárquico ('single' é o padrão do HRP; 'ward' costuma produzir clusters equilibrados).",
    )

    calib_start = (today() - timedelta(days=years * 365)).strftime("%Y-%m-%d")
    calib_end = (today() + timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        with st.spinner("Calculando alocações…"):
            px = _cached_close_prices(open_tickers, calib_start, calib_end)
    except PRICE_FETCH_ERRORS as e:
        st.warning(f"Não foi possível baixar histórico para otimização: {e}")
        return

    avail = [t for t in open_tickers if t in px.columns and not px[t].dropna().empty]
    missing = [t for t in open_tickers if t not in avail]
    if missing:
        st.warning(f"Sem histórico para otimização, ignorados: {', '.join(missing)}")
    if len(avail) < 2:
        st.info("São necessários pelo menos 2 ativos com histórico válido para calcular alocações.")
        return

    rets = px[avail].pct_change(fill_method=None).dropna()
    if len(rets) < 20:
        st.warning(f"Histórico em comum insuficiente ({len(rets)} pregões; mínimo de 20).")
        return

    # Current weights based on latest market value (fallback to cost basis)
    cur_values = {
        t: (net_shares[t] * latest_prices[t] if t in latest_prices else cost_basis[t])
        for t in avail
    }
    total_val = sum(cur_values.values())
    cur_weights = pd.Series(
        {t: (cur_values[t] / total_val if total_val > 0 else 1.0 / len(avail)) for t in avail},
        name="Carteira Atual",
    )
    prior_tuple = tuple(sorted((t, round(float(cur_weights[t]), 6)) for t in avail))

    alloc_res = _cached_allocations(rets, float(rfr_rate), hrp_linkage, prior_tuple)
    weights_df: pd.DataFrame = alloc_res["weights"]
    hrp_order: list[str] = alloc_res["hrp_order"]

    all_weights = pd.concat([cur_weights, weights_df], axis=1)
    st.caption(
        f"{_ALLOC_DESCRIPTIONS[sel_algo]}  \n"
        f"*Calibração: {rets.index[0]:%d/%m/%Y} → {rets.index[-1]:%d/%m/%Y} ({len(rets)} pregões em comum).*"
    )

    # ── 1. Grouped bar chart: Current vs. Selected Algorithm ────────────────
    sorted_t = weights_df[sel_algo].sort_values(ascending=False).index.tolist()
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Bar(
        x=sorted_t,
        y=(cur_weights[sorted_t] * 100).round(2),
        name="Carteira Atual",
        marker_color=_CLR_MUTED,
        text=[f"{v:.1f}%" for v in cur_weights[sorted_t] * 100],
        textposition="outside",
    ))
    fig_cmp.add_trace(go.Bar(
        x=sorted_t,
        y=(weights_df.loc[sorted_t, sel_algo] * 100).round(2),
        name=sel_algo,
        marker_color="#60a5fa",
        text=[f"{v:.1f}%" for v in weights_df.loc[sorted_t, sel_algo] * 100],
        textposition="outside",
    ))
    fig_cmp.update_layout(
        title=f"Pesos: Carteira Atual vs. {sel_algo}",
        barmode="group",
        yaxis_title="Peso (%)",
        yaxis_ticksuffix="%",
        height=360,
        margin={"t": 50, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    st.plotly_chart(fig_cmp, width="stretch", key=f"alloc_cmp_chart_{port_name}")

    # ── 2. Rebalancing table for the selected algorithm ─────────────────────
    rebal_rows = []
    for t in sorted_t:
        w_cur = float(cur_weights[t]) * 100
        w_tgt = float(weights_df.loc[t, sel_algo]) * 100
        v_cur = cur_values[t]
        v_tgt = total_val * float(weights_df.loc[t, sel_algo])
        diff_v = v_tgt - v_cur
        last_p = latest_prices.get(t) or float(px[t].dropna().iloc[-1])
        rebal_rows.append({
            "Ticker":                   t,
            "Peso Atual (%)":           w_cur,
            f"Peso {sel_algo} (%)":     w_tgt,
            "Diferença (pp)":           w_tgt - w_cur,
            f"Valor Atual ({cur_sym})": v_cur,
            f"Valor Alvo ({cur_sym})":  v_tgt,
            f"Ajuste ({cur_sym})":      diff_v,
            "Qtd. Alvo":                v_tgt / last_p if last_p > 0 else np.nan,
        })

    def _color_delta(val):
        if isinstance(val, (int, float)) and not np.isnan(val):
            if abs(val) < 0.05:
                return f"color: {_CLR_MUTED}"
            color = _CLR_POS if val > 0 else _CLR_NEG
            return f"color: {color}; font-weight: bold"
        return ""

    rebal_df = pd.DataFrame(rebal_rows)
    st.dataframe(
        rebal_df.style
            .map(_color_delta, subset=["Diferença (pp)", f"Ajuste ({cur_sym})"])
            .format({
                "Peso Atual (%)":           "{:.1f}%",
                "Diferença (pp)":           "{:+.1f}",
                f"Valor Atual ({cur_sym})": "{:,.2f}",
                f"Valor Alvo ({cur_sym})":  "{:,.2f}",
                f"Ajuste ({cur_sym})":      "{:+,.2f}",
                "Qtd. Alvo":                "{:,.4g}",
            }, na_rep="N/A"),
        column_config={
            f"Peso {sel_algo} (%)": st.column_config.ProgressColumn(
                f"Peso {sel_algo} (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
        },
        width="stretch",
        hide_index=True,
    )

    # One-click button to clone this portfolio with the suggested weights
    short_algo = _ALGO_SHORT_NAMES.get(sel_algo, sel_algo)
    btn_l, btn_r = st.columns([2.5, 1.5], vertical_alignment="center")
    suggested_name = f"{port_name} ({short_algo})"
    btn_l.caption(
        f"Capital de referência: **{cur_sym}{total_val:,.2f}** (a preços de fechamento). "
        "Crie uma carteira paralela com esses pesos para comparar na aba **📊 Análise** e no **🔮 Simulador Futuro**."
    )
    if btn_r.button(
        f"📋 Criar carteira '{suggested_name}'",
        key=f"clone_alloc_{port_name}_{short_algo}",
        width="stretch",
    ):
        target_name = suggested_name
        suffix = 2
        while target_name in st.session_state.portfolios:
            target_name = f"{suggested_name} #{suffix}"
            suffix += 1
        today_str = today().strftime("%Y-%m-%d")
        new_txns = []
        for t in sorted_t:
            w_t = float(weights_df.loc[t, sel_algo])
            if w_t <= 1e-6:
                continue
            alloc_val = total_val * w_t
            last_p = latest_prices.get(t) or float(px[t].dropna().iloc[-1])
            if last_p <= 0:
                continue
            new_txns.append({
                "type":   "buy",
                "ticker": t,
                "date":   today_str,
                "shares": alloc_val / last_p,
                "price":  round(last_p, 4),
                "total":  round(alloc_val, 2),
            })
        st.session_state.portfolios[target_name] = new_txns
        st.session_state["_pending_toast"] = f"Carteira '{target_name}' criada com pesos de {sel_algo}."
        st.rerun(scope="app")

    # ── 3. Full comparison across all allocation algorithms ─────────────────
    with st.expander("📊 Comparar todos os algoritmos (pesos e backtest na janela)", expanded=False):
        st.markdown("**Pesos por algoritmo (%)**")
        st.dataframe(
            (all_weights * 100).round(2).style.format("{:.2f}%"),
            width="stretch",
        )

        # Backtest metrics & cumulative return across strategies
        strat_metrics = {}
        fig_bt = go.Figure()
        for col_name in all_weights.columns:
            w_vec = all_weights[col_name]
            strat_ret = (rets * w_vec).sum(axis=1)
            strat_cum = cumulative_returns(strat_ret) * 100
            n_eff = float(1.0 / np.sum(np.square(w_vec.values)))
            strat_metrics[col_name] = {
                "Família":             _ALGO_TO_FAMILY.get(col_name, "Referência"),
                "CAGR (%)":            round(annualised_return(strat_ret) * 100, 2),
                "Volatilidade (%)":    round(annualised_volatility(strat_ret) * 100, 2),
                "Sharpe":              round(sharpe_ratio(strat_ret, rfr_rate), 3),
                "Max Drawdown (%)":    round(max_drawdown(strat_ret) * 100, 2),
                "CVaR 95% (%)":        round(cvar(strat_ret, 0.95) * 100, 2),
                "N Efetivo (1/Σw²)":   round(n_eff, 2),
            }
            line_style = (
                {"width": 2.4, "dash": "dash", "color": "#fafafa"}
                if col_name == "Carteira Atual"
                else ({"width": 2.6, "color": "#60a5fa"} if col_name == sel_algo else {"width": 1.3})
            )
            fig_bt.add_trace(go.Scatter(
                x=strat_cum.index,
                y=strat_cum.round(2),
                mode="lines",
                name=col_name,
                line=line_style,
            ))

        st.markdown("**Métricas na janela de calibração (pesos estáticos)**")
        st.dataframe(pd.DataFrame(strat_metrics).T, width="stretch")

        fig_bt.add_hline(y=0, line={"color": _CLR_REF, "dash": "dash", "width": 0.8})
        fig_bt.update_layout(
            title=f"Retorno Acumulado Comparado ({rets.index[0]:%d/%m/%Y} → {rets.index[-1]:%d/%m/%Y})",
            xaxis_title="Data",
            yaxis_title="Retorno Acumulado (%)",
            yaxis_ticksuffix="%",
            hovermode="x unified",
            height=380,
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_bt, width="stretch", key=f"alloc_bt_chart_{port_name}")

    # ── 4. HRP Quasi-diagonalised correlation matrix ────────────────────────
    with st.expander("🌲 Estrutura de Clusters do HRP (Correlação Quasi-diagonalizada)", expanded=False):
        st.caption(
            "O HRP reordena os ativos colocando os mais correlacionados lado a lado "
            "(blocos ao longo da diagonal) antes de dividir o risco recursivamente."
        )
        corr_hrp = rets[hrp_order].corr().fillna(0.0)
        z_hrp = corr_hrp.values
        txt_hrp = [[f"{v:.2f}" for v in row] for row in z_hrp]
        fig_hrp = go.Figure(go.Heatmap(
            z=z_hrp,
            x=hrp_order,
            y=hrp_order,
            zmin=-1, zmax=1, zmid=0,
            colorscale="RdYlGn",
            text=txt_hrp,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorbar={"title": "Correlação"},
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
        ))
        fig_hrp.update_layout(
            title=f"Ordem HRP ({hrp_linkage}): {' → '.join(hrp_order)}",
            xaxis={"side": "bottom"},
            yaxis={"autorange": "reversed"},
            height=max(300, 50 * len(hrp_order) + 100),
            margin={"l": 60, "r": 60, "t": 60, "b": 60},
        )
        st.plotly_chart(fig_hrp, width="stretch", key=f"alloc_hrp_chart_{port_name}")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_builder, tab_analysis, tab_forward = st.tabs(
    ["🗂️ Montar Carteiras", "📊 Análise", "🔮 Simulador Futuro"]
)

# ===========================================================================
# TAB 1 — Montar Carteiras
# ===========================================================================
with tab_builder:
    hdr_l, hdr_add, hdr_del, hdr_run = st.columns([3, 1.2, 1.3, 1.4], vertical_alignment="center")
    with hdr_l:
        st.header("Monte suas carteiras")
    with hdr_add:
        with st.popover("➕ Nova carteira", width="stretch"):
            new_name = st.text_input("Nome da carteira", placeholder="Ex.: Balanceada", key="new_port_name").strip()
            if st.button("Criar", type="primary", width="stretch", key="btn_create_port"):
                if not new_name:
                    st.warning("Informe um nome.")
                elif new_name in st.session_state.portfolios:
                    st.warning("Já existe uma carteira com esse nome.")
                else:
                    st.session_state.portfolios[new_name] = []
                    st.session_state["_pending_toast"] = f"Carteira '{new_name}' criada."
                    st.rerun()
    with hdr_del:
        with st.popover("🗑️ Remover", width="stretch"):
            if not st.session_state.portfolios:
                st.caption("Nenhuma carteira para remover.")
            else:
                del_name = st.selectbox(
                    "Carteira a remover", list(st.session_state.portfolios), key="del_port_sel",
                )
                st.warning(f"Todas as transações de **{del_name}** serão apagadas.")
                if st.button("Confirmar remoção", type="primary", width="stretch", key="btn_del_port"):
                    st.session_state.portfolios.pop(del_name, None)
                    st.session_state["_pending_toast"] = f"Carteira '{del_name}' removida."
                    st.rerun()
    with hdr_run:
        if st.button("▶ Executar Análise", type="primary", width="stretch", key="btn_run_top"):
            st.session_state["run_analysis"] = True
            st.session_state["_pending_toast"] = "Análise pronta — abra a aba 📊 Análise."
            st.rerun()

    if not st.session_state.portfolios:
        st.info("Nenhuma carteira cadastrada — clique em **➕ Nova carteira** acima.")
    else:
        port_tabs = st.tabs(list(st.session_state.portfolios.keys()))
        for ptab, port_name in zip(port_tabs, list(st.session_state.portfolios.keys())):
            with ptab:
                purchases = st.session_state.portfolios[port_name]
                cur_sym = _detect_currency(p["ticker"] for p in purchases)
                open_positions = _net_shares(purchases)

                # ── Unified Buy / Sell transaction entry ─────────────────────
                with st.container(border=True):
                    top_l, top_r = st.columns([1.2, 1.2])
                    with top_l:
                        op_type = st.segmented_control(
                            "Operação",
                            ["Compra", "Venda"],
                            default="Compra",
                            key=f"op_{port_name}",
                        ) or "Compra"
                    with top_r:
                        mode = st.segmented_control(
                            "Modo de entrada",
                            ["Detalhado", "Simples"],
                            default="Detalhado",
                            key=f"mode_{port_name}",
                            help=(
                                "Detalhado: informe quantidade, preço e data. "
                                "Simples: informe apenas ticker e data — o app busca o "
                                "fechamento na data e aplica um valor fixo (ou encerra a posição)."
                            ),
                        ) or "Detalhado"

                    if mode == "Detalhado":
                        if op_type == "Compra":
                            c1, c2, c3, c4, c5 = st.columns([1.6, 1.4, 1.2, 1.3, 1.2], vertical_alignment="bottom")
                            new_ticker = c1.text_input(
                                "Ticker", key=f"tick_{port_name}", placeholder="Ex.: AAPL ou PETR4.SA",
                            ).upper().strip()
                            new_date = c2.date_input("Data", key=f"date_{port_name}", value=today())
                            new_shares = c3.number_input(
                                "Quantidade", key=f"shares_{port_name}",
                                min_value=0.0001, value=1.0, step=1.0, format="%.4g",
                            )
                            new_price = c4.number_input(
                                f"Preço ({cur_sym})", key=f"price_{port_name}",
                                min_value=0.0001, value=100.0, step=0.01, format="%.2f",
                            )
                            c5.metric("Total", f"{cur_sym}{new_shares * new_price:,.2f}")
                            if st.button("➕ Registrar Compra", key=f"add_{port_name}",
                                         type="primary", width="stretch") and new_ticker:
                                purchases.append({
                                    "type":   "buy",
                                    "ticker": new_ticker,
                                    "date":   new_date.strftime("%Y-%m-%d"),
                                    "shares": new_shares,
                                    "price":  new_price,
                                    "total":  round(new_shares * new_price, 2),
                                })
                                st.rerun()
                        else:
                            if not open_positions:
                                st.info("Nenhuma posição em aberto para vender.")
                            else:
                                c1, c2, c3, c4, c5 = st.columns([1.6, 1.4, 1.2, 1.3, 1.2], vertical_alignment="bottom")
                                sell_ticker = c1.selectbox(
                                    "Ativo em aberto",
                                    options=list(open_positions.keys()),
                                    format_func=lambda t, pos=open_positions: f"{t} ({pos.get(t, 0.0):.4g} disp.)",
                                    key=f"sell_tick_{port_name}",
                                )
                                sell_date = c2.date_input("Data da venda", key=f"sell_date_{port_name}", value=today())
                                sell_shares = c3.number_input(
                                    "Quantidade", key=f"sell_shares_{port_name}",
                                    min_value=0.0001, value=min(1.0, float(open_positions[sell_ticker])),
                                    step=1.0, format="%.4g",
                                )
                                sell_price = c4.number_input(
                                    f"Preço ({cur_sym})", key=f"sell_price_{port_name}",
                                    min_value=0.0001, value=100.0, step=0.01, format="%.2f",
                                )
                                c5.metric("Total recebido", f"{cur_sym}{sell_shares * sell_price:,.2f}")
                                if st.button("➖ Registrar Venda", key=f"addsell_{port_name}",
                                             type="primary", width="stretch"):
                                    open_qty = open_positions.get(sell_ticker, 0.0)
                                    if sell_shares > open_qty + 1e-9:
                                        st.error(
                                            f"Não é possível vender {sell_shares:g} ações de {sell_ticker} "
                                            f"(apenas {open_qty:.4g} em aberto)."
                                        )
                                    else:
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
                        # ── Simple mode ──────────────────────────────────────
                        if op_type == "Compra":
                            sp1, sp2, sp3, sp4 = st.columns([1.8, 1.4, 1.4, 1.2], vertical_alignment="bottom")
                            simp_ticker = sp1.text_input(
                                "Ticker", key=f"simp_tick_{port_name}", placeholder="Ex.: AAPL ou PETR4.SA",
                            ).upper().strip()
                            simp_date = sp2.date_input("Data", key=f"simp_date_{port_name}", value=today())
                            invest_amt = sp3.number_input(
                                f"Valor por posição ({cur_sym})", key=f"simp_amt_{port_name}",
                                min_value=0.01, value=5000.0, step=100.0, format="%.2f",
                            )
                            add_clicked = sp4.button("➕ Comprar", key=f"simp_add_{port_name}",
                                                     type="primary", width="stretch")
                            if add_clicked and simp_ticker:
                                with st.spinner(f"Buscando fechamento de {simp_ticker}…"):
                                    px = _close_price_on(simp_ticker, simp_date.strftime("%Y-%m-%d"))
                                if px is None or px <= 0:
                                    st.error(
                                        f"Não foi possível obter preço de {simp_ticker} em/após "
                                        f"{simp_date:%Y-%m-%d}. Verifique o ticker e a data."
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
                                    _sym = _detect_currency([*(p["ticker"] for p in purchases)])
                                    st.session_state["_pending_toast"] = (
                                        f"Compra registrada: {_sym}{invest_amt:,.2f} em {simp_ticker} "
                                        f"({shares:.4g} un. @ {_sym}{px:,.2f})."
                                    )
                                    st.rerun()
                        else:
                            if not open_positions:
                                st.info("Nenhuma posição em aberto para encerrar.")
                            else:
                                ss1, ss2, ss3 = st.columns([2, 1.5, 1.3], vertical_alignment="bottom")
                                simp_sell_ticker = ss1.selectbox(
                                    "Posição para encerrar (100%)",
                                    options=list(open_positions.keys()),
                                    format_func=lambda t, pos=open_positions: f"{t} ({pos.get(t, 0.0):.4g} un.)",
                                    key=f"simp_sell_tick_{port_name}",
                                )
                                simp_sell_date = ss2.date_input(
                                    "Data da venda", key=f"simp_sell_date_{port_name}", value=today(),
                                )
                                if ss3.button("➖ Encerrar posição", key=f"simp_sell_{port_name}",
                                              type="primary", width="stretch"):
                                    with st.spinner(f"Buscando fechamento de {simp_sell_ticker}…"):
                                        px = _close_price_on(simp_sell_ticker, simp_sell_date.strftime("%Y-%m-%d"))
                                    if px is None or px <= 0:
                                        st.error(
                                            f"Não foi possível obter preço de {simp_sell_ticker} em/após "
                                            f"{simp_sell_date:%Y-%m-%d}. Verifique a data."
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
                                        st.session_state["_pending_toast"] = (
                                            f"Posição encerrada: {shares:.4g} un. de {simp_sell_ticker} "
                                            f"@ {cur_sym}{px:,.2f} ({cur_sym}{shares * px:,.2f})."
                                        )
                                        st.rerun()

                # ── Allocation summary + donut ───────────────────────────────
                if not purchases:
                    st.info("Nenhuma transação registrada ainda — adicione uma compra acima.")
                else:
                    head_l, head_r = st.columns([4, 1.2], vertical_alignment="center")
                    with head_l:
                        st.markdown("#### Alocação (posições em aberto)")
                    with head_r:
                        with st.popover("🗑️ Limpar carteira", width="stretch"):
                            st.warning(f"Remover todas as transações de **{port_name}**?")
                            if st.button("Confirmar limpeza", key=f"reset_{port_name}",
                                         type="primary", width="stretch"):
                                st.session_state.portfolios[port_name] = []
                                st.session_state["_pending_toast"] = f"Transações de '{port_name}' removidas."
                                st.rerun()

                    summary = _summarize_positions(purchases)
                    totals_by_ticker     = summary["cost_basis"]
                    net_shares_by_ticker = summary["net_shares"]
                    avg_price_by_ticker  = summary["avg_cost"]
                    total_portfolio      = sum(totals_by_ticker.values())
                    latest_prices: dict[str, float] = {}

                    if totals_by_ticker:
                        # Fetch latest close price for open tickers (cached)
                        open_tickers = tuple(sorted(totals_by_ticker.keys()))
                        _price_start = (today() - timedelta(days=7)).strftime("%Y-%m-%d")
                        _price_end   = (today() + timedelta(days=1)).strftime("%Y-%m-%d")
                        try:
                            with st.spinner("Buscando últimas cotações…"):
                                _px = _cached_close_prices(open_tickers, _price_start, _price_end)
                            for t in open_tickers:
                                if t in _px.columns and not _px[t].dropna().empty:
                                    latest_prices[t] = float(_px[t].dropna().iloc[-1])
                        except PRICE_FETCH_ERRORS:
                            pass  # latest_prices stays empty; column shows N/A

                        left, right = st.columns([3.2, 1.8])
                        with left:
                            alloc_rows = []
                            for t, v in sorted(totals_by_ticker.items(), key=lambda x: -x[1]):
                                avg = avg_price_by_ticker[t]
                                cur = latest_prices.get(t)
                                ret = ((cur - avg) / avg * 100) if (cur is not None and avg > 0) else None
                                alloc_rows.append({
                                    "Ticker":                  t,
                                    "Qtd.":                    round(net_shares_by_ticker[t], 4),
                                    f"Preço Médio ({cur_sym})": avg,
                                    f"Custo Base ({cur_sym})":  v,
                                    "Peso (%)":                v / total_portfolio * 100,
                                    f"Último ({cur_sym})":     cur,
                                    "Retorno (%)":             ret,
                                })

                            def _color_return(val):
                                if isinstance(val, (int, float)) and not np.isnan(val):
                                    color = _CLR_POS if val >= 0 else _CLR_NEG
                                    return f"color: {color}; font-weight: bold"
                                return ""

                            _fmt = {
                                f"Preço Médio ({cur_sym})": "{:,.2f}",
                                f"Último ({cur_sym})":      "{:,.2f}",
                                "Retorno (%)":              "{:+.2f}%",
                                f"Custo Base ({cur_sym})":  "{:,.2f}",
                            }
                            st.dataframe(
                                pd.DataFrame(alloc_rows)
                                  .style
                                  .map(_color_return, subset=["Retorno (%)"])
                                  .format(_fmt, na_rep="N/A"),
                                column_config={
                                    "Peso (%)": st.column_config.ProgressColumn(
                                        "Peso (%)",
                                        min_value=0.0,
                                        max_value=100.0,
                                        format="%.1f%%",
                                    ),
                                },
                                width="stretch",
                                hide_index=True,
                            )
                            st.caption(f"Custo base total em aberto: **{cur_sym}{total_portfolio:,.2f}**")

                        with right:
                            fig_pie = go.Figure(go.Pie(
                                labels=list(totals_by_ticker.keys()),
                                values=list(totals_by_ticker.values()),
                                hole=0.45,
                                textinfo="label+percent",
                                textposition="inside",
                                hovertemplate=(
                                    "<b>%{label}</b><br>"
                                    f"{cur_sym}%{{value:,.2f}} (%{{percent}})<extra></extra>"
                                ),
                            ))
                            fig_pie.update_layout(
                                showlegend=False,
                                height=320,
                                margin={"l": 10, "r": 10, "t": 10, "b": 10},
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                            )
                            st.plotly_chart(fig_pie, width="stretch", key=f"builder_pie_{port_name}")
                    else:
                        st.info("Todas as posições estão encerradas (saldo aberto = 0).")

                    # ── Summary KPI cards ────────────────────────────────────
                    total_bought    = summary["total_bought"]
                    total_sold      = summary["total_sold"]
                    net_deployed    = total_bought - total_sold
                    realized_pnl    = summary["realized_pnl"]
                    cost_basis_sold = summary["cost_basis_sold"]
                    realized_pct = (realized_pnl / cost_basis_sold * 100
                                    if cost_basis_sold > 0 else 0.0)
                    pnl_sign = "+" if realized_pnl >= 0 else ""

                    with st.container(border=True):
                        m1, m2, m3, m4, m5 = st.columns(5)
                        m1.metric("Total Comprado",  f"{cur_sym}{total_bought:,.2f}")
                        m2.metric("Total Vendido",   f"{cur_sym}{total_sold:,.2f}")
                        m3.metric("Capital Líquido", f"{cur_sym}{net_deployed:,.2f}")
                        m4.metric(
                            "P&L Realizado",
                            f"{pnl_sign}{cur_sym}{realized_pnl:,.2f}",
                            delta=f"{realized_pct:+.2f}% nas vendas" if cost_basis_sold > 0 else None,
                        )
                        m5.metric(
                            "Retorno Realizado",
                            f"{realized_pct:+.2f}%",
                            delta=f"{pnl_sign}{cur_sym}{realized_pnl:,.2f}" if cost_basis_sold > 0 else None,
                        )

                    if totals_by_ticker:
                        st.divider()
                        _allocation_optimizer_section(
                            port_name,
                            net_shares_by_ticker,
                            totals_by_ticker,
                            latest_prices,
                            cur_sym,
                            rfr,
                        )

                    st.divider()

                    # ── Portfolio value evolution ────────────────────────────
                    st.markdown("#### Evolução do Valor da Carteira")

                    sorted_txns = sorted(purchases, key=_txn_sort_key)
                    evo_tickers = tuple(sorted({p["ticker"] for p in sorted_txns}))
                    first_date  = pd.Timestamp(sorted_txns[0]["date"])
                    today_ts    = pd.Timestamp(today())

                    evo_prices = None
                    try:
                        with st.spinner("Calculando histórico de valor…"):
                            evo_prices = _cached_close_prices(
                                evo_tickers,
                                first_date.strftime("%Y-%m-%d"),
                                (today_ts + timedelta(days=1)).strftime("%Y-%m-%d"),
                            )
                    except PRICE_FETCH_ERRORS as e:
                        st.warning(f"Não foi possível baixar o histórico de preços: {e}")

                    avail_tickers: list[str] = []
                    if evo_prices is not None and not evo_prices.empty:
                        avail_tickers = [
                            t for t in evo_tickers
                            if t in evo_prices.columns and not evo_prices[t].dropna().empty
                        ]
                        missing_evo = [t for t in evo_tickers if t not in avail_tickers]
                        if missing_evo:
                            st.warning(f"Sem histórico de preços para: {', '.join(missing_evo)}")

                    if evo_prices is not None and avail_tickers:
                        evo_px = evo_prices[avail_tickers].ffill()

                        # Build cumulative shares-held & average-cost basis time series
                        shares_held = pd.DataFrame(0.0, index=evo_px.index, columns=avail_tickers)
                        cost_basis  = pd.Series(0.0, index=evo_px.index)
                        run_shares: dict[str, float] = {}
                        run_avg:    dict[str, float] = {}
                        for p in sorted_txns:
                            t = p["ticker"]
                            if t not in shares_held.columns:
                                continue
                            tx_date = pd.Timestamp(p["date"])
                            mask    = shares_held.index >= tx_date
                            if p.get("type", "buy") == "buy":
                                prev_s = run_shares.get(t, 0.0)
                                prev_c = run_avg.get(t, 0.0) if prev_s > 1e-9 else 0.0
                                new_s  = prev_s + p["shares"]
                                run_avg[t]    = (prev_s * prev_c + p["total"]) / new_s if new_s > 0 else 0.0
                                run_shares[t] = new_s
                                shares_held.loc[mask, t] += p["shares"]
                                cost_basis.loc[mask]     += p["total"]
                            else:
                                avg = run_avg.get(t, 0.0)
                                rem = run_shares.get(t, 0.0) - p["shares"]
                                run_shares[t] = rem if rem > 1e-9 else 0.0
                                if run_shares[t] == 0.0:
                                    run_avg[t] = 0.0
                                shares_held.loc[mask, t] -= p["shares"]
                                cost_basis.loc[mask]     -= avg * p["shares"]

                        shares_held = shares_held.clip(lower=0.0)
                        cost_basis  = cost_basis.clip(lower=0.0)

                        # Market value = Σ (shares × close price)
                        market_value = (shares_held * evo_px).sum(axis=1)

                        fig_evo = go.Figure()
                        fig_evo.add_trace(go.Scatter(
                            x=market_value.index, y=market_value.round(2),
                            mode="lines", name="Valor de Mercado",
                            line={"color": "#60a5fa", "width": 2},
                            fill="tozeroy", fillcolor="rgba(96,165,250,0.18)",
                            hovertemplate=f"%{{x|%d/%m/%Y}}<br>Valor: {cur_sym}%{{y:,.2f}}<extra></extra>",
                        ))
                        fig_evo.add_trace(go.Scatter(
                            x=cost_basis.index, y=cost_basis.round(2),
                            mode="lines", name="Custo Base (em aberto)",
                            line={"color": _CLR_WARN, "width": 1.5, "dash": "dash"},
                            hovertemplate=f"%{{x|%d/%m/%Y}}<br>Custo: {cur_sym}%{{y:,.2f}}<extra></extra>",
                        ))

                        # Buy/Sell markers on the market-value line
                        marker_x, marker_y, marker_colors, marker_labels = [], [], [], []
                        for p in sorted_txns:
                            if p["ticker"] not in avail_tickers:
                                continue
                            tx_date = pd.Timestamp(p["date"])
                            pos     = min(market_value.index.searchsorted(tx_date),
                                          len(market_value.index) - 1)
                            marker_x.append(market_value.index[pos])
                            marker_y.append(market_value.iloc[pos])
                            is_buy  = p.get("type", "buy") == "buy"
                            marker_colors.append(_CLR_POS if is_buy else _CLR_NEG)
                            marker_labels.append(
                                f"{'Compra' if is_buy else 'Venda'} {p['shares']:g} {p['ticker']}"
                                f" @ {cur_sym}{p['price']:.2f}"
                            )
                        fig_evo.add_trace(go.Scatter(
                            x=marker_x, y=marker_y,
                            mode="markers", name="Transações",
                            marker={"size": 9, "color": marker_colors, "line": {"color": "#0e1117", "width": 1.5}},
                            customdata=marker_labels,
                            hovertemplate="<b>%{customdata}</b><br>%{x|%d/%m/%Y}<extra></extra>",
                        ))

                        fig_evo.add_hline(y=0, line={"color": _CLR_REF, "dash": "dash", "width": 0.8})
                        fig_evo.update_layout(
                            xaxis_title="Data",
                            yaxis_title=f"Valor da Carteira ({cur_sym})",
                            yaxis_tickprefix=cur_sym,
                            yaxis_tickformat=",.0f",
                            hovermode="x unified",
                            height=400,
                            margin={"t": 20},
                            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
                        )
                        st.plotly_chart(fig_evo, width="stretch", key=f"builder_evo_{port_name}")

                        # ── % variation of portfolio vs. cost basis ──────────
                        st.markdown("#### Retorno da Carteira (%) — Mercado vs. Custo Base")
                        pct_return = pd.Series(np.nan, index=market_value.index)
                        valid = cost_basis > 1e-6
                        pct_return.loc[valid] = (
                            (market_value.loc[valid] - cost_basis.loc[valid])
                            / cost_basis.loc[valid] * 100
                        )
                        pct_return = pct_return.dropna()

                        if not pct_return.empty:
                            last_pct = pct_return.iloc[-1]
                            line_clr = _CLR_POS if last_pct >= 0 else _CLR_NEG
                            fill_clr = ("rgba(74,222,128,0.18)" if last_pct >= 0
                                        else "rgba(248,113,113,0.18)")

                            fig_pct = go.Figure()
                            fig_pct.add_trace(go.Scatter(
                                x=pct_return.index, y=pct_return.round(2),
                                mode="lines", name="Retorno (%)",
                                line={"color": line_clr, "width": 2},
                                fill="tozeroy", fillcolor=fill_clr,
                                hovertemplate="%{x|%d/%m/%Y}<br>Retorno: %{y:+.2f}%<extra></extra>",
                            ))
                            fig_pct.add_hline(y=0, line={"color": _CLR_REF, "dash": "dash", "width": 0.8})
                            fig_pct.update_layout(
                                xaxis_title="Data",
                                yaxis_title="Retorno (%)",
                                yaxis_ticksuffix="%",
                                hovermode="x unified",
                                height=300,
                                margin={"t": 20},
                            )
                            st.plotly_chart(fig_pct, width="stretch", key=f"builder_pct_{port_name}")

                            pmin = pct_return.min()
                            pmax = pct_return.max()
                            pc1, pc2, pc3 = st.columns(3)
                            pc1.metric("Retorno Atual", f"{last_pct:+.2f}%")
                            pc2.metric("Pico de Retorno", f"{pmax:+.2f}%",
                                       delta=f"em {pct_return.idxmax().strftime('%d/%m/%Y')}",
                                       delta_color="off")
                            pc3.metric("Menor Retorno", f"{pmin:+.2f}%",
                                       delta=f"em {pct_return.idxmin().strftime('%d/%m/%Y')}",
                                       delta_color="off")
                    else:
                        st.info("Sem dados de preço suficientes para montar o gráfico de evolução.")

                    st.divider()

                    # ── Transaction history ──────────────────────────────────
                    with st.expander(f"📜 Histórico de Transações ({len(purchases)})", expanded=False):
                        sorted_idx = sorted(range(len(purchases)),
                                            key=lambda i: _txn_sort_key(purchases[i]))
                        running: dict[str, float] = {}
                        history_rows = []
                        for i in sorted_idx:
                            p = purchases[i]
                            is_buy = p.get("type", "buy") == "buy"
                            sign = 1.0 if is_buy else -1.0
                            running[p["ticker"]] = running.get(p["ticker"], 0.0) + sign * p["shares"]
                            history_rows.append({
                                "Data":                p["date"],
                                "Tipo":                "Compra" if is_buy else "Venda",
                                "Ticker":              p["ticker"],
                                "Qtd.":                p["shares"],
                                f"Preço ({cur_sym})":  p["price"],
                                f"Total ({cur_sym})":  p["total"],
                                "Saldo (un.)":         round(running[p["ticker"]], 4),
                            })

                        df_hist = pd.DataFrame(history_rows)
                        df_hist.index = range(1, len(df_hist) + 1)

                        def _style_type(val):
                            color = _CLR_POS if val == "Compra" else _CLR_NEG
                            return f"color: {color}; font-weight: bold"

                        st.dataframe(
                            df_hist.style
                                .map(_style_type, subset=["Tipo"])
                                .format({
                                    f"Preço ({cur_sym})": "{:,.2f}",
                                    f"Total ({cur_sym})": "{:,.2f}",
                                    "Qtd.":               "{:,.4g}",
                                    "Saldo (un.)":        "{:,.4g}",
                                }),
                            width="stretch",
                        )

                        # Remove a specific transaction (numbered to match the table 1..N)
                        remove_labels = {
                            j: (
                                f"#{j + 1} — "
                                f"{'Compra' if purchases[sorted_idx[j]].get('type', 'buy') == 'buy' else 'Venda'}"
                                f"  {purchases[sorted_idx[j]]['ticker']}"
                                f"  |  {purchases[sorted_idx[j]]['date']}"
                                f"  |  {purchases[sorted_idx[j]]['shares']:g}"
                                f" @ {cur_sym}{purchases[sorted_idx[j]]['price']:.2f}"
                            )
                            for j in range(len(sorted_idx))
                        }
                        rc1, rc2 = st.columns([4, 1], vertical_alignment="bottom")
                        with rc1:
                            to_remove = st.selectbox(
                                "Remover transação",
                                options=[None, *range(len(sorted_idx))],
                                format_func=lambda idx, lbls=remove_labels: "—" if idx is None else lbls.get(idx, "—"),
                                key=f"del_{port_name}",
                            )
                        with rc2:
                            if st.button("Remover", key=f"rem_{port_name}", width="stretch") \
                                    and to_remove is not None:
                                purchases.pop(sorted_idx[to_remove])
                                st.rerun()

# ===========================================================================
# TAB 3 — Forward Simulator
# ===========================================================================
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
    st.header("🔮 Simulador de Preços Futuros")
    st.caption(
        "Projeta o preço de cada ativo em conjunto (preservando correlações) a partir "
        "do último fechamento e reagrega no valor da carteira atual (ações em aberto × preço)."
    )

    fwd_ports = {k: v for k, v in st.session_state.portfolios.items() if _net_shares(v)}
    if not fwd_ports:
        st.info("Adicione posições em aberto em **🗂️ Montar Carteiras** para simular.")
        return

    # Keep portfolio & calibration start outside st.form so changing either
    # immediately refreshes the editable per-asset assumptions table.
    sel_c1, sel_c2 = st.columns([2, 1])
    fwd_name = sel_c1.selectbox("Carteira", list(fwd_ports), key="fwd_port")
    fwd_calib_start = sel_c2.date_input(
        "Calibrar desde",
        value=today() - timedelta(days=3 * 365),
        max_value=today() - timedelta(days=45),
        key="fwd_calib",
    )

    fwd_shares = _net_shares(fwd_ports[fwd_name])
    fwd_tickers = tuple(sorted(fwd_shares))
    currency = _detect_currency(fwd_tickers)

    with st.spinner("Baixando preços…"):
        try:
            fwd_prices = _cached_close_prices(
                fwd_tickers,
                fwd_calib_start.strftime("%Y-%m-%d"),
                (today() + timedelta(days=1)).strftime("%Y-%m-%d"),
            )
        except PRICE_FETCH_ERRORS as e:
            st.error(f"Falha ao baixar preços: {e}")
            return

    missing = [
        t for t in fwd_tickers
        if t not in fwd_prices.columns or fwd_prices[t].dropna().empty
    ]
    if missing:
        st.warning(f"Sem histórico de preço, ignorados: {', '.join(missing)}")
    fwd_shares = {t: s for t, s in fwd_shares.items() if t not in missing}
    avail = [t for t in fwd_tickers if t not in missing]
    calib = fwd_prices[avail].dropna() if avail else pd.DataFrame()

    if not fwd_shares or len(calib) <= 30:
        st.warning("Histórico em comum insuficiente para calibrar (mínimo de 30 pregões).")
        return

    # --- Per-asset assumptions (defaults from calibration window) ---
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

    st.caption(
        "Ajuste os parâmetros e as premissas e clique em "
        "**🔄 Atualizar simulação** para recalcular."
    )
    with st.form("fwd_form"):
        c1, c2, c3 = st.columns(3)
        fwd_method = _FWD_METHOD_LABELS[c1.selectbox("Modelo", list(_FWD_METHOD_LABELS))]
        fwd_days   = c2.number_input("Horizonte (pregões)", min_value=21, max_value=1260,
                                     value=252, step=21, key="fwd_days")
        fwd_sims   = c3.number_input("Simulações", min_value=100, max_value=5000,
                                     value=1000, step=100, key="fwd_sims")

        c4, c5, c6, c7 = st.columns(4)
        fwd_vol_mult = c4.slider("Multiplicador de volatilidade", 0.0, 3.0, 1.0, 0.1,
                                 help="1.0 = vol histórica; 1.5 = cenário de estresse.")
        fwd_contrib = c5.number_input("Aporte mensal", min_value=0.0, value=0.0, step=100.0,
                                      help="Somado a cada 21 pregões, dividido pelos pesos-alvo.")
        fwd_rebal = c6.selectbox("Rebalanceamento", ["none", "monthly"],
                                 format_func=lambda s: "Nenhum" if s == "none" else "Mensal")
        fwd_block = c7.number_input("Bloco do bootstrap (pregões)", min_value=1, max_value=63,
                                    value=10, step=1,
                                    help="Só usado no block bootstrap. Blocos maiores preservam "
                                         "mais clustering de volatilidade.")

        st.markdown("**Premissas por ativo** — edite *CAGR esperado* para montar um cenário.")
        edited = st.data_editor(
            assump.round(2),
            disabled=[c for c in assump.columns if c != "CAGR esperado (%)"],
            width='stretch',
            key=f"fwd_assump_{fwd_name}_{fwd_calib_start:%Y%m%d}",
        )
        st.caption(
            f"Calibração: {calib.index[0]:%d/%m/%Y} → {calib.index[-1]:%d/%m/%Y} "
            f"({len(calib)} pregões em comum)."
        )
        mu_override = {t: float(edited.loc[t, "CAGR esperado (%)"]) / 100 for t in edited.index}

        st.form_submit_button("🔄 Atualizar simulação", type="primary")

    with st.spinner("Simulando…"):
        try:
            sim = _cached_forward_sim(
                calib, fwd_shares, int(fwd_sims), int(fwd_days), fwd_method,
                int(fwd_block), mu_override, float(fwd_vol_mult),
                float(fwd_contrib), fwd_rebal,
            )
        except ValueError as e:
            st.error(str(e))
            return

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
    p5, p50, p95 = _fan_chart(fig_fwd, x_dates, vp, fill_rgb="74,222,128",
                              path_color="#4ade80", median_color="#4ade80",
                              max_lines=200)
    fig_fwd.add_trace(go.Scatter(
        x=x_dates, y=invested, mode="lines", name="Capital investido",
        line={"color": "#e2e8f0", "dash": "dash", "width": 1.2},
    ))
    for val in (p5[-1], p50[-1], p95[-1]):
        fig_fwd.add_annotation(x=x_dates[-1], y=val, text=f"{currency} {val:,.0f}",
                               showarrow=False, xanchor="left",
                               font={"color": "#86efac", "size": 10})
    fig_fwd.update_layout(height=520, yaxis_title=f"Valor da carteira ({currency})",
                          xaxis_title="Data (pregões projetados)")
    st.plotly_chart(fig_fwd, width='stretch')

    # --- Final value distribution ---
    final = vp[:, -1]
    fig_hist = go.Figure(go.Histogram(x=final, nbinsx=60,
                                      marker_color="#34d399", opacity=0.75,
                                      name="Valor final"))
    for val, lbl, color in [
        (invested[-1], "Investido", "#e2e8f0"),
        (invested[-1] - summ["var"], "VaR 95%", _CLR_WARN),
        (invested[-1] - summ["cvar"], "CVaR 95%", _CLR_NEG),
        (pct["P50"], "Mediana", _CLR_POS),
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
                                   fillcolor=f"rgba(74,222,128,{alpha})",
                                   line={"width": 0}, name=label))
    fig_a.add_trace(go.Scatter(x=x_dates, y=band[2], name="Mediana",
                               line={"color": _CLR_POS, "width": 2}))
    hist_tail = calib[sel_asset].iloc[-252:]
    fig_a.add_trace(go.Scatter(x=hist_tail.index, y=hist_tail.values,
                               name="Histórico", line={"color": _CLR_MUTED, "width": 1.5}))
    fig_a.update_layout(height=400, yaxis_title=f"Preço {sel_asset}")
    st.plotly_chart(fig_a, width='stretch')


with tab_forward:
    _forward_simulator()

# ===========================================================================
# TAB 2 — Análise
# ===========================================================================
_MC_MODELS = {
    "Bootstrap Histórico": ("bootstrap", "96,165,250", "#93c5fd", "#60a5fa", "#93c5fd"),
    "Student-t":           ("student_t", "251,191,36", "#fcd34d", _CLR_WARN, "#fde68a"),
    "Cauchy":              ("cauchy",    "192,132,252", "#d8b4fe", "#c084fc", "#e9d5ff"),
}


def _plot_monte_carlo_model(
    daily_ret_all: dict[str, pd.Series],
    label: str,
    mc_sims: int,
    mc_days: int,
):
    """Render a Monte Carlo fan chart for all portfolios under one return model."""
    model_key, fill_rgb, path_clr, med_clr, ann_clr = _MC_MODELS[label]
    n = len(daily_ret_all)
    rng = np.random.default_rng(42)
    fig = make_subplots(
        rows=n, cols=1,
        subplot_titles=[f"{nm} — Monte Carlo ({label})" for nm in daily_ret_all],
    )
    days = np.arange(1, mc_days + 1)

    for i, (_name, daily_ret) in enumerate(daily_ret_all.items(), start=1):
        r = daily_ret.dropna().values
        fit_note = None
        if model_key == "bootstrap":
            sampled = rng.choice(r, size=(mc_sims, mc_days), replace=True)
        elif model_key == "student_t":
            df_t, loc_t, scale_t = scipy.stats.t.fit(r)
            sampled = scipy.stats.t.rvs(
                df=df_t, loc=loc_t, scale=scale_t,
                size=(mc_sims, mc_days), random_state=rng,
            )
            fit_note = f"Ajuste: ν = {df_t:.1f}"
        else:
            loc_c, scale_c = scipy.stats.cauchy.fit(r)
            sampled = scipy.stats.cauchy.rvs(
                loc=loc_c, scale=scale_c,
                size=(mc_sims, mc_days), random_state=rng,
            )
            sampled = np.clip(sampled, -0.5, 0.5)
            fit_note = f"Ajuste: loc={loc_c:.4f}, scale={scale_c:.4f}"

        paths = np.cumprod(1 + sampled, axis=1) - 1
        p5, p50, p95 = _fan_chart(
            fig, days, paths * 100,
            fill_rgb=fill_rgb, path_color=path_clr, median_color=med_clr,
            row=i, show_legend=(i == 1),
        )
        fig.add_hline(y=0, line={"color": _CLR_REF, "dash": "dash", "width": 0.8}, row=i, col=1)

        for pct_val in (p5[-1], p50[-1], p95[-1]):
            fig.add_annotation(
                x=mc_days, y=pct_val,
                text=f"{pct_val:.1f}%", showarrow=False,
                xanchor="left", font={"color": ann_clr, "size": 10},
                row=i, col=1,
            )

        if fit_note:
            fig.add_annotation(
                x=0.01, y=0.98, xref="paper", yref="paper",
                text=fit_note, showarrow=False,
                font={"size": 10, "color": ann_clr},
                xanchor="left", yanchor="top",
                row=i, col=1,
            )

        fig.update_yaxes(title_text="Retorno Acumulado (%)", row=i, col=1)
        fig.update_xaxes(title_text="Pregões", row=i, col=1)

    fig.update_layout(height=480 * n)
    st.plotly_chart(fig, width="stretch")


@st.fragment
def _monte_carlo_section(daily_ret_all: dict[str, pd.Series]):
    """Isolated fragment with its own controls and model selector."""
    st.subheader("🎲 Simulação de Monte Carlo")
    st.caption(
        "Simula trajetórias de retorno acumulado da carteira. Escolha um modelo de distribuição "
        "ou compare os três (Bootstrap Histórico, Student-t e Cauchy)."
    )

    c_mod, c_sim, c_days = st.columns([2.4, 1, 1], vertical_alignment="bottom")
    mc_choice = c_mod.segmented_control(
        "Modelo de retorno",
        ["Bootstrap Histórico", "Student-t", "Cauchy", "Comparar todos"],
        default="Bootstrap Histórico",
        key="mc_model_choice",
    ) or "Bootstrap Histórico"
    mc_sims = int(c_sim.number_input(
        "Simulações", min_value=100, max_value=2000, value=500, step=100, key="mc_sims_tab",
    ))
    mc_days = int(c_days.number_input(
        "Horizonte (pregões)", min_value=21, max_value=1260, value=252, step=21, key="mc_days_tab",
    ))

    models_to_run = list(_MC_MODELS.keys()) if mc_choice == "Comparar todos" else [mc_choice]
    for model_label in models_to_run:
        _plot_monte_carlo_model(daily_ret_all, model_label, mc_sims, mc_days)


@st.fragment
def _hill_estimator_section(daily_ret_all: dict[str, pd.Series]):
    """Isolated fragment so adjusting Max k only recomputes the Hill plot/table."""
    st.subheader("⛰️ Hill Estimator — Risco de Cauda Extrema")
    st.caption(
        "O estimador de Hill ξ mede o peso da cauda de perdas. Quanto maior ξ, "
        "mais pesada a cauda e maior a probabilidade de perdas extremas. "
        "Um platô estável no gráfico indica uma estimativa confiável."
    )

    k_max_hill = st.slider(
        "Máx. k (estatísticas de ordem)", min_value=10, max_value=300, value=150, step=10,
        help="Quantidade das maiores perdas diárias utilizadas no gráfico de Hill.",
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

        if pd.isna(xi_stable):
            risk_label = "Dados insuficientes"
        elif xi_stable < 0.25:
            risk_label = "Cauda leve — baixo risco extremo"
        elif xi_stable < 0.50:
            risk_label = "Cauda moderada — risco extremo moderado"
        else:
            risk_label = "Cauda pesada — alto risco extremo (variância pode ser infinita)"

        hill_summary[name] = {
            "Índice de Cauda ξ (estável)": round(xi_stable, 4) if not pd.isna(xi_stable) else float("nan"),
            "Expoente α = 1/ξ": (
                round(1 / xi_stable, 4) if (not pd.isna(xi_stable) and xi_stable != 0) else float("nan")
            ),
            "Avaliação de Risco": risk_label,
        }

    # Reference lines
    fig_hill.add_hline(y=0.25, line={"color": _CLR_POS, "dash": "dot", "width": 1},
                       annotation_text="ξ = 0,25 (leve / moderada)",
                       annotation_position="bottom right")
    fig_hill.add_hline(y=0.50, line={"color": _CLR_WARN, "dash": "dot", "width": 1},
                       annotation_text="ξ = 0,50 (moderada / pesada)",
                       annotation_position="bottom right")

    fig_hill.update_layout(
        title="Hill Plot — Índice de Cauda ξ vs. Número de Estatísticas de Ordem (k)",
        xaxis_title="k (maiores perdas)",
        yaxis_title="ξ (índice de cauda)",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig_hill, width="stretch")

    summary_df = pd.DataFrame(hill_summary).T

    def _color_risk(val):
        text = str(val)
        if "insuficientes" in text:
            return f"color: {_CLR_MUTED}; font-weight: bold"
        if "pesada" in text:
            return f"color: {_CLR_NEG}; font-weight: bold"
        if "moderada" in text:
            return f"color: {_CLR_WARN}; font-weight: bold"
        return f"color: {_CLR_POS}; font-weight: bold"

    st.dataframe(
        summary_df.style.map(_color_risk, subset=["Avaliação de Risco"]),
        width="stretch",
    )


def _rolling_vol_contribution(
    prices: pd.DataFrame,
    weights: dict[str, float],
    window: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Euler decomposition of rolling annualised portfolio volatility (% a.a.).

    For each asset i: RC_i(t) = w_i * Cov_t(r_i, r_p) / sigma_p(t) * sqrt(252) * 100.
    The sum across assets at each date equals the portfolio's rolling annualised volatility.
    """
    tickers = list(weights.keys())
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    daily_returns = prices[tickers].pct_change(fill_method=None).dropna()
    if len(daily_returns) < window:
        return pd.DataFrame(columns=tickers), pd.Series(dtype=float)

    port_ret = (daily_returns * w).sum(axis=1)
    port_vol = port_ret.rolling(window).std()
    safe_vol = port_vol.replace(0.0, np.nan)

    ann_factor = np.sqrt(252) * 100
    contrib = pd.DataFrame(index=daily_returns.index, columns=tickers, dtype=float)
    for t in tickers:
        cov_ip = daily_returns[t].rolling(window).cov(port_ret)
        contrib[t] = (w[t] * cov_ip / safe_vol) * ann_factor

    contrib = contrib.dropna(how="all")
    port_vol_ann = (port_vol * ann_factor).reindex(contrib.index)
    order = contrib.mean().sort_values(ascending=False).index.tolist()
    return contrib[order], port_vol_ann


@st.fragment
def _vol_contribution_section(
    prices: pd.DataFrame,
    weights_all: dict[str, dict[str, float]],
    roll_window: int,
):
    """Stacked area chart of each asset's rolling contribution to portfolio volatility."""
    st.subheader("🧩 Contribuição por Ativo para a Volatilidade Móvel")
    st.caption(
        f"Decomposição de Euler da volatilidade móvel (janela de {roll_window} pregões), "
        "considerando peso e correlação de cada ativo com a carteira. "
        "A soma das camadas equivale à volatilidade anualizada total do portfólio; "
        "valores negativos indicam efeito de diversificação/hedge."
    )

    port_names = list(weights_all.keys())
    c_port, c_mode = st.columns([2, 2])
    if len(port_names) > 1:
        sel_port = c_port.segmented_control(
            "Carteira", port_names, default=port_names[0], key="vol_contrib_port",
        ) or port_names[0]
    else:
        sel_port = port_names[0]

    view_mode = c_mode.segmented_control(
        "Exibição",
        ["Contribuição (% a.a.)", "Participação (% do risco)"],
        default="Contribuição (% a.a.)",
        key="vol_contrib_mode",
    ) or "Contribuição (% a.a.)"

    contrib, port_vol_ann = _rolling_vol_contribution(prices, weights_all[sel_port], roll_window)
    if contrib.empty:
        st.info(f"{sel_port}: histórico insuficiente para a janela de {roll_window} pregões.")
        return

    is_pct_share = view_mode == "Participação (% do risco)"
    plot_df = (
        contrib.div(port_vol_ann.replace(0.0, np.nan), axis=0) * 100
        if is_pct_share
        else contrib
    )

    fig_vc = go.Figure()
    for ticker in plot_df.columns:
        fig_vc.add_trace(go.Scatter(
            x=plot_df.index,
            y=plot_df[ticker].round(2),
            mode="lines",
            name=ticker,
            stackgroup="one",
            line={"width": 0.8},
            hovertemplate="%{y:.2f}%" if is_pct_share else "%{y:.2f} pp",
        ))

    if not is_pct_share:
        fig_vc.add_trace(go.Scatter(
            x=port_vol_ann.index,
            y=port_vol_ann.round(2),
            mode="lines",
            name="Vol. Total do Portfólio",
            line={"color": "#fafafa", "width": 1.6, "dash": "dot"},
            hovertemplate="%{y:.2f}%",
        ))

    fig_vc.update_layout(
        title=f"{sel_port} — {view_mode} ({roll_window} pregões)",
        xaxis_title="Data",
        yaxis_title="Participação no Risco (%)" if is_pct_share else "Contribuição para a Volatilidade (% a.a.)",
        yaxis_ticksuffix="%",
        hovermode="x unified",
        height=440,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    st.plotly_chart(fig_vc, width="stretch")


def _render_analysis():
    if not st.session_state.get("run_analysis"):
        st.info("Configure suas carteiras em **🗂️ Montar Carteiras** e execute a análise.")
        if st.button("▶ Executar Análise agora", type="primary", key="btn_run_in_analysis"):
            st.session_state["run_analysis"] = True
            st.rerun()
        return

    if start_date >= end_date:
        st.error("A data inicial deve ser anterior à data final.")
        return

    if not benchmark:
        st.error("Informe um ticker de benchmark na barra lateral.")
        return

    portfolios = {k: v for k, v in st.session_state.portfolios.items() if v}
    if not portfolios:
        st.error("Adicione pelo menos uma carteira com ativos antes de executar a análise.")
        return

    start_str = start_date.strftime("%Y-%m-%d")
    end_str   = end_date.strftime("%Y-%m-%d")

    with st.spinner("Baixando cotações…"):
        all_tickers = tuple(sorted(
            {p["ticker"] for purchases in portfolios.values() for p in purchases} | {benchmark}
        ))
        try:
            prices = _cached_close_prices(all_tickers, start_str, end_str)
        except PRICE_FETCH_ERRORS as e:
            st.error(f"Falha ao baixar preços: {e}")
            return

    if benchmark not in prices.columns or prices[benchmark].dropna().empty:
        st.error(f"Não foram encontrados dados de preço para o benchmark **{benchmark}** em {start_str} → {end_str}.")
        return

    benchmark_returns = prices[benchmark].pct_change(fill_method=None).dropna()
    if benchmark_returns.empty:
        st.error(f"Observações insuficientes para o benchmark **{benchmark}**.")
        return

    bm_cagr = annualised_return(benchmark_returns)
    benchmark_cum = cumulative_returns(benchmark_returns)
    bm_cum_last = float(benchmark_cum.iloc[-1] * 100) if not benchmark_cum.empty else 0.0

    metrics       = {}
    cum_ret_all   = {}
    daily_ret_all = {}
    weights_all   = {}

    for name, purchases in portfolios.items():
        weights = _portfolio_weights(purchases)
        if not weights:
            continue
        missing_t = [t for t in weights if t not in prices.columns or prices[t].dropna().empty]
        if missing_t:
            st.warning(f"{name}: ativos sem dados ignorados: {', '.join(sorted(missing_t))}")
            weights = {t: w for t, w in weights.items() if t not in missing_t}
            if not weights:
                continue

        ret = build_portfolio_returns(prices, weights)
        if ret.empty:
            st.warning(f"{name}: sem pregões em comum no período {start_str} → {end_str}.")
            continue

        cum = cumulative_returns(ret)
        cum_ret_all[name]   = cum
        daily_ret_all[name] = ret
        weights_all[name]   = weights

        beta  = portfolio_beta(ret, benchmark_returns)
        alpha = portfolio_alpha(ret, benchmark_returns, beta, rfr)
        rec   = drawdown_recovery_days(ret)

        # Volatility drag: arithmetic ann. return − geometric ann. return (CAGR).
        # Exact form, not the σ²/2 approximation — works for fat-tailed series too.
        arith_ann_return = ret.mean() * 252
        geom_ann_return  = annualised_return(ret)
        vol_drag         = arith_ann_return - geom_ann_return

        metrics[name] = {
            "CAGR (%)":                       round(geom_ann_return * 100, 2),
            "Retorno Acum. (%)":              round(cum.iloc[-1] * 100, 2),
            f"CAGR {benchmark} (%)":          round(bm_cagr * 100, 2),
            "Volatilidade Anual (%)":         round(annualised_volatility(ret) * 100, 2),
            "Volatility Drag (%)":            round(vol_drag * 100, 2),
            "Sharpe":                         round(sharpe_ratio(ret, rfr), 4),
            "Sortino":                        round(sortino_ratio(ret, rfr), 4),
            "Calmar":                         round(calmar_ratio(ret), 4),
            "Max Drawdown (%)":               round(max_drawdown(ret) * 100, 2),
            "Recuperação Max DD (pregões)":   rec if rec is not None else "Não recuperado",
            "VaR 95% (%)":                    round(var(ret, 0.95) * 100, 2),
            "CVaR 95% (%)":                   round(cvar(ret, 0.95) * 100, 2),
            f"Beta (vs. {benchmark})":        round(beta, 4),
            f"Alpha (%) (vs. {benchmark})":   round(alpha * 100, 2),
            f"Correlação (vs. {benchmark})":  round(portfolio_correlation(ret, benchmark_returns), 4),
        }

    if not daily_ret_all:
        st.warning(
            "Nenhuma carteira com posições abertas e histórico válido para analisar. "
            "Verifique as posições em aberto e o período selecionado."
        )
        return

    metrics_df = pd.DataFrame(metrics).T
    n = len(daily_ret_all)
    port_names = list(daily_ret_all.keys())

    sub_overview, sub_dd, sub_mc, sub_tail = st.tabs([
        "📊 Visão Geral",
        "🌊 Drawdown & Mensal",
        "🎲 Monte Carlo",
        "⚖️ Correlação & Cauda",
    ])

    # =======================================================================
    # SUB-TAB 1 — Visão Geral
    # =======================================================================
    with sub_overview:
        # Headline KPI cards for the selected portfolio
        focus_port = port_names[0]
        if len(port_names) > 1:
            focus_port = st.segmented_control(
                "Carteira em destaque nos KPIs",
                port_names,
                default=port_names[0],
                key="analysis_kpi_port",
            ) or port_names[0]

        row_kpi = metrics[focus_port]
        cagr_diff = row_kpi["CAGR (%)"] - row_kpi[f"CAGR {benchmark} (%)"]
        cum_diff = row_kpi["Retorno Acum. (%)"] - bm_cum_last

        with st.container(border=True):
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric(
                "CAGR",
                f"{row_kpi['CAGR (%)']:+.2f}%",
                delta=f"{cagr_diff:+.2f} pp vs {benchmark}",
            )
            k2.metric(
                "Retorno Acumulado",
                f"{row_kpi['Retorno Acum. (%)']:+.2f}%",
                delta=f"{cum_diff:+.2f} pp vs {benchmark}",
            )
            k3.metric("Sharpe", f"{row_kpi['Sharpe']:.2f}", help="Retorno excedente anualizado por unidade de volatilidade.")
            k4.metric("Volatilidade Anual", f"{row_kpi['Volatilidade Anual (%)']:.2f}%")
            k5.metric(
                "Max Drawdown",
                f"{row_kpi['Max Drawdown (%)']:.2f}%",
                delta=f"Recup.: {row_kpi['Recuperação Max DD (pregões)']} pregões"
                if isinstance(row_kpi["Recuperação Max DD (pregões)"], int)
                else str(row_kpi["Recuperação Max DD (pregões)"]),
                delta_color="off",
            )

        # Metrics comparison table
        st.subheader("📊 Métricas Comparativas")
        st.dataframe(
            metrics_df,
            column_config={
                "CAGR (%)": st.column_config.NumberColumn(format="%.2f%%", help="Retorno composto anualizado."),
                "Retorno Acum. (%)": st.column_config.NumberColumn(format="%.2f%%"),
                f"CAGR {benchmark} (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Volatilidade Anual (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Volatility Drag (%)": st.column_config.NumberColumn(
                    format="%.2f%%", help="Diferença entre retorno aritmético anualizado e CAGR.",
                ),
                "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                "Sortino": st.column_config.NumberColumn(format="%.2f"),
                "Calmar": st.column_config.NumberColumn(format="%.2f"),
                "Max Drawdown (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "VaR 95% (%)": st.column_config.NumberColumn(format="%.2f%%", help="Perda diária a 95% de confiança."),
                "CVaR 95% (%)": st.column_config.NumberColumn(format="%.2f%%", help="Perda média nos 5% piores pregões."),
            },
            width="stretch",
        )

        # Cumulative returns
        st.subheader("📈 Retorno Acumulado")
        fig_cum = go.Figure()
        for name, cr in cum_ret_all.items():
            fig_cum.add_trace(go.Scatter(x=cr.index, y=(cr * 100).round(2), mode="lines", name=name))
        fig_cum.add_trace(go.Scatter(
            x=benchmark_cum.index, y=(benchmark_cum * 100).round(2),
            mode="lines", name=benchmark,
            line={"color": _CLR_MUTED, "dash": "dash"},
        ))
        fig_cum.add_hline(y=0, line={"color": _CLR_NEG, "dash": "dash", "width": 1})
        fig_cum.update_layout(
            title=f"Retorno Acumulado ({start_str} → {end_str})",
            xaxis_title="Data",
            yaxis_title="Retorno Acumulado (%)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_cum, width="stretch")

        # Rolling annualised volatility
        st.subheader("📉 Volatilidade Anualizada Móvel")
        fig_vol = go.Figure()
        for name, daily_ret in daily_ret_all.items():
            roll_vol = (daily_ret.rolling(roll_window).std() * np.sqrt(252) * 100).dropna()
            fig_vol.add_trace(go.Scatter(
                x=roll_vol.index,
                y=roll_vol.round(2),
                mode="lines",
                name=name,
                hovertemplate="%{y:.2f}%",
            ))
        bm_roll_vol = (benchmark_returns.rolling(roll_window).std() * np.sqrt(252) * 100).dropna()
        fig_vol.add_trace(go.Scatter(
            x=bm_roll_vol.index,
            y=bm_roll_vol.round(2),
            mode="lines",
            name=benchmark,
            line={"color": _CLR_MUTED, "dash": "dash", "width": 1.5},
            hovertemplate="%{y:.2f}%",
        ))
        fig_vol.update_layout(
            title=f"Volatilidade Anualizada Móvel (janela de {roll_window} pregões)",
            xaxis_title="Data",
            yaxis_title="Volatilidade Anualizada (%)",
            yaxis_ticksuffix="%",
            yaxis_rangemode="tozero",
            hovermode="x unified",
        )
        st.plotly_chart(fig_vol, width="stretch")

        # Rolling volatility contribution by asset (stacked area chart)
        _vol_contribution_section(prices, weights_all, roll_window)

    # =======================================================================
    # SUB-TAB 2 — Drawdown & Mensal
    # =======================================================================
    with sub_dd:
        st.subheader("🌊 Underwater Chart (Drawdown a partir do Topo)")
        fig_uw = make_subplots(
            rows=n, cols=1, shared_xaxes=False,
            subplot_titles=[f"{nm} — Drawdown" for nm in daily_ret_all],
        )
        for i, (name, daily_ret) in enumerate(daily_ret_all.items(), start=1):
            cum      = (1 + daily_ret).cumprod()
            peak     = cum.cummax()
            drawdown = (cum - peak) / peak * 100

            max_dd      = drawdown.min()
            max_dd_date = drawdown.idxmin()

            fig_uw.add_trace(go.Scatter(
                x=drawdown.index, y=drawdown.round(2),
                fill="tozeroy", fillcolor="rgba(248,113,113,0.28)",
                line={"color": _CLR_NEG, "width": 1.0},
                name=name, showlegend=False,
            ), row=i, col=1)
            fig_uw.add_hline(y=0, line={"color": _CLR_REF, "dash": "dash", "width": 0.8}, row=i, col=1)
            fig_uw.add_annotation(
                x=max_dd_date, y=max_dd,
                text=f"Max DD: {max_dd:.1f}%",
                showarrow=True, arrowhead=2, arrowcolor="#fca5a5",
                font={"color": "#fca5a5", "size": 10},
                row=i, col=1,
            )
            fig_uw.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=i, col=1)
            fig_uw.update_xaxes(title_text="Data", row=i, col=1)

        fig_uw.update_layout(height=380 * n)
        st.plotly_chart(fig_uw, width="stretch")

        st.subheader("🗓️ Mapa de Calor — Retornos Mensais")
        heatmap_items = list(daily_ret_all.items()) + [(benchmark, benchmark_returns)]
        for name, daily_ret in heatmap_items:
            draw_heatmap_plotly(name, daily_ret)

        st.subheader("📅 Consistência Mensal")
        bm_monthly_pct = ((1 + benchmark_returns).resample("ME").prod() - 1) * 100
        consistency_rows = {}
        for name, daily_ret in daily_ret_all.items():
            monthly = (1 + daily_ret).resample("ME").prod() - 1
            monthly_pct = monthly * 100
            port_aligned, bm_aligned = monthly_pct.align(bm_monthly_pct, join="inner")
            consistency_rows[name] = {
                "Meses Positivos":         int((monthly_pct > 0).sum()),
                "Meses Negativos":         int((monthly_pct < 0).sum()),
                "Melhor Mês (%)":          round(monthly_pct.max(), 2),
                "Pior Mês (%)":            round(monthly_pct.min(), 2),
                f"Meses acima {benchmark}": int((port_aligned > bm_aligned).sum()),
                f"Meses abaixo {benchmark}": int((port_aligned < bm_aligned).sum()),
            }
        st.dataframe(pd.DataFrame(consistency_rows).T, width="stretch")

        st.subheader("🏆 Melhor e Pior Ação por Mês")
        port_tickers = sorted({
            p["ticker"] for purchases in portfolios.values() for p in purchases
            if p["ticker"] in prices.columns
        })
        if port_tickers:
            ticker_prices = prices[port_tickers]
            monthly_ticker = ticker_prices.resample("ME").last().pct_change(fill_method=None).dropna(how="all") * 100

            top_rows = []
            for dt, row in monthly_ticker.iterrows():
                valid = row.dropna()
                if valid.empty:
                    continue
                best_ticker = valid.idxmax()
                top_rows.append({
                    "Mês": dt.strftime("%b %Y"),
                    "Melhor Ativo": best_ticker,
                    "Retorno (%)": round(valid[best_ticker], 2),
                    "Pior Ativo": valid.idxmin(),
                    "Pior Retorno (%)": round(valid.min(), 2),
                })

            if top_rows:
                top_df = pd.DataFrame(top_rows).set_index("Mês")

                def color_return(val):
                    color = _CLR_POS if val > 0 else _CLR_NEG
                    return f"color: {color}; font-weight: bold"

                st.dataframe(
                    top_df.style
                        .map(color_return, subset=["Retorno (%)", "Pior Retorno (%)"])
                        .format({"Retorno (%)": "{:+.2f}%", "Pior Retorno (%)": "{:+.2f}%"}),
                    width="stretch",
                )

    # =======================================================================
    # SUB-TAB 3 — Monte Carlo (isolated fragment)
    # =======================================================================
    with sub_mc:
        _monte_carlo_section(daily_ret_all)

    # =======================================================================
    # SUB-TAB 4 — Correlação & Risco de Cauda
    # =======================================================================
    with sub_tail:
        st.subheader("🔗 Correlação entre Ações")
        for port_name, purchases in portfolios.items():
            tickers = sorted({p["ticker"] for p in purchases if p["ticker"] in prices.columns})
            if len(tickers) < 2:
                st.caption(f"{port_name}: são necessários ao menos 2 ativos com histórico para correlação.")
                continue

            corr = prices[tickers].pct_change(fill_method=None).dropna().corr()
            z    = corr.values
            text = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in z]

            fig_corr = go.Figure(go.Heatmap(
                z=z,
                x=tickers,
                y=tickers,
                zmin=-1, zmax=1, zmid=0,
                colorscale="RdYlGn",
                text=text,
                texttemplate="%{text}",
                textfont={"size": 11},
                colorbar={"title": "Correlação"},
                hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
            ))
            fig_corr.update_layout(
                title={"text": f"{port_name} — Correlação entre Ações", "font": {"size": 14}},
                xaxis={"side": "bottom"},
                yaxis={"autorange": "reversed"},
                height=max(300, 55 * len(tickers) + 100),
                margin={"l": 60, "r": 60, "t": 60, "b": 60},
            )
            st.plotly_chart(fig_corr, width="stretch")

        st.divider()
        _hill_estimator_section(daily_ret_all)
        st.divider()

        # Per-stock tail risk
        st.subheader("⚖️ Risco de Cauda por Ação")
        st.caption(
            "Tabela ordenada por coassimetria (da pior para a melhor). "
            "Passe o mouse sobre os cabeçalhos ou abra o glossário abaixo para detalhes."
        )
        with st.expander("📖 Como interpretar as colunas", expanded=False):
            st.markdown(
                f"- **n** — pregões usados no cálculo. Ações com menos de {MIN_TAIL_OBSERVATIONS} "
                "pregões vão para uma tabela separada, pois os números não são comparáveis.\n"
                "- **Coskew** — coassimetria: comportamento da ação nos dias de maior movimento do "
                "mercado. Negativa significa que os piores retornos ocorrem justamente na turbulência.\n"
                "- **Coskew (jack)** — coassimetria recalculada sem o único pregão de maior influência. "
                "Se diferir muito de Coskew (ou trocar de sinal), o indicador depende de um único dia.\n"
                "- **β⁻** — beta medido apenas nos 20% piores dias do benchmark.\n"
                "- **β⁺** — beta nos 20% melhores dias do benchmark.\n"
                "- **Δβ** — β⁻ menos β⁺. Positivo indica que a ação cai mais do que sobe.\n"
                "- **VaR 95% / 99% (%)** — perda diária superada em 5% ou 1% dos pregões.\n"
                "- **CVaR 95% / 99% (%)** — perda média nos 5% ou 1% piores pregões.\n"
                "- **CVaR⁻/⁺** — razão entre a perda média extrema e o ganho médio extremo (> 1 indica assimetria negativa).\n"
                "- **Skew (95% CI)** — assimetria simples com intervalo bootstrap; `n.s.` indica intervalo contendo zero.\n"
                "- **ξ** — índice de cauda de Hill (< 0,25 leve; 0,25–0,50 moderada; ≥ 0,50 pesada).\n"
                "- **Período** — primeiro e último pregão com preço disponível."
            )

        tail_col_config = {
            "n": st.column_config.NumberColumn(help="Número de pregões usados no cálculo."),
            "Coskew": st.column_config.NumberColumn(
                format="%.3f", help="Coassimetria com o benchmark. Negativa = piores quedas em dias de crise.",
            ),
            "Coskew (jack)": st.column_config.NumberColumn(
                format="%.3f", help="Coskew sem o pregão de maior influência (teste de robustez).",
            ),
            "β⁻": st.column_config.NumberColumn(format="%.3f", help="Beta nos 20% piores dias do benchmark."),
            "β⁺": st.column_config.NumberColumn(format="%.3f", help="Beta nos 20% melhores dias do benchmark."),
            "Δβ": st.column_config.NumberColumn(format="%.3f", help="β⁻ − β⁺. Positivo indica que cai mais do que sobe."),
            "VaR 95% (%)": st.column_config.NumberColumn(format="%.2f%%", help="Perda diária a 95% de confiança."),
            "CVaR 95% (%)": st.column_config.NumberColumn(format="%.2f%%", help="Perda média nos 5% piores dias."),
            "VaR 99% (%)": st.column_config.NumberColumn(format="%.2f%%", help="Perda diária a 99% de confiança."),
            "CVaR 99% (%)": st.column_config.NumberColumn(format="%.2f%%", help="Perda média no 1% pior dos dias."),
            "CVaR⁻/⁺": st.column_config.NumberColumn(format="%.3f", help="Razão perda extrema / ganho extremo (> 1 é desfavorável)."),
            "Skew (95% CI)": st.column_config.TextColumn(help="Assimetria com IC 95% bootstrap ('n.s.' = inclui zero)."),
            "ξ": st.column_config.NumberColumn(format="%.3f", help="Índice de cauda de Hill (<0,25 leve; ≥0,50 pesada)."),
            "Período": st.column_config.TextColumn(help="Janela efetiva de preços disponíveis."),
        }

        def _grey(_val):
            return f"color: {_CLR_MUTED}"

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
                xi_val = stable_tail_index(stock_ret)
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
                    "ξ":              round(xi_val, 3) if not pd.isna(xi_val) else float("nan"),
                    "Período":        f"{span.min():%Y-%m} → {span.max():%Y-%m}",
                }

                target = rows if len(stock_ret) >= MIN_TAIL_OBSERVATIONS else short_rows
                target[ticker] = record

            if not rows and not short_rows:
                st.caption(f"{port_name}: sem histórico suficiente para métricas de cauda.")
                continue

            st.markdown(f"**{port_name}**")

            if rows:
                st.dataframe(_tail_table(rows), column_config=tail_col_config, width="stretch")

            if short_rows:
                st.warning(
                    f"Histórico curto (menos de {MIN_TAIL_OBSERVATIONS} pregões): "
                    f"**{', '.join(sorted(short_rows))}**. Os números abaixo são "
                    "instáveis e não se comparam aos da tabela acima."
                )
                st.dataframe(
                    _tail_table(short_rows).style.map(_grey),
                    column_config=tail_col_config,
                    width="stretch",
                )

            if skipped:
                st.caption(
                    f"Sem dados suficientes para calcular ({MIN_COMPUTABLE_OBSERVATIONS} "
                    f"pregões no mínimo): {', '.join(sorted(skipped))}."
                )


with tab_analysis:
    _render_analysis()
