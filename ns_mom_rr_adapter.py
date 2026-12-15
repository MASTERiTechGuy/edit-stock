"""Research-only backtest adapter for NS-MOM-RR delegating to ResearchPortfolioAccounting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from northstar.backtest.config import CostConfig
from northstar.backtest.costs import calculate_delivery_costs
from northstar.backtest.research_corporate_actions import (
    CorporateActionAuditRecord,
    FractionalDividendAuditRecord,
    FractionalEntitlement,
    SourceCorporateAction,
    TerminalHoldingDisclosure,
    preflight_corporate_actions,
)
from northstar.backtest.research_ledger import (
    DEFAULT_DP_CHARGE_INR,
    ClosedTradeRecord,
    ResearchLedgerSummary,
    cost_config_for_date,
    estimate_market_impact_bps,
    summarize_closed_trades,
)
from northstar.backtest.research_portfolio_accounting import PortfolioValuation, ResearchPortfolioAccounting
from northstar.strategy.ns_mom_rr import (
    CandidateSnapshot,
    NsMomRrConfig,
    compute_disaster_stop_pct,
    compute_momentum_scores,
    filter_eligible_universe,
    select_rebalance_holdings,
)


@dataclass(frozen=True)
class ResearchBar:
    """Daily execution bar for research simulation."""

    instrument_id: int
    symbol: str
    trade_date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class NsMomRrBacktestResult:
    """Summary metrics from a research-only NS-MOM-RR simulation."""

    initial_capital: float
    final_equity: float | None
    net_return_pct: float | None
    total_costs: float
    trades_executed: int
    buys_cancelled_gap: int
    stops_triggered: int
    equity_curve: tuple[tuple[date, float | None], ...]
    rebalance_events: tuple[tuple[date, str, str], ...] = ()
    closed_trades: tuple[ClosedTradeRecord, ...] = ()
    ledger_summary: ResearchLedgerSummary | None = None
    total_dividends_received: float = 0.0
    corporate_action_audits: tuple[CorporateActionAuditRecord, ...] = ()
    fractional_entitlements: tuple[FractionalEntitlement, ...] = ()
    fractional_dividend_audits: tuple[FractionalDividendAuditRecord, ...] = ()
    terminal_holdings: tuple[TerminalHoldingDisclosure, ...] = ()
    unresolved_holding_count: int = 0
    unresolved_cost_basis: float = 0.0
    unresolved_nav_pct: float | None = 0.0
    known_nav: float = 0.0
    total_nav: float | None = None
    fully_reconciled: bool = True
    valuation_history: tuple[PortfolioValuation, ...] = ()


def run_ns_mom_rr_research_backtest(
    *,
    trading_dates: Sequence[date],
    rebalance_dates: set[date],
    bars_by_date: Mapping[date, Mapping[int, ResearchBar]],
    snapshots_by_date: Mapping[date, Sequence[CandidateSnapshot]],
    regime_by_date: Mapping[date, bool] | None = None,
    covariance_by_date: Mapping[date, dict[tuple[int, int], float]] | None = None,
    dividends_by_date: Mapping[date, Mapping[int, float]] | None = None,
    fractional_dividend_policies: Mapping[tuple[int, date], str] | None = None,
    corporate_actions: Sequence[SourceCorporateAction] | None = None,
    evidence_records: Mapping[str, object] | None = None,
    evidence_resolver: Callable[[str], object | None] | None = None,
    isin_resolver: object | None = None,
    config: NsMomRrConfig = NsMomRrConfig(),
    cost_config: CostConfig = CostConfig(),
    initial_capital: float = 1_000_000.0,
    dp_charge_inr: float = DEFAULT_DP_CHARGE_INR,
    impact_coeff_bps: float = 25.0,
    use_dated_fee_schedule: bool = True,
) -> NsMomRrBacktestResult:
    """Execute chronological, point-in-time NS-MOM-RR research simulation."""
    acct = ResearchPortfolioAccounting(initial_capital)
    pending_target_weights: dict[int, float] | None = None
    pending_signal_refs: dict[int, tuple[float, float, float]] = {}

    tdates_by_iid: dict[int, list[date]] = {}
    if corporate_actions:
        for td in trading_dates:
            for iid in bars_by_date.get(td, ()):
                tdates_by_iid.setdefault(iid, []).append(td)
    ca_preflight = preflight_corporate_actions(
        corporate_actions or (), tdates_by_iid,
        evidence_records=evidence_records,
        evidence_resolver=evidence_resolver,
        isin_resolver=isin_resolver,
    )
    ca_index = ca_preflight.applicable_index

    trades_executed = 0
    buys_cancelled_gap = 0
    stops_triggered = 0
    equity_curve: list[tuple[date, float | None]] = []
    valuation_history: list[PortfolioValuation] = []
    rebalance_events: list[tuple[date, str, str]] = []

    for td_idx, td in enumerate(trading_dates):
        day_bars = bars_by_date.get(td, {})
        acct.update_marks(day_bars, td, td_idx)
        day_cost_cfg = cost_config_for_date(td, cost_config) if use_dated_fee_schedule else cost_config

        # 1. Apply verified corporate actions on ex_session_date before dividends, orders, and stops
        if td in ca_index:
            for iid, day_acts in ca_index[td].items():
                m = acct.apply_corporate_actions(iid, day_acts, td, preflight_result=ca_preflight)
                if iid in pending_signal_refs and m != 1.0:
                    sc, adtv, v63 = pending_signal_refs[iid]
                    pending_signal_refs[iid] = (sc / m, adtv, v63)

        # 2. Credit verified cash dividends on ex-date
        if dividends_by_date is not None and td in dividends_by_date:
            for iid, div_ps in dividends_by_date[td].items():
                pol = (fractional_dividend_policies or {}).get((iid, td), "UNRESOLVED")
                acct.credit_dividends(iid, div_ps, td, fractional_policy=pol)

        # 3. Execute pending rebalance orders at today's OPEN (sell before buy)
        if pending_target_weights is not None:
            est_equity = float(acct.estimate_open_equity(day_bars, td))
            for iid in list(acct.positions.keys()):
                if iid not in day_bars:
                    continue
                pos = acct.positions[iid]
                if pos.whole_qty <= 0:
                    continue
                bar = day_bars[iid]
                adtv_est = max(1.0, bar.close * bar.volume)
                target_w = pending_target_weights.get(iid, 0.0)
                if target_w == 0.0:
                    sbps = estimate_market_impact_bps(pos.whole_qty * bar.open, adtv_est, base_slippage_bps=day_cost_cfg.slippage_bps, impact_coeff_bps=impact_coeff_bps)
                    fp = bar.open * (1.0 - sbps / 10_000.0)
                    exit_c = calculate_delivery_costs("SELL", pos.whole_qty * fp, day_cost_cfg).total_cost
                    acct.execute_sell(iid, pos.whole_qty, fp, exit_c, dp_charge_inr, td, exit_reason="SIGNAL_EXIT")
                    trades_executed += 1
                else:
                    target_qty = int((est_equity * target_w) // bar.open)
                    if pos.whole_qty > target_qty:
                        trim_qty = pos.whole_qty - target_qty
                        if iid in pending_signal_refs:
                            _, adtv, _ = pending_signal_refs[iid]
                            trim_qty = min(trim_qty, int((adtv * config.max_adtv_participation) // bar.open))
                        if trim_qty > 0:
                            sbps = estimate_market_impact_bps(trim_qty * bar.open, adtv_est, base_slippage_bps=day_cost_cfg.slippage_bps, impact_coeff_bps=impact_coeff_bps)
                            fp = bar.open * (1.0 - sbps / 10_000.0)
                            exit_c = calculate_delivery_costs("SELL", trim_qty * fp, day_cost_cfg).total_cost
                            acct.execute_sell(iid, trim_qty, fp, exit_c, dp_charge_inr, td, exit_reason="SIGNAL_EXIT")
                            trades_executed += 1

            for iid, target_w in sorted(pending_target_weights.items()):
                if target_w <= 0.0 or iid not in day_bars or iid not in pending_signal_refs:
                    continue
                bar = day_bars[iid]
                sig_close, adtv, vol_63 = pending_signal_refs[iid]
                if bar.open >= sig_close * (1.0 + config.max_open_gap_pct):
                    buys_cancelled_gap += 1
                    continue
                sbps = estimate_market_impact_bps(est_equity * target_w, adtv, base_slippage_bps=day_cost_cfg.slippage_bps, impact_coeff_bps=impact_coeff_bps)
                fp = bar.open * (1.0 + sbps / 10_000.0)
                target_qty = int((est_equity * target_w) // fp)
                cur_qty = acct.positions[iid].whole_qty if iid in acct.positions else 0
                need_qty = target_qty - cur_qty
                if need_qty <= 0:
                    continue
                buy_qty = min(need_qty, int((adtv * config.max_adtv_participation) // fp), int(float(acct.cash) // fp))
                if buy_qty <= 0:
                    continue
                gross = buy_qty * fp
                costs = calculate_delivery_costs("BUY", gross, day_cost_cfg).total_cost
                if gross + costs > float(acct.cash):
                    buy_qty = int((float(acct.cash) * 0.995) // fp)
                    if buy_qty <= 0:
                        continue
                    gross = buy_qty * fp
                    costs = calculate_delivery_costs("BUY", gross, day_cost_cfg).total_cost
                stop_pct = compute_disaster_stop_pct(vol_63, config)
                stop_p = fp * (1.0 - stop_pct)
                acct.execute_buy(iid, bar.symbol, buy_qty, fp, costs, td, stop_price=stop_p)
                trades_executed += 1

            pending_target_weights = None
            pending_signal_refs = {}

        # 4. Check disaster stops intraday
        for iid in list(acct.positions.keys()):
            if iid not in day_bars:
                continue
            pos = acct.positions[iid]
            if pos.whole_qty <= 0 or pos.stop_price is None:
                continue
            bar = day_bars[iid]
            stop_p = float(pos.stop_price)
            if bar.low <= stop_p:
                adtv_est = max(1.0, bar.close * bar.volume)
                sbps = estimate_market_impact_bps(pos.whole_qty * stop_p, adtv_est, base_slippage_bps=day_cost_cfg.slippage_bps, impact_coeff_bps=impact_coeff_bps)
                fp = min(bar.open, stop_p) * (1.0 - sbps / 10_000.0)
                exit_c = calculate_delivery_costs("SELL", pos.whole_qty * fp, day_cost_cfg).total_cost
                acct.execute_sell(iid, pos.whole_qty, fp, exit_c, dp_charge_inr, td, exit_reason="STOP_EXIT", trigger_price=stop_p, evaluated_price=bar.low)
                trades_executed += 1
                stops_triggered += 1

        # 5. Mark-to-market & reconcile
        val = acct.mark_to_market(day_bars, td)
        assert acct.reconcile(val)
        equity_curve.append((td, float(val.total_nav) if val.total_nav is not None else None))
        valuation_history.append(val)

        # 6. Generate rebalance signals at close for next trading day's OPEN
        if td in rebalance_dates:
            cov = covariance_by_date.get(td) if covariance_by_date is not None else None
            if not val.fully_reconciled or val.total_nav is None:
                pending_target_weights = None
                pending_signal_refs = {}
                rebalance_events.append((td, "SKIPPED", "UNRESOLVED_PORTFOLIO_VALUATION"))
            elif covariance_by_date is not None and cov is None:
                pending_target_weights = None
                pending_signal_refs = {}
                rebalance_events.append((td, "SKIPPED", "MISSING_COVARIANCE"))
            else:
                snaps = snapshots_by_date.get(td, ())
                elig = filter_eligible_universe(snaps, config)
                ranked = compute_momentum_scores(elig, config)
                risk_on = regime_by_date.get(td, True) if regime_by_date is not None else True
                pending_target_weights = select_rebalance_holdings(
                    ranked,
                    {iid for iid, p in acct.positions.items() if p.whole_qty > 0},
                    config,
                    regime_risk_on=risk_on,
                    covariance_matrix=cov,
                    enforce_vol_cap=(covariance_by_date is not None),
                )
                pending_signal_refs = {
                    c.instrument_id: (c.raw_close, c.median_traded_value_126, c.daily_vol_63)
                    for c in ranked
                }
                rebalance_events.append((td, "EXECUTED", "OK"))

    final_td = trading_dates[-1] if trading_dates else date.today()
    term_val, term_holdings = acct.build_terminal_valuation(final_td, len(trading_dates) - 1)
    final_eq = float(term_val.total_nav) if term_val.fully_reconciled and term_val.total_nav is not None else None
    net_ret_pct = ((final_eq / initial_capital) - 1.0) * 100.0 if final_eq is not None else None
    frac_ents = tuple(
        FractionalEntitlement(p.instrument_id, float(p.fractional_qty), float(p.fractional_cost_basis), p.entry_date)
        for p in acct.positions.values()
        if p.fractional_qty > 0
    )
    return NsMomRrBacktestResult(
        initial_capital=initial_capital,
        final_equity=final_eq,
        net_return_pct=net_ret_pct,
        total_costs=float(acct.total_costs),
        trades_executed=trades_executed,
        buys_cancelled_gap=buys_cancelled_gap,
        stops_triggered=stops_triggered,
        equity_curve=tuple(equity_curve),
        rebalance_events=tuple(rebalance_events),
        closed_trades=tuple(acct.closed_trades),
        ledger_summary=summarize_closed_trades(acct.closed_trades),
        total_dividends_received=float(acct.total_dividends),
        corporate_action_audits=tuple(acct.ca_audits),
        fractional_entitlements=frac_ents,
        fractional_dividend_audits=tuple(acct.frac_div_audits),
        terminal_holdings=term_holdings,
        unresolved_holding_count=term_val.unresolved_holding_count,
        unresolved_cost_basis=float(term_val.unresolved_cost_basis),
        unresolved_nav_pct=(
            None if not term_val.fully_reconciled else
            (sum(float(h.nav_value or 0.0) for h in term_holdings if h.liquidity_status == "STALE_MARK")
             / float(term_val.known_nav) * 100.0 if term_val.known_nav > 0 else 0.0)
        ),
        known_nav=float(term_val.known_nav),
        total_nav=float(term_val.total_nav) if term_val.total_nav is not None else None,
        fully_reconciled=term_val.fully_reconciled,
        valuation_history=tuple(valuation_history),
    )
