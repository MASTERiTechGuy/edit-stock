"""Regression acceptance suite for shared corporate-action remediation across all adapters."""

from __future__ import annotations

from datetime import date
import pytest

from northstar.backtest.ns_def_trend_adapter import run_ns_def_trend_research_backtest
from northstar.backtest.ns_mom_rr_adapter import ResearchBar, run_ns_mom_rr_research_backtest
from northstar.backtest.ns_stmr_adapter import run_ns_stmr_research_backtest
from northstar.backtest.research_corporate_actions import (
    CanonicalEconomicEvent,
    FractionalEntitlement,
    MissingBarEvidence,
    MissingBarEvidenceRecord,
    SourceCorporateAction,
    apply_ex_date_to_position,
    build_ex_session_index,
    build_terminal_holding_disclosures,
    preflight_corporate_actions,
)
from northstar.strategy.ns_def_trend import DefTrendCandidateSnapshot, NsDefTrendConfig
from northstar.strategy.ns_mom_rr import CandidateSnapshot, NsMomRrConfig
from northstar.strategy.ns_stmr import NsStmrConfig, StmrCandidateSnapshot


def _bar(d: date, iid: int, o: float, c: float, low: float | None = None) -> ResearchBar:
    return ResearchBar(iid, f"S{iid}", d, o, max(o, c), min(o, c) if low is None else low, c, 5_000_000)


def _make_isin_resolver(instrument_id: int, symbol: str, isin: str):
    import sqlite3
    from northstar.data.isin_resolver import HistoricalIsinResolver

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE instruments (id INTEGER PRIMARY KEY, symbol TEXT, exchange TEXT, instrument_type TEXT, isin TEXT)"
    )
    conn.execute(
        "INSERT INTO instruments (id, symbol, exchange, instrument_type, isin) VALUES (?, ?, 'NSE', 'EQUITY', ?)",
        (instrument_id, symbol, isin),
    )
    return HistoricalIsinResolver(conn)


def test_canonical_identity_same_date_split_plus_bonus_and_dedup():
    d_ex = date(2025, 6, 16)
    e_split = CanonicalEconomicEvent("INE296A01024", "SPLIT", d_ex, 2, 1, upstream_event_id="NSE_SPLIT_1")
    e_bonus = CanonicalEconomicEvent("INE296A01024", "BONUS", d_ex, 4, 1)
    assert e_split.canonical_key != e_bonus.canonical_key

    s1 = SourceCorporateAction(e_split, 291, "NSE_CA_CSV", "1", verified=True)
    s1_dup = SourceCorporateAction(e_split, 291, "NSE_BACKUP", "99", verified=True)
    s2 = SourceCorporateAction(e_bonus, 291, "NSE_CA_CSV", "2", verified=True)
    pf = preflight_corporate_actions([s1, s1_dup, s2], {291: [d_ex]})
    applied = set()
    nw, nf, nep, nsp, nec, m, audits = apply_ex_date_to_position(
        instrument_id=291, whole_qty=10, frac_entitlement=None,
        entry_price=9000.0, stop_price=7500.0, entry_cost=100.0,
        actions_for_day=pf.applicable_index[d_ex][291], ex_session_date=d_ex, applied_keys=applied,
        preflight_result=pf,
    )
    assert m == pytest.approx(10.0)
    assert nw == 100
    assert nf is None
    assert nep == pytest.approx(900.0)
    assert nsp == pytest.approx(750.0)
    assert nec == pytest.approx(100.0)
    assert len(audits) == 2
    assert audits[0].applied_multiplier == pytest.approx(2.0)
    assert audits[0].whole_qty_before == 10 and audits[0].whole_qty_after == 20
    assert audits[1].applied_multiplier == pytest.approx(5.0)
    assert audits[1].whole_qty_before == 20 and audits[1].whole_qty_after == 100
    assert audits[0].combined_multiplier == pytest.approx(10.0)

    # Replay / duplicate bar must be a no-op
    nw2, *_ = apply_ex_date_to_position(
        instrument_id=291, whole_qty=nw, frac_entitlement=nf,
        entry_price=nep, stop_price=nsp, entry_cost=nec,
        actions_for_day=pf.applicable_index[d_ex][291], ex_session_date=d_ex, applied_keys=applied,
        preflight_result=pf,
    )
    assert nw2 == 100


def test_unverified_action_quarantined_by_default():
    d_ex = date(2025, 1, 6)
    unverified = SourceCorporateAction(
        CanonicalEconomicEvent("INE999", "BONUS", d_ex, 1, 1), 99, "RAW", "1"
    )
    assert unverified.verified is False
    nw, nf, nep, nsp, nec, m, audits = apply_ex_date_to_position(
        instrument_id=99, whole_qty=10, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=10.0,
        actions_for_day=[unverified], ex_session_date=d_ex, applied_keys=set(),
    )
    assert nw == 10 and m == pytest.approx(1.0)
    assert len(audits) == 1 and audits[0].status == "QUARANTINED"


def test_fractional_entitlement_proportional_basis_and_subsequent_ca():
    d1, d2 = date(2024, 7, 2), date(2025, 7, 2)
    a1 = SourceCorporateAction(CanonicalEconomicEvent("INE000", "BONUS", d1, 1, 2), 1, "NSE", "1", verified=True)
    a2 = SourceCorporateAction(CanonicalEconomicEvent("INE000", "BONUS", d2, 1, 1), 1, "NSE", "2", verified=True)
    pf = preflight_corporate_actions([a1, a2], {1: [d1, d2]})
    applied = set()

    nw1, nf1, nep1, nsp1, nec1, m1, _ = apply_ex_date_to_position(
        instrument_id=1, whole_qty=101, frac_entitlement=None,
        entry_price=150.0, stop_price=120.0, entry_cost=150.0,
        actions_for_day=pf.applicable_index[d1][1], ex_session_date=d1, applied_keys=applied,
        preflight_result=pf,
    )
    total_basis_0 = 101 * 150.0 + 150.0
    assert nw1 == 151
    assert nf1 is not None and nf1.fractional_qty == pytest.approx(0.5)
    assert (nw1 * nep1 + nec1) + nf1.allocated_cost_basis == pytest.approx(total_basis_0)

    nw2, nf2, nep2, nsp2, nec2, m2, _ = apply_ex_date_to_position(
        instrument_id=1, whole_qty=nw1, frac_entitlement=nf1,
        entry_price=nep1, stop_price=nsp1, entry_cost=nec1,
        actions_for_day=pf.applicable_index[d2][1], ex_session_date=d2, applied_keys=applied,
        preflight_result=pf,
    )
    assert nw2 == 303
    assert nf2 is None
    assert (nw2 * nep2 + nec2) == pytest.approx(total_basis_0)


def test_missing_ex_date_bar_and_changed_ex_session_idempotency():
    d_ex = date(2024, 4, 4)
    d_next_1 = date(2024, 10, 28)
    d_next_2 = date(2024, 4, 8)
    resolver = _make_isin_resolver(553, "S553", "INE509F01029")
    rec_1 = MissingBarEvidenceRecord("CF-CA.csv#1", 553, "INE509F01029", d_ex, d_next_1, "SUSPENSION", True)
    rec_2 = MissingBarEvidenceRecord("CF-CA.csv#2", 553, "INE509F01029", d_ex, d_next_2, "SUSPENSION", True)
    ev_1 = MissingBarEvidence("CF-CA.csv#1", True, "SUSPENSION", d_next_1, "Verified suspension", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    ev_2 = MissingBarEvidence("CF-CA.csv#2", True, "SUSPENSION", d_next_2, "Verified suspension", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    act_1 = SourceCorporateAction(CanonicalEconomicEvent("INE509F01029", "SPLIT", d_ex, 10, 1), 553, "NSE", "109", verified=True, missing_bar_evidence=ev_1)
    act_2 = SourceCorporateAction(CanonicalEconomicEvent("INE509F01029", "SPLIT", d_ex, 10, 1), 553, "NSE", "109", verified=True, missing_bar_evidence=ev_2)

    pf1 = preflight_corporate_actions([act_1], {553: [date(2023, 12, 12), d_next_1]}, evidence_records={"CF-CA.csv#1": rec_1}, isin_resolver=resolver)
    idx1 = pf1.applicable_index
    assert d_next_1 in idx1
    pf2 = preflight_corporate_actions([act_2], {553: [date(2023, 12, 12), d_next_2, d_next_1]}, evidence_records={"CF-CA.csv#2": rec_2}, isin_resolver=resolver)
    idx2 = pf2.applicable_index
    assert d_next_2 in idx2

    applied = set()
    nw, *_ = apply_ex_date_to_position(
        instrument_id=553, whole_qty=10, frac_entitlement=None,
        entry_price=1000.0, stop_price=800.0, entry_cost=50.0,
        actions_for_day=idx2[d_next_2][553], ex_session_date=d_next_2, applied_keys=applied,
        preflight_result=pf2,
    )
    assert nw == 100
    nw2, *_ = apply_ex_date_to_position(
        instrument_id=553, whole_qty=nw, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=50.0,
        actions_for_day=idx1[d_next_1][553], ex_session_date=d_next_1, applied_keys=applied,
        preflight_result=pf1,
    )
    assert nw2 == 100


def test_adapters_no_false_ex_date_stop_and_pending_buy_gap_and_terminal_disclosure():
    d1, d2, d3, d4 = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)
    ca = [SourceCorporateAction(CanonicalEconomicEvent("INE1", "BONUS", d3, 1, 1), 1, "NSE", "1", verified=True)]
    ca_new_buy = [SourceCorporateAction(CanonicalEconomicEvent("INE2", "SPLIT", d2, 2, 1), 2, "NSE", "2", verified=True)]

    bars = {
        d1: {1: _bar(d1, 1, 1000.0, 1000.0), 2: _bar(d1, 2, 1000.0, 1000.0)},
        d2: {1: _bar(d2, 1, 1000.0, 1000.0), 2: _bar(d2, 2, 555.0, 555.0)},  # +11% over transformed ref 500 -> gap cancel
        d3: {1: _bar(d3, 1, 500.0, 505.0, low=490.0), 2: _bar(d3, 2, 555.0, 555.0)},
        d4: {2: _bar(d4, 2, 555.0, 555.0)},  # iid 1 missing on final session d4 -> stale terminal mark
    }

    # 1. NS-MOM-RR: no false stop on d3, stale terminal disclosure on d4, new-buy gap cancel on d2
    mom_snaps = {
        d1: [
            CandidateSnapshot(1, "S1", d1, 1000.0, 500.0, 450.0, 5e8, 300, True, True, False, 500.0, 480.0, 460.0, 400.0, 0.015, 0.02),
            CandidateSnapshot(2, "S2", d1, 1000.0, 500.0, 450.0, 5e8, 300, True, True, False, 500.0, 480.0, 460.0, 400.0, 0.015, 0.02),
        ],
        d3: [CandidateSnapshot(1, "S1", d3, 505.0, 505.0, 450.0, 5e8, 300, True, True, False, 505.0, 480.0, 460.0, 400.0, 0.015, 0.02)],
    }
    res_mom = run_ns_mom_rr_research_backtest(
        trading_dates=[d1, d2, d3, d4], rebalance_dates={d1, d3},
        bars_by_date=bars, snapshots_by_date=mom_snaps, corporate_actions=ca + ca_new_buy,
        config=NsMomRrConfig(), initial_capital=1_000_000.0,
    )
    assert res_mom.stops_triggered == 0
    assert res_mom.buys_cancelled_gap == 1
    assert len(res_mom.terminal_holdings) == 1
    assert res_mom.terminal_holdings[0].liquidity_status == "STALE_MARK"
    assert res_mom.terminal_holdings[0].mark_age_sessions == 1
    assert res_mom.terminal_holdings[0].nav_pct > 0.0

    # 2. NS-DEF-TREND
    def_snaps = {
        d1: [
            DefTrendCandidateSnapshot(1, "S1", d1, True, True, 300, 1000.0, 500.0, 450.0, 5e8, True, False, 500.0, 460.0, 0.01),
            DefTrendCandidateSnapshot(2, "S2", d1, True, True, 300, 1000.0, 500.0, 450.0, 5e8, True, False, 500.0, 460.0, 0.01),
        ],
        d3: [DefTrendCandidateSnapshot(1, "S1", d3, True, True, 300, 505.0, 505.0, 450.0, 5e8, True, False, 505.0, 460.0, 0.01)],
    }
    res_def = run_ns_def_trend_research_backtest(
        trading_dates=[d1, d2, d3, d4], rebalance_dates={d1, d3},
        bars_by_date=bars, snapshots_by_date=def_snaps, corporate_actions=ca + ca_new_buy,
        config=NsDefTrendConfig(), initial_capital=1_000_000.0,
    )
    assert res_def.stops_triggered == 0
    assert res_def.buys_cancelled_gap == 1
    assert res_def.terminal_holdings[0].nav_pct > 0.0

    # 3. NS-STMR
    stmr_snaps = {
        d1: [
            StmrCandidateSnapshot(1, "S1", d1, True, True, 250, 1000.0, 500.0, 450.0, 520.0, -0.06, 5e8),
            StmrCandidateSnapshot(2, "S2", d1, True, True, 250, 1000.0, 500.0, 450.0, 520.0, -0.06, 5e8),
        ],
        d2: [StmrCandidateSnapshot(1, "S1", d2, True, True, 250, 1000.0, 500.0, 450.0, 520.0, -0.06, 5e8)],
        d3: [StmrCandidateSnapshot(1, "S1", d3, True, True, 250, 505.0, 505.0, 450.0, 520.0, -0.02, 5e8)],
        d4: [],
    }
    res_stmr = run_ns_stmr_research_backtest(
        trading_dates=[d1, d2, d3, d4], bars_by_date=bars, snapshots_by_date=stmr_snaps,
        corporate_actions=ca + ca_new_buy, config=NsStmrConfig(holding_days_exit=5), initial_capital=1_000_000.0,
    )
    assert res_stmr.stops_triggered == 0
    assert res_stmr.buys_cancelled_gap >= 1
    assert res_stmr.terminal_holdings[0].nav_pct > 0.0


def test_distinct_same_terms_events_not_collapsed_and_missing_bar_quarantine():
    d_ex = date(2025, 3, 10)
    e1 = CanonicalEconomicEvent("INE111", "BONUS", d_ex, 1, 1, upstream_event_id="TRANCHE_A")
    e2 = CanonicalEconomicEvent("INE111", "BONUS", d_ex, 1, 1, upstream_event_id="TRANCHE_B")
    assert e1.canonical_key != e2.canonical_key

    s1 = SourceCorporateAction(e1, 1, "NSE", "1", verified=True)
    s2 = SourceCorporateAction(e2, 1, "NSE", "2", verified=True)
    pf = preflight_corporate_actions([s1, s2], {1: [d_ex]})
    nw, *_ = apply_ex_date_to_position(
        instrument_id=1, whole_qty=10, frac_entitlement=None,
        entry_price=400.0, stop_price=300.0, entry_cost=20.0,
        actions_for_day=pf.applicable_index[d_ex][1], ex_session_date=d_ex, applied_keys=set(),
        preflight_result=pf,
    )
    assert nw == 40  # 2.0 * 2.0 = 4.0x

    # Missing ex-date bar without missing_bar_evidence_verified=True must be quarantined
    d_miss = date(2024, 4, 4)
    d_next = date(2024, 10, 28)
    act_unv = SourceCorporateAction(
        CanonicalEconomicEvent("INE509F01029", "SPLIT", d_miss, 10, 1),
        553, "NSE", "109", verified=True, missing_bar_evidence=None,
    )
    idx_q = build_ex_session_index([act_unv], {553: [date(2023, 12, 12), d_next]})
    assert d_next not in idx_q
    pf_q = preflight_corporate_actions([act_unv], {553: [date(2023, 12, 12), d_next]})
    assert len(pf_q.quarantined_decisions) == 1
    assert pf_q.quarantined_decisions[0].reason_code == "MISSING_EVIDENCE_RECORD"


def test_fractional_dividend_quarantine_full_close_and_genuine_post_ca_stop():
    d1, d2, d3, d4 = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)
    # 1:2 bonus (1.5x) on d3, plus dividend on d4
    ca = [SourceCorporateAction(CanonicalEconomicEvent("INE1", "BONUS", d3, 1, 2), 1, "NSE", "1", verified=True)]
    bars = {
        d1: {1: _bar(d1, 1, 150.0, 150.0)},
        d2: {1: _bar(d2, 1, 150.0, 150.0)},
        d3: {1: _bar(d3, 1, 100.0, 100.0)},
        d4: {1: _bar(d4, 1, 100.0, 60.0, low=55.0)},  # genuine post-CA stop breach
    }
    stmr_snaps = {
        d1: [StmrCandidateSnapshot(1, "S1", d1, True, True, 250, 150.0, 100.0, 90.0, 110.0, -0.06, 5e8)],
        d2: [], d3: [], d4: [],
    }
    res = run_ns_stmr_research_backtest(
        trading_dates=[d1, d2, d3, d4],
        bars_by_date=bars,
        snapshots_by_date=stmr_snaps,
        dividends_by_date={d4: {1: 2.0}},
        corporate_actions=ca,
        config=NsStmrConfig(holding_days_exit=10),
        initial_capital=1_000_000.0,
    )
    assert res.stops_triggered == 1
    assert res.closed_trades[0].exit_reason == "STOP_EXIT"
    assert res.closed_trades[0].trigger_price is not None
    assert res.closed_trades[0].evaluated_price == pytest.approx(55.0)
    assert len(res.fractional_entitlements) == 1
    assert len(res.fractional_dividend_audits) == 1
    assert res.fractional_dividend_audits[0].status == "QUARANTINED_FRACTIONAL_DIVIDEND"


def test_ambiguous_same_terms_without_upstream_id_quarantined():
    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE777", "BONUS", d_ex, 1, 1, upstream_event_id=None)
    s1 = SourceCorporateAction(e, 7, "SRC_A", "10", verified=True)
    s2 = SourceCorporateAction(e, 7, "SRC_B", "20", verified=True)
    pf = preflight_corporate_actions([s1, s2], {7: [d_ex]})
    nw, *_rest, m, audits = apply_ex_date_to_position(
        instrument_id=7, whole_qty=10, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=10.0,
        actions_for_day=[s1, s2], ex_session_date=d_ex, applied_keys=set(),
        preflight_result=pf,
    )
    assert nw == 10 and m == pytest.approx(1.0)
    assert len(audits) == 2
    assert all(a.status == "QUARANTINED" and a.reason == "ACTION_NOT_IN_ACCEPTED_PREFLIGHT" for a in audits)
    assert all(q.reason_code == "AMBIGUOUS_SAME_TERMS_NO_UPSTREAM_ID" for q in pf.quarantined_decisions)


def test_unknown_terminal_mark_and_fractional_dividend_policies_and_nav_recon():
    # Scenario 10: Terminal holding without any valid mark
    th, u_cnt, u_basis, u_pct = build_terminal_holding_disclosures(
        positions={1: (10, 100.0, 80.0, date(2025, 1, 2), 10.0)},
        frac_map={1: FractionalEntitlement(1, 0.5, 50.0, date(2025, 1, 3))},
        last_valid_marks={},
        symbols={1: "S1"},
        final_date=date(2025, 1, 7),
        final_td_idx=3,
        total_known_equity=500_000.0,
    )
    assert u_cnt == 1
    assert u_basis == pytest.approx(1060.0)
    assert u_pct is None
    assert th[0].mark_price is None and th[0].nav_value is None
    assert th[0].liquidity_status == "UNKNOWN_MARK_UNRESOLVED"

    # Scenario 16: Explicit fractional dividend policies (ELIGIBLE, INELIGIBLE, UNRESOLVED)
    d1, d2, d3, d4 = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)
    ca = [SourceCorporateAction(CanonicalEconomicEvent("INE1", "BONUS", d3, 1, 2), 1, "NSE", "1", verified=True)]
    bars = {
        d1: {1: _bar(d1, 1, 150.0, 150.0)},
        d2: {1: _bar(d2, 1, 150.0, 150.0)},
        d3: {1: _bar(d3, 1, 100.0, 100.0)},
        d4: {1: _bar(d4, 1, 100.0, 100.0)},
    }
    snaps = {d1: [StmrCandidateSnapshot(1, "S1", d1, True, True, 250, 150.0, 100.0, 90.0, 110.0, -0.06, 5e8)], d2: [], d3: [], d4: []}
    # max_position_pct=0.10, initial_capital=1_510.0 -> 1 share on d2 -> 1.5x on d3 -> 1 whole + 0.5 frac -> dividend on d4
    res_elig = run_ns_stmr_research_backtest(
        trading_dates=[d1, d2, d3, d4], bars_by_date=bars, snapshots_by_date=snaps,
        dividends_by_date={d4: {1: 4.0}},
        fractional_dividend_policies={(1, d4): "ELIGIBLE"},
        corporate_actions=ca, config=NsStmrConfig(holding_days_exit=10, max_position_pct=0.10), initial_capital=1_510.0,
    )
    assert len(res_elig.fractional_entitlements) == 1
    assert res_elig.fractional_dividend_audits[0].status == "ELIGIBLE_CREDITED"
    assert res_elig.fractional_dividend_audits[0].entitlement_amount == pytest.approx(2.0)

    res_inelig = run_ns_stmr_research_backtest(
        trading_dates=[d1, d2, d3, d4], bars_by_date=bars, snapshots_by_date=snaps,
        dividends_by_date={d4: {1: 4.0}},
        fractional_dividend_policies={(1, d4): "INELIGIBLE"},
        corporate_actions=ca, config=NsStmrConfig(holding_days_exit=10, max_position_pct=0.10), initial_capital=1_510.0,
    )
    assert res_inelig.fractional_dividend_audits[0].status == "INELIGIBLE_ZERO"
    assert res_inelig.fractional_dividend_audits[0].entitlement_amount == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Attempt 1 Regression Tests (Event Identity, Preflight, Missing-Bar Evidence,
# Verification & Quarantine)
# ---------------------------------------------------------------------------


def test_reg_01_unique_upstream_event_id_preserved():
    from northstar.backtest.research_corporate_actions import resolve_corporate_action_identity

    d_ex = date(2025, 6, 16)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d_ex, 2, 1, upstream_event_id="NSE_SPLIT_2025_01"),
        291, "NSE_CA_CSV", "row_1", verified=True,
    )
    ident = resolve_corporate_action_identity(act)
    assert ident.identity_type == "UPSTREAM_ID"
    assert ident.is_unambiguous is True
    assert "NSE_SPLIT_2025_01" in (ident.identity_key or "")


def test_reg_02_distinct_upstream_ids_same_terms_remain_distinguishable():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 3, 10)
    s1 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="TRANCHE_A"),
        1, "NSE", "1", verified=True,
    )
    s2 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="TRANCHE_B"),
        1, "NSE", "2", verified=True,
    )
    res = preflight_corporate_actions([s1, s2], {1: [d_ex]})
    assert len(res.accepted_actions) == 2
    assert len(res.quarantined_decisions) == 0
    assert len(res.applicable_index[d_ex][1]) == 2


def test_reg_03_repeated_same_upstream_id_is_idempotent():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 3, 10)
    s1 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="NSE_UP_99"),
        1, "NSE_PRIMARY", "1", verified=True,
    )
    s1_rep = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="NSE_UP_99"),
        1, "NSE_MIRROR", "99", verified=True,
    )
    res = preflight_corporate_actions([s1, s1_rep], {1: [d_ex]})
    assert len(res.accepted_actions) == 1
    assert len(res.applicable_index[d_ex][1]) == 1


def test_reg_04_source_record_id_preserved_without_upstream_id():
    from northstar.backtest.research_corporate_actions import resolve_corporate_action_identity

    d_ex = date(2025, 3, 10)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id=None),
        1, "NSE_CA_CSV", "ROW_42", verified=False,
    )
    ident = resolve_corporate_action_identity(act)
    assert ident.identity_type == "SOURCE_RECORD"
    assert "NSE_CA_CSV:ROW_42" in (ident.identity_key or "")


def test_reg_05_two_same_terms_different_source_ids_both_quarantined_in_preflight():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE777A01011", "BONUS", d_ex, 1, 1, upstream_event_id=None)
    s1 = SourceCorporateAction(e, 7, "SRC_A", "10", verified=True)
    s2 = SourceCorporateAction(e, 7, "SRC_B", "20", verified=True)
    res = preflight_corporate_actions([s1, s2], {7: [d_ex]})
    assert len(res.accepted_actions) == 0
    assert len(res.quarantined_decisions) == 2
    assert all(q.reason_code == "AMBIGUOUS_SAME_TERMS_NO_UPSTREAM_ID" for q in res.quarantined_decisions)
    assert d_ex not in res.applicable_index


def test_reg_06_three_members_ambiguous_group_all_quarantined():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE777A01011", "SPLIT", d_ex, 5, 1, upstream_event_id=None)
    s1 = SourceCorporateAction(e, 7, "SRC_A", "1", verified=True)
    s2 = SourceCorporateAction(e, 7, "SRC_B", "2", verified=True)
    s3 = SourceCorporateAction(e, 7, "SRC_C", "3", verified=True)
    res = preflight_corporate_actions([s1, s2, s3], {7: [d_ex]})
    assert len(res.accepted_actions) == 0
    assert len(res.quarantined_decisions) == 3
    assert d_ex not in res.applicable_index


def test_reg_07_unrelated_different_terms_event_not_quarantined():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 4, 1)
    e_amb = CanonicalEconomicEvent("INE777A01011", "BONUS", d_ex, 1, 1, upstream_event_id=None)
    e_ok = CanonicalEconomicEvent("INE777A01011", "SPLIT", d_ex, 2, 1, upstream_event_id=None)
    s1 = SourceCorporateAction(e_amb, 7, "SRC_A", "1", verified=True)
    s2 = SourceCorporateAction(e_amb, 7, "SRC_B", "2", verified=True)
    s_ok = SourceCorporateAction(e_ok, 7, "SRC_A", "3", verified=True)
    res = preflight_corporate_actions([s1, s2, s_ok], {7: [d_ex]})
    assert len(res.accepted_actions) == 1
    assert res.accepted_actions[0].economic_event.action_type == "SPLIT"
    assert len(res.quarantined_decisions) == 2


def test_reg_08_reordering_input_does_not_change_decisions():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 4, 1)
    e_amb = CanonicalEconomicEvent("INE777A01011", "BONUS", d_ex, 1, 1)
    e_ok = CanonicalEconomicEvent("INE777A01011", "SPLIT", d_ex, 2, 1)
    s1 = SourceCorporateAction(e_amb, 7, "SRC_A", "1", verified=True)
    s2 = SourceCorporateAction(e_amb, 7, "SRC_B", "2", verified=True)
    s_ok = SourceCorporateAction(e_ok, 7, "SRC_A", "3", verified=True)

    r1 = preflight_corporate_actions([s1, s2, s_ok], {7: [d_ex]})
    r2 = preflight_corporate_actions([s_ok, s2, s1], {7: [d_ex]})
    assert [(d.source_provenance, d.decision, d.reason_code) for d in r1.all_decisions] == [
        (d.source_provenance, d.decision, d.reason_code) for d in r2.all_decisions
    ]


def test_reg_09_reordering_input_does_not_change_applicable_index():
    d_ex = date(2025, 4, 1)
    e1 = CanonicalEconomicEvent("INE111A01011", "SPLIT", d_ex, 2, 1, upstream_event_id="U1")
    e2 = CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="U2")
    s1 = SourceCorporateAction(e1, 7, "SRC_A", "1", verified=True)
    s2 = SourceCorporateAction(e2, 7, "SRC_B", "2", verified=True)

    idx1 = build_ex_session_index([s1, s2], {7: [d_ex]})
    idx2 = build_ex_session_index([s2, s1], {7: [d_ex]})
    assert [a.economic_event.upstream_event_id for a in idx1[d_ex][7]] == [
        a.economic_event.upstream_event_id for a in idx2[d_ex][7]
    ]


def test_reg_10_ambiguous_group_never_appears_in_applicable_index():
    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE777A01011", "BONUS", d_ex, 1, 1, upstream_event_id=None)
    s1 = SourceCorporateAction(e, 7, "SRC_A", "10", verified=True)
    s2 = SourceCorporateAction(e, 7, "SRC_B", "20", verified=True)
    idx = build_ex_session_index([s1, s2], {7: [d_ex]})
    assert d_ex not in idx


def test_reg_11_fully_valid_traceable_missing_bar_evidence_passes():
    from northstar.backtest.research_corporate_actions import MissingBarEvidenceRecord

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    resolver = _make_isin_resolver(553, "S553", "INE509F01029")
    rec = MissingBarEvidenceRecord(
        source_reference="NSE_CIRCULAR_2024_04_04",
        instrument_id=553,
        isin="INE509F01029",
        ex_date=d_ex,
        first_subsequent_bar_date=d_next,
        cause_classification="SUSPENSION",
        isin_continuity_verified=True,
    )
    ev = MissingBarEvidence(
        source_reference="NSE_CIRCULAR_2024_04_04",
        isin_continuity_verified=True,
        cause_classification="SUSPENSION",
        first_subsequent_bar_date=d_next,
        rationale="Verified suspension",
        isin="INE509F01029",
        ex_date=d_ex,
        instrument_id=553,
    )
    assert ev.is_sufficient(
        expected_instrument_id=553,
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[date(2024, 4, 3), d_next],
        evidence_records={"NSE_CIRCULAR_2024_04_04": rec},
        isin_resolver=resolver,
    ) is True


def test_reg_12_missing_expected_isin_fails():
    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="", ex_date=d_ex)
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": ev},
    ) is False


def test_reg_13_missing_expected_ex_date_fails():
    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=None)
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": ev},
    ) is False


def test_reg_14_missing_subsequent_valid_bar_date_fails():
    d_ex = date(2024, 4, 4)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", None, "OK", isin="INE509F01029", ex_date=d_ex)
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[date(2024, 4, 8)],
        evidence_records={"REF1": ev},
    ) is False


def test_reg_15_instrument_identity_mismatch_fails():
    from northstar.backtest.research_corporate_actions import MissingBarEvidenceRecord

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    rec = MissingBarEvidenceRecord("REF1", 999, "INE509F01029", d_ex, d_next, "SUSPENSION", True)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=999)
    assert ev.is_sufficient(
        expected_instrument_id=553,
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": rec},
    ) is False


def test_reg_16_isin_mismatch_fails():
    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE_WRONG", ex_date=d_ex)
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": ev},
    ) is False


def test_reg_17_invalid_date_ordering_fails():
    d_ex = date(2024, 4, 4)
    # Equal to ex_date (not strictly after) or before ex_date must fail
    ev_same = MissingBarEvidence("REF1", True, "SUSPENSION", d_ex, "OK", isin="INE509F01029", ex_date=d_ex)
    ev_before = MissingBarEvidence("REF1", True, "SUSPENSION", date(2024, 4, 3), "OK", isin="INE509F01029", ex_date=d_ex)
    assert ev_same.is_sufficient(
        expected_isin="INE509F01029", expected_ex_date=d_ex, instrument_tdates=[d_ex], evidence_records={"REF1": ev_same},
    ) is False
    assert ev_before.is_sufficient(
        expected_isin="INE509F01029", expected_ex_date=d_ex, instrument_tdates=[date(2024, 4, 3)], evidence_records={"REF1": ev_before},
    ) is False


def test_reg_18_unsupported_cause_classification_fails():
    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("REF1", True, "MADE_UP_REASON", d_next, "OK", isin="INE509F01029", ex_date=d_ex)
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": ev},
    ) is False


def test_reg_19_unresolvable_source_reference_fails():
    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("REF_MISSING", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex)
    # Without evidence_records resolver, cannot resolve
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
    ) is False


def test_reg_20_evidence_belonging_to_another_instrument_fails():
    from northstar.backtest.research_corporate_actions import MissingBarEvidenceRecord

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    rec = MissingBarEvidenceRecord("REF1", 888, "INE888", d_ex, d_next, "SUSPENSION", True)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    assert ev.is_sufficient(
        expected_instrument_id=553,
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": rec},
    ) is False


def test_reg_21_evidence_belonging_to_another_event_date_fails():
    from northstar.backtest.research_corporate_actions import MissingBarEvidenceRecord

    d_ex = date(2024, 4, 4)
    d_other = date(2024, 5, 4)
    d_next = date(2024, 4, 8)
    rec = MissingBarEvidenceRecord("REF1", 553, "INE509F01029", d_other, d_next, "SUSPENSION", True)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    assert ev.is_sufficient(
        expected_instrument_id=553,
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={"REF1": rec},
    ) is False


def test_reg_22_boolean_only_evidence_fails():
    from northstar.backtest.research_corporate_actions import validate_missing_bar_evidence

    d_ex = date(2024, 4, 4)
    ok, reason = validate_missing_bar_evidence(
        True,  # type: ignore[arg-type]
        expected_instrument_id=553,
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[date(2024, 4, 8)],
    )
    assert ok is False
    assert reason == "MISSING_EVIDENCE_RECORD"


def test_reg_23_nonempty_nonexistent_filename_reference_fails():
    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("nonexistent_file_123.csv", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex)
    assert ev.is_sufficient(
        expected_isin="INE509F01029",
        expected_ex_date=d_ex,
        instrument_tdates=[d_next],
        evidence_records={},
    ) is False


def test_reg_24_parsing_success_does_not_imply_verified_status():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 1, 6)
    act = SourceCorporateAction(CanonicalEconomicEvent("INE999A01011", "BONUS", d_ex, 1, 1), 99, "RAW", "1")
    assert act.verified is False
    res = preflight_corporate_actions([act], {99: [d_ex]})
    assert len(res.accepted_actions) == 0
    assert len(res.quarantined_decisions) == 1
    assert res.quarantined_decisions[0].verified is False


def test_reg_25_source_record_id_does_not_imply_verified_status():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 1, 6)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE999A01011", "BONUS", d_ex, 1, 1),
        99, "NSE_CA_CSV", "ROW_12345",
    )
    res = preflight_corporate_actions([act], {99: [d_ex]})
    assert len(res.accepted_actions) == 0
    assert res.quarantined_decisions[0].reason_code == "UNVERIFIED_ACTION"


def test_reg_26_unresolved_evidence_reference_does_not_imply_verified_status():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("UNRESOLVED.csv", True, "SUSPENSION", d_next, "Claimed", isin="INE509F01029", ex_date=d_ex)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE509F01029", "SPLIT", d_ex, 10, 1),
        553, "NSE", "109", verified=True, missing_bar_evidence=ev,
    )
    res = preflight_corporate_actions([act], {553: [date(2024, 4, 3), d_next]})
    assert len(res.accepted_actions) == 0
    assert len(res.quarantined_decisions) == 1
    assert res.quarantined_decisions[0].decision == "QUARANTINED"


def test_reg_27_every_rejected_event_has_meaningful_quarantine_reason():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 1, 6)
    bad_isin = SourceCorporateAction(CanonicalEconomicEvent("", "BONUS", d_ex, 1, 1), 99, "NSE", "1", verified=True)
    bad_type = SourceCorporateAction(CanonicalEconomicEvent("INE1", "DIVIDEND", d_ex, 1, 1), 99, "NSE", "2", verified=True)
    unver = SourceCorporateAction(CanonicalEconomicEvent("INE1", "BONUS", d_ex, 1, 1), 99, "NSE", "3", verified=False)
    res = preflight_corporate_actions([bad_isin, bad_type, unver], {99: [d_ex]})
    assert len(res.quarantined_decisions) == 3
    for q in res.quarantined_decisions:
        assert q.reason_code and q.reason_code not in {"OK", "invalid event"}


def test_reg_28_ambiguous_group_audit_records_retain_all_conflicting_source_identities():
    from northstar.backtest.research_corporate_actions import preflight_corporate_actions

    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE777A01011", "BONUS", d_ex, 1, 1, upstream_event_id=None)
    s1 = SourceCorporateAction(e, 7, "SRC_A", "10", verified=True)
    s2 = SourceCorporateAction(e, 7, "SRC_B", "20", verified=True)
    res = preflight_corporate_actions([s1, s2], {7: [d_ex]})
    assert len(res.quarantined_decisions) == 2
    for q in res.quarantined_decisions:
        assert set(q.competing_source_provenances) == {"SRC_A:10", "SRC_B:20"}


def test_reg_29_invalid_records_cannot_enter_applicable_ex_date_index():
    d_ex = date(2025, 4, 1)
    unver = SourceCorporateAction(CanonicalEconomicEvent("INE1", "BONUS", d_ex, 1, 1), 7, "NSE", "1", verified=False)
    no_id = SourceCorporateAction(CanonicalEconomicEvent("INE1", "SPLIT", d_ex, 2, 1), 7, "NSE", "", verified=True)
    idx = build_ex_session_index([unver, no_id], {7: [d_ex]})
    assert idx == {}


# ---------------------------------------------------------------------------
# Attempt 1 Correction Regression Tests (Sections 2-9)
# ---------------------------------------------------------------------------


def test_corr_01_missing_source_name_or_record_id_still_triggers_ambiguity_quarantine():
    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE777A01011", "BONUS", d_ex, 1, 1, upstream_event_id=None)
    valid_rec = SourceCorporateAction(e, 7, "NSE_CA", "10", verified=True)
    missing_src_name = SourceCorporateAction(e, 7, "", "20", verified=True)
    missing_rec_id = SourceCorporateAction(e, 7, "NSE_ALT", "", verified=True)

    res1 = preflight_corporate_actions([valid_rec, missing_src_name], {7: [d_ex]})
    assert len(res1.accepted_actions) == 0
    assert len(res1.quarantined_decisions) == 2
    assert all(q.reason_code == "AMBIGUOUS_SAME_TERMS_NO_UPSTREAM_ID" for q in res1.quarantined_decisions)

    res2 = preflight_corporate_actions([missing_rec_id, valid_rec], {7: [d_ex]})
    assert len(res2.accepted_actions) == 0
    assert len(res2.quarantined_decisions) == 2
    assert all(q.reason_code == "AMBIGUOUS_SAME_TERMS_NO_UPSTREAM_ID" for q in res2.quarantined_decisions)


def test_corr_02_upstream_id_collision_conflicting_multiplier_quarantines_all():
    d_ex = date(2025, 5, 1)
    s1 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="NSE_EVT_100"),
        1, "NSE", "1", verified=True,
    )
    s2 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 2, 1, upstream_event_id="NSE_EVT_100"),
        1, "NSE", "2", verified=True,
    )
    res = preflight_corporate_actions([s1, s2], {1: [d_ex]})
    assert len(res.accepted_actions) == 0
    assert len(res.quarantined_decisions) == 2
    assert all(q.reason_code == "UPSTREAM_ID_COLLISION" for q in res.quarantined_decisions)
    assert d_ex not in res.applicable_index


def test_corr_03_upstream_id_collision_conflicting_instrument_or_date_quarantines_all():
    d1, d2 = date(2025, 5, 1), date(2025, 5, 2)
    s1 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "SPLIT", d1, 2, 1, upstream_event_id="NSE_EVT_200"),
        1, "NSE", "1", verified=True,
    )
    s2 = SourceCorporateAction(
        CanonicalEconomicEvent("INE222A01011", "SPLIT", d2, 2, 1, upstream_event_id="NSE_EVT_200"),
        2, "NSE", "2", verified=True,
    )
    res = preflight_corporate_actions([s1, s2], {1: [d1], 2: [d2]})
    assert len(res.accepted_actions) == 0
    assert len(res.quarantined_decisions) == 2
    assert all(q.reason_code == "UPSTREAM_ID_COLLISION" for q in res.quarantined_decisions)


def test_corr_04_source_record_id_collision_quarantines_all_order_independently():
    d1, d2 = date(2025, 5, 1), date(2025, 5, 2)
    s1 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d1, 1, 1),
        1, "NSE_CSV", "ROW_55", verified=True,
    )
    s2 = SourceCorporateAction(
        CanonicalEconomicEvent("INE111A01011", "BONUS", d2, 2, 1),
        1, "NSE_CSV", "ROW_55", verified=True,
    )
    r1 = preflight_corporate_actions([s1, s2], {1: [d1, d2]})
    r2 = preflight_corporate_actions([s2, s1], {1: [d1, d2]})
    for res in (r1, r2):
        assert len(res.accepted_actions) == 0
        assert len(res.quarantined_decisions) == 2
        assert all(q.reason_code == "SOURCE_RECORD_ID_COLLISION" for q in res.quarantined_decisions)


def test_corr_05_missing_bar_evidence_requires_instrument_id_on_both_evidence_and_record():
    from northstar.backtest.research_corporate_actions import validate_missing_bar_evidence

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    stub_resolver = type("R", (), {"resolve": lambda self, isin, trade_date=None: type("Hit", (), {"instrument_id": 553})()})()

    ev_missing_iid = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=None)
    rec_valid = MissingBarEvidenceRecord("REF1", 553, "INE509F01029", d_ex, d_next, "SUSPENSION", True)
    ok1, r1 = validate_missing_bar_evidence(
        ev_missing_iid, expected_instrument_id=553, expected_isin="INE509F01029",
        expected_ex_date=d_ex, instrument_tdates=[d_next],
        evidence_records={"REF1": rec_valid}, isin_resolver=stub_resolver,
    )
    assert ok1 is False and r1 == "MISSING_EVIDENCE_INSTRUMENT_ID"

    ev_valid = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    rec_missing_iid = MissingBarEvidenceRecord("REF1", None, "INE509F01029", d_ex, d_next, "SUSPENSION", True)
    ok2, r2 = validate_missing_bar_evidence(
        ev_valid, expected_instrument_id=553, expected_isin="INE509F01029",
        expected_ex_date=d_ex, instrument_tdates=[d_next],
        evidence_records={"REF1": rec_missing_iid}, isin_resolver=stub_resolver,
    )
    assert ok2 is False and r2 == "MISSING_RESOLVED_EVIDENCE_INSTRUMENT_ID"


def test_corr_06_resolved_record_source_reference_must_match_exactly():
    from northstar.backtest.research_corporate_actions import validate_missing_bar_evidence

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    stub_resolver = type("R", (), {"resolve": lambda self, isin, trade_date=None: type("Hit", (), {"instrument_id": 553})()})()
    ev = MissingBarEvidence("REF_REQ", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=553)

    rec_empty_ref = MissingBarEvidenceRecord("", 553, "INE509F01029", d_ex, d_next, "SUSPENSION", True)
    ok1, r1 = validate_missing_bar_evidence(
        ev, expected_instrument_id=553, expected_isin="INE509F01029",
        expected_ex_date=d_ex, instrument_tdates=[d_next],
        evidence_records={"REF_REQ": rec_empty_ref}, isin_resolver=stub_resolver,
    )
    assert ok1 is False and r1 == "MISSING_RESOLVED_SOURCE_REFERENCE"

    rec_wrong_ref = MissingBarEvidenceRecord("REF_OTHER", 553, "INE509F01029", d_ex, d_next, "SUSPENSION", True)
    ok2, r2 = validate_missing_bar_evidence(
        ev, expected_instrument_id=553, expected_isin="INE509F01029",
        expected_ex_date=d_ex, instrument_tdates=[d_next],
        evidence_records={"REF_REQ": rec_wrong_ref}, isin_resolver=stub_resolver,
    )
    assert ok2 is False and r2 == "EVIDENCE_SOURCE_REFERENCE_MISMATCH"


def test_corr_07_boolean_alone_cannot_prove_isin_continuity_without_resolver():
    from northstar.backtest.research_corporate_actions import validate_missing_bar_evidence

    d_ex = date(2024, 4, 4)
    d_next = date(2024, 4, 8)
    ev = MissingBarEvidence("REF1", True, "SUSPENSION", d_next, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    rec = MissingBarEvidenceRecord("REF1", 553, "INE509F01029", d_ex, d_next, "SUSPENSION", True)
    ok, reason = validate_missing_bar_evidence(
        ev, expected_instrument_id=553, expected_isin="INE509F01029",
        expected_ex_date=d_ex, instrument_tdates=[d_next],
        evidence_records={"REF1": rec}, isin_resolver=None,
    )
    assert ok is False
    assert reason == "ISIN_CONTINUITY_EVIDENCE_UNAVAILABLE"


def test_corr_08_direct_application_without_valid_preflight_fails_closed():
    d_ex = date(2025, 4, 1)
    d_next = date(2025, 4, 2)
    e = CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="U1")
    act = SourceCorporateAction(e, 7, "NSE", "1", verified=True)
    unver = SourceCorporateAction(e, 7, "NSE", "2", verified=False)
    amb1 = SourceCorporateAction(CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1), 7, "SRC_A", "1", verified=True)
    amb2 = SourceCorporateAction(CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1), 7, "SRC_B", "2", verified=True)
    ev_bad = MissingBarEvidence("UNRESOLVED.csv", True, "SUSPENSION", d_next, "OK", isin="INE111A01011", ex_date=d_ex, instrument_id=7)
    miss_act = SourceCorporateAction(e, 7, "NSE", "3", verified=True, missing_bar_evidence=ev_bad)

    for actions, pf in [
        ([act], None),
        ([unver], preflight_corporate_actions([unver], {7: [d_ex]})),
        ([amb1, amb2], preflight_corporate_actions([amb1, amb2], {7: [d_ex]})),
        ([miss_act], None),
        ([miss_act], preflight_corporate_actions([miss_act], {7: [d_next]})),
    ]:
        applied = set()
        frac_in = FractionalEntitlement(7, 0.25, 25.0, date(2025, 1, 1))
        nw, nf, nep, nsp, nec, m, audits = apply_ex_date_to_position(
            instrument_id=7, whole_qty=10, frac_entitlement=frac_in,
            entry_price=100.0, stop_price=80.0, entry_cost=10.0,
            actions_for_day=actions, ex_session_date=d_ex, applied_keys=applied,
            preflight_result=pf,
        )
        assert nw == 10 and nf == frac_in and nep == pytest.approx(100.0) and nsp == pytest.approx(80.0) and nec == pytest.approx(10.0)
        assert m == pytest.approx(1.0)
        assert applied == set()
        assert len(audits) == len(actions)
        assert all(a.status == "QUARANTINED" for a in audits)


def test_corr_09_direct_application_with_valid_preflight_succeeds():
    d_ex = date(2025, 4, 1)
    e = CanonicalEconomicEvent("INE111A01011", "BONUS", d_ex, 1, 1, upstream_event_id="U1")
    act = SourceCorporateAction(e, 7, "NSE", "1", verified=True)
    pf = preflight_corporate_actions([act], {7: [d_ex]})
    applied = set()
    nw, nf, nep, nsp, nec, m, audits = apply_ex_date_to_position(
        instrument_id=7, whole_qty=10, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=10.0,
        actions_for_day=pf.applicable_index[d_ex][7], ex_session_date=d_ex, applied_keys=applied,
        preflight_result=pf,
    )
    assert nw == 20 and m == pytest.approx(2.0) and len(applied) == 1
    assert len(audits) == 1 and audits[0].status == "APPLIED"


# Additional independent regressions for the final acceptance review.

def test_final_preflight_index_is_deeply_immutable_and_factory_issued():
    from dataclasses import replace
    from northstar.backtest.research_corporate_actions import is_trusted_preflight_result

    d = date(2025, 6, 16)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 2, 1, upstream_event_id="IMMUTABLE_1"),
        291, "NSE", "ROW_1", verified=True,
    )
    pf = preflight_corporate_actions([act], {291: [d]})
    assert is_trusted_preflight_result(pf)
    with pytest.raises(TypeError):
        pf.applicable_index[d] = {}
    with pytest.raises(TypeError):
        pf.applicable_index[d][291] = ()
    assert isinstance(pf.applicable_index[d][291], tuple)
    forged = replace(pf, accepted_actions=())
    assert not is_trusted_preflight_result(forged)


def test_final_upstream_identity_collision_across_sources_quarantines_all():
    d = date(2025, 6, 16)
    a = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 2, 1, upstream_event_id="GLOBAL_UP_1"),
        291, "NSE_PRIMARY", "1", verified=True,
    )
    b = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 3, 1, upstream_event_id="GLOBAL_UP_1"),
        291, "NSE_MIRROR", "2", verified=True,
    )
    pf = preflight_corporate_actions([a, b], {291: [d]})
    assert not pf.accepted_actions
    assert len(pf.quarantined_decisions) == 2
    assert all(q.reason_code == "UPSTREAM_ID_COLLISION" for q in pf.quarantined_decisions)


def test_final_mixed_upstream_and_missing_upstream_identity_quarantines_missing_id():
    d = date(2025, 6, 16)
    with_id = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 2, 1, upstream_event_id="UP_2"),
        291, "NSE_PRIMARY", "1", verified=True,
    )
    without_id = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 2, 1),
        291, "NSE_MIRROR", "2", verified=True,
    )
    pf = preflight_corporate_actions([with_id, without_id], {291: [d]})
    assert pf.accepted_actions == (with_id,)
    assert len(pf.quarantined_decisions) == 1
    assert pf.quarantined_decisions[0].reason_code == "AMBIGUOUS_MIXED_UPSTREAM_IDENTITY"


def test_final_missing_bar_evidence_must_reference_earliest_subsequent_session():
    from northstar.backtest.research_corporate_actions import validate_missing_bar_evidence

    d_ex = date(2024, 4, 4)
    d_first = date(2024, 4, 8)
    d_later = date(2024, 4, 9)
    resolver = type("R", (), {"resolve": lambda self, isin, trade_date=None: type("Hit", (), {"instrument_id": 553})()})()
    ev = MissingBarEvidence("REF_FIRST", True, "SUSPENSION", d_later, "OK", isin="INE509F01029", ex_date=d_ex, instrument_id=553)
    rec = MissingBarEvidenceRecord("REF_FIRST", 553, "INE509F01029", d_ex, d_later, "SUSPENSION", True)
    ok, reason = validate_missing_bar_evidence(
        ev, expected_instrument_id=553, expected_isin="INE509F01029",
        expected_ex_date=d_ex, instrument_tdates=[d_first, d_later],
        evidence_records={"REF_FIRST": rec}, isin_resolver=resolver,
    )
    assert not ok
    assert reason == "EVIDENCE_NOT_FIRST_SUBSEQUENT_TRADING_SESSION"


def test_final_malformed_action_is_quarantined_without_audit_crash():
    d = date(2025, 6, 16)
    malformed = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 0, 1, upstream_event_id="BAD_RATIO"),
        291, "NSE", "BAD_1", verified=True,
    )
    nw, nf, ep, sp, ec, mult, audits = apply_ex_date_to_position(
        instrument_id=291, whole_qty=10, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=10.0,
        actions_for_day=[malformed], ex_session_date=d, applied_keys=set(),
    )
    assert nw == 10 and nf is None
    assert ep == pytest.approx(100.0) and sp == pytest.approx(80.0)
    assert ec == pytest.approx(10.0) and mult == pytest.approx(1.0)
    assert len(audits) == 1 and audits[0].status == "QUARANTINED"


def test_final_tiny_fractional_entitlement_is_not_rounded_away():
    d = date(2025, 6, 16)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "BONUS", d, 1, 10**12, upstream_event_id="TINY_FRAC"),
        291, "NSE", "ROW_TINY", verified=True,
    )
    pf = preflight_corporate_actions([act], {291: [d]})
    nw, nf, *_ = apply_ex_date_to_position(
        instrument_id=291, whole_qty=0,
        frac_entitlement=FractionalEntitlement(291, 1e-12, 0.01, date(2025, 1, 1)),
        entry_price=100.0, stop_price=80.0, entry_cost=0.0,
        actions_for_day=pf.applicable_index[d][291], ex_session_date=d,
        applied_keys=set(), preflight_result=pf,
    )
    assert nw == 0
    assert nf is not None and nf.fractional_qty > 1e-12


def test_final_zero_position_does_not_consume_action_or_emit_applied_audit():
    d = date(2025, 6, 16)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 2, 1, upstream_event_id="ZERO_POS"),
        291, "NSE", "ROW_ZERO", verified=True,
    )
    pf = preflight_corporate_actions([act], {291: [d]})
    applied = set()
    result = apply_ex_date_to_position(
        instrument_id=291, whole_qty=0, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=0.0,
        actions_for_day=pf.applicable_index[d][291], ex_session_date=d,
        applied_keys=applied, preflight_result=pf,
    )
    assert result[0] == 0 and result[5] == pytest.approx(1.0)
    assert applied == set()
    assert result[6] == []


def test_final_mixed_preflight_batch_is_atomic():
    d = date(2025, 6, 16)
    accepted = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "SPLIT", d, 2, 1, upstream_event_id="ATOMIC_OK"),
        291, "NSE", "ROW_OK", verified=True,
    )
    rejected = SourceCorporateAction(
        CanonicalEconomicEvent("INE296A01024", "BONUS", d, 1, 1, upstream_event_id="ATOMIC_BAD"),
        291, "NSE", "ROW_BAD", verified=False,
    )
    pf = preflight_corporate_actions([accepted, rejected], {291: [d]})
    applied = set()
    result = apply_ex_date_to_position(
        instrument_id=291, whole_qty=10, frac_entitlement=None,
        entry_price=100.0, stop_price=80.0, entry_cost=10.0,
        actions_for_day=[accepted, rejected], ex_session_date=d,
        applied_keys=applied, preflight_result=pf,
    )
    assert result[0] == 10 and result[5] == pytest.approx(1.0)
    assert applied == set()
    assert len(result[6]) == 2
    assert all(a.status == "QUARANTINED" for a in result[6])


def test_accounting_engine_uses_preflight_and_preserves_fractional_basis_sequentially():
    from northstar.backtest.research_portfolio_accounting import ResearchPortfolioAccounting

    d1 = date(2025, 6, 16)
    actions = [
        SourceCorporateAction(
            CanonicalEconomicEvent("INE1", "SPLIT", d1, 2, 1, upstream_event_id="ACCT_SPLIT"),
            1, "NSE", "S1", verified=True,
        ),
        SourceCorporateAction(
            CanonicalEconomicEvent("INE1", "BONUS", d1, 1, 1, upstream_event_id="ACCT_BONUS"),
            1, "NSE", "B1", verified=True,
        ),
    ]
    pf = preflight_corporate_actions(actions, {1: [d1]})
    acct = ResearchPortfolioAccounting(10_000.0)
    acct.execute_buy(1, "S1", 1, 100.0, 10.0, date(2025, 1, 2), stop_price=80.0)
    basis_before = acct.positions[1].whole_cost_basis + acct.positions[1].fractional_cost_basis

    multiplier = acct.apply_corporate_actions(1, pf.applicable_index[d1][1], d1, preflight_result=pf)
    pos = acct.positions[1]
    assert multiplier == pytest.approx(4.0)
    assert pos.whole_qty == 4
    assert pos.fractional_qty == 0
    assert pos.average_entry_price == pytest.approx(25.0)
    assert pos.stop_price == pytest.approx(20.0)
    assert pos.whole_cost_basis + pos.fractional_cost_basis == pytest.approx(basis_before)
    assert [a.whole_qty_before for a in acct.ca_audits] == [1, 2]
    assert [a.whole_qty_after for a in acct.ca_audits] == [2, 4]
    assert [a.combined_multiplier for a in acct.ca_audits] == pytest.approx([2.0, 4.0])


def test_accounting_engine_quarantines_forged_preflight_and_does_not_mutate():
    from dataclasses import replace
    from northstar.backtest.research_portfolio_accounting import ResearchPortfolioAccounting

    d = date(2025, 6, 16)
    act = SourceCorporateAction(
        CanonicalEconomicEvent("INE1", "SPLIT", d, 2, 1, upstream_event_id="FORGE_1"),
        1, "NSE", "1", verified=True,
    )
    pf = preflight_corporate_actions([act], {1: [d]})
    forged = replace(pf)
    acct = ResearchPortfolioAccounting(10_000.0)
    acct.execute_buy(1, "S1", 10, 100.0, 10.0, date(2025, 1, 2), stop_price=80.0)
    m = acct.apply_corporate_actions(1, [act], d, preflight_result=forged)
    assert m == pytest.approx(1.0)
    assert acct.positions[1].whole_qty == 10
    assert not acct.applied_event_ids
    assert len(acct.ca_audits) == 1
    assert acct.ca_audits[0].status == "QUARANTINED"


def test_accounting_engine_refuses_open_equity_when_marks_are_stale():
    from northstar.backtest.research_portfolio_accounting import (
        ResearchPortfolioAccounting,
        UnresolvedOpenEquityError,
    )

    d1, d2 = date(2025, 1, 2), date(2025, 1, 12)
    acct = ResearchPortfolioAccounting(10_000.0, max_mark_age_sessions=2)
    acct.execute_buy(1, "S1", 10, 100.0, 10.0, d1)
    bar = type("Bar", (), {"close": 100.0, "symbol": "S1"})()
    acct.update_marks({1: bar}, d1, 0)
    acct.update_marks({}, d2, 3)
    with pytest.raises(UnresolvedOpenEquityError):
        acct.estimate_open_equity({}, d2)
    valuation = acct.mark_to_market({}, d2)
    assert valuation.unresolved_holding_count == 1
    assert valuation.total_nav is None
    assert not valuation.fully_reconciled
    _, disclosures = acct.build_terminal_valuation(d2, 3)
    assert disclosures[0].liquidity_status == "UNKNOWN_MARK_UNRESOLVED"
    assert disclosures[0].mark_price is None and disclosures[0].nav_value is None
