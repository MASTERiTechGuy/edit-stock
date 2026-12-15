"""Shared, authoritative Decimal-precision portfolio accounting for research adapters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_FLOOR
from fractions import Fraction
from typing import Mapping, Sequence

from northstar.backtest.research_corporate_actions import (
    CorporateActionAuditRecord,
    CorporateActionPreflightResult,
    FractionalDividendAuditRecord,
    FractionalEntitlement,
    SourceCorporateAction,
    TerminalHoldingDisclosure,
    resolve_corporate_action_identity,
    is_trusted_preflight_result,
)
from northstar.backtest.research_ledger import (
    ClosedTradeRecord,
    build_closed_trade_record,
)

class UnresolvedOpenEquityError(RuntimeError):
    """Raised when open-equity sizing would omit a holding with no acceptable mark."""


def _d(val: float | int | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


@dataclass
class ResearchPosition:
    """Typed portfolio position supporting whole and fractional shares with Decimal basis."""

    instrument_id: int
    symbol: str
    whole_qty: int
    fractional_qty: Decimal
    average_entry_price: Decimal
    whole_cost_basis: Decimal
    fractional_cost_basis: Decimal
    entry_date: date
    stop_price: Decimal | None = None
    peak_price: Decimal | None = None
    reference_price: Decimal | None = None
    bars_held: int = 1


@dataclass(frozen=True)
class PortfolioValuation:
    """Point-in-time or terminal portfolio valuation separating known NAV from unresolved holdings."""

    valuation_date: date
    cash: Decimal
    marked_whole_value: Decimal
    marked_fractional_value: Decimal
    known_nav: Decimal
    unresolved_instrument_ids: tuple[int, ...]
    unresolved_cost_basis: Decimal
    unresolved_holding_count: int
    fully_reconciled: bool
    total_nav: Decimal | None


@dataclass(frozen=True)
class AccountingAudit:
    """Per-event accounting audit entry."""

    instrument_id: int
    event_type: str
    event_date: date
    quantity_before: Decimal
    quantity_after: Decimal
    basis_before: Decimal
    basis_after: Decimal
    cash_delta: Decimal
    status: str
    reason: str | None = None


class ResearchPortfolioAccounting:
    """Authoritative Decimal-precision portfolio accounting engine for research adapters."""

    MAX_ACCEPTABLE_MARK_AGE_SESSIONS = 5

    def __init__(self, initial_capital: float | Decimal, *, max_mark_age_sessions: int = 5) -> None:
        self.initial_capital: Decimal = _d(initial_capital)
        self.cash: Decimal = _d(initial_capital)
        self.max_mark_age_sessions: int = max_mark_age_sessions
        self.current_td_idx: int = 0
        self.positions: dict[int, ResearchPosition] = {}
        self.applied_event_ids: set[str] = set()
        self.seen_terms_without_upstream: dict[tuple[str, str, date, int, int], str] = {}
        self.applied_dividend_keys: set[tuple[int, date]] = set()

        self.last_valid_marks: dict[int, tuple[Decimal, date, int]] = {}
        self.symbols: dict[int, str] = {}

        self.total_costs: Decimal = Decimal("0")
        self.total_dividends: Decimal = Decimal("0")
        self.buy_cash_outflow: Decimal = Decimal("0")
        self.sell_cash_inflow: Decimal = Decimal("0")
        self.realized_pnl: Decimal = Decimal("0")

        self.closed_trades: list[ClosedTradeRecord] = []
        self.ca_audits: list[CorporateActionAuditRecord] = []
        self.frac_div_audits: list[FractionalDividendAuditRecord] = []
        self.accounting_audits: list[AccountingAudit] = []

    def update_marks(self, bars: Mapping[int, object], trade_date: date, td_idx: int) -> None:
        self.current_td_idx = td_idx
        for iid, bar in bars.items():
            close = _d(getattr(bar, "close"))
            if close.is_finite() and close > 0:
                self.last_valid_marks[iid] = (close, trade_date, td_idx)
                self.symbols[iid] = getattr(bar, "symbol")

    def estimate_open_equity(self, bars: Mapping[int, object], valuation_date: date) -> Decimal:
        """Authoritative pre-trade equity at OPEN including whole + fractional shares (no entry_price fallback)."""
        marked_whole = Decimal("0")
        marked_frac = Decimal("0")
        unresolved: list[int] = []
        for iid, pos in self.positions.items():
            if iid in bars:
                p = _d(getattr(bars[iid], "open"))
                if not p.is_finite() or p <= 0:
                    unresolved.append(iid)
                    continue
                marked_whole += Decimal(pos.whole_qty) * p
                marked_frac += pos.fractional_qty * p
            elif iid in self.last_valid_marks:
                mp, _, midx = self.last_valid_marks[iid]
                if (self.current_td_idx - midx) <= self.max_mark_age_sessions and mp.is_finite() and mp > 0:
                    marked_whole += Decimal(pos.whole_qty) * mp
                    marked_frac += pos.fractional_qty * mp
                else:
                    unresolved.append(iid)
            else:
                unresolved.append(iid)
        if unresolved:
            raise UnresolvedOpenEquityError(
                f"Cannot size new orders on {valuation_date.isoformat()}: "
                f"unresolved or stale marks for instrument IDs {sorted(unresolved)}"
            )
        return self.cash + marked_whole + marked_frac

    def apply_corporate_actions(
        self,
        instrument_id: int,
        actions: Sequence[SourceCorporateAction],
        session_date: date,
        *,
        preflight_result: CorporateActionPreflightResult | None = None,
    ) -> float:
        """Apply only actions authorized by the immutable complete-batch preflight."""
        if not actions:
            return 1.0
        pos = self.positions.get(instrument_id)
        if pos is None or (pos.whole_qty <= 0 and pos.fractional_qty <= 0):
            # A position acquired after the ex-date must not inherit a prior event.
            return 1.0

        if not is_trusted_preflight_result(preflight_result):
            for act in actions:
                self._record_ca_quarantine(pos, act, session_date, "MISSING_OR_UNTRUSTED_PREFLIGHT_RESULT")
            return 1.0

        allowed = set(preflight_result.applicable_index.get(session_date, {}).get(instrument_id, ()))
        accepted = set(preflight_result.accepted_actions)
        if any(act not in allowed or act not in accepted for act in actions):
            for act in actions:
                self._record_ca_quarantine(pos, act, session_date, "ACTION_NOT_IN_ACCEPTED_PREFLIGHT")
            return 1.0

        # Preflight has already deduplicated identities and quarantined ambiguous records.
        combined_frac = Fraction(1, 1)
        pending: list[tuple[SourceCorporateAction, str, Fraction]] = []
        staged_identity_keys: set[str] = set()
        for act in actions:
            ident = resolve_corporate_action_identity(act)
            if not ident.is_unambiguous or ident.identity_key is None or not act.verified:
                self._record_ca_quarantine(pos, act, session_date, "ACTION_NOT_ACCEPTED")
                return 1.0
            if ident.identity_key in self.applied_event_ids or ident.identity_key in staged_identity_keys:
                continue
            staged_identity_keys.add(ident.identity_key)
            m_frac = act.economic_event.exact_multiplier
            pending.append((act, ident.identity_key, m_frac))
            combined_frac *= m_frac

        if not pending:
            return 1.0

        # Stage sequential transformations and audit snapshots first. No position
        # or idempotency state is mutated until the complete batch is calculated.
        step_whole = pos.whole_qty
        step_frac = pos.fractional_qty
        step_whole_basis = pos.whole_cost_basis
        step_frac_basis = pos.fractional_cost_basis
        step_entry = pos.average_entry_price
        step_stop = pos.stop_price
        step_peak = pos.peak_price
        step_reference = pos.reference_price
        staged_audits: list[CorporateActionAuditRecord] = []
        cumulative = Fraction(1, 1)

        for act, identity_key, event_multiplier in pending:
            m_dec = Decimal(event_multiplier.numerator) / Decimal(event_multiplier.denominator)
            old_qty = Decimal(step_whole) + step_frac
            old_basis = step_whole_basis + step_frac_basis
            new_qty = old_qty * m_dec
            new_whole = int(new_qty.to_integral_value(rounding=ROUND_FLOOR))
            new_frac = new_qty - Decimal(new_whole)
            if new_qty > 0:
                per_share_basis = old_basis / new_qty
                new_whole_basis = Decimal(new_whole) * per_share_basis
                new_frac_basis = new_frac * per_share_basis
            else:
                new_whole_basis = Decimal("0")
                new_frac_basis = Decimal("0")

            w_before, f_before = step_whole, step_frac
            b_before = old_basis
            step_whole, step_frac = new_whole, new_frac
            step_whole_basis, step_frac_basis = new_whole_basis, new_frac_basis
            step_entry = step_entry / m_dec
            if step_stop is not None:
                step_stop = step_stop / m_dec
            if step_peak is not None:
                step_peak = step_peak / m_dec
            if step_reference is not None:
                step_reference = step_reference / m_dec
            cumulative *= event_multiplier

            ev = act.economic_event
            provenance = f"{act.source_name}:{act.source_record_id}" if act.source_record_id else act.source_name
            staged_audits.append(
                CorporateActionAuditRecord(
                    canonical_key=ev.canonical_key,
                    instrument_id=instrument_id,
                    isin=ev.normalized_isin,
                    ex_date=ev.ex_date,
                    ex_session_date=session_date,
                    applied_multiplier=float(event_multiplier),
                    combined_multiplier=float(cumulative),
                    whole_qty_before=w_before,
                    whole_qty_after=step_whole,
                    frac_qty_before=float(f_before),
                    frac_qty_after=float(step_frac),
                    basis_before=float(b_before),
                    basis_after=float(step_whole_basis + step_frac_basis),
                    source_provenance=(provenance,),
                    status="APPLIED",
                    reason="OK",
                )
            )

        pos.whole_qty = step_whole
        pos.fractional_qty = step_frac
        pos.whole_cost_basis = step_whole_basis
        pos.fractional_cost_basis = step_frac_basis
        pos.average_entry_price = step_entry
        pos.stop_price = step_stop
        pos.peak_price = step_peak
        pos.reference_price = step_reference
        self.applied_event_ids.update(identity_key for _, identity_key, _ in pending)
        self.ca_audits.extend(staged_audits)
        return float(combined_frac)

    def _record_ca_quarantine(
        self, pos: ResearchPosition, act: SourceCorporateAction, session_date: date, reason: str
    ) -> None:
        ev = act.economic_event
        try:
            key = ev.canonical_key
            multiplier = float(ev.exact_multiplier)
        except (TypeError, ValueError, ZeroDivisionError):
            key = (
                str(getattr(ev, "isin", "")).strip().upper(),
                str(getattr(ev, "action_type", "")).strip().upper(),
                getattr(ev, "ex_date", session_date),
                int(getattr(ev, "ratio_num", 0) or 0),
                int(getattr(ev, "ratio_den", 0) or 0),
                str(getattr(ev, "upstream_event_id", "") or "").strip(),
            )
            multiplier = 1.0
        self.ca_audits.append(
            CorporateActionAuditRecord(
                canonical_key=key,
                instrument_id=pos.instrument_id,
                isin=str(getattr(ev, "isin", "")).strip().upper(),
                ex_date=getattr(ev, "ex_date", session_date),
                ex_session_date=session_date,
                applied_multiplier=multiplier,
                combined_multiplier=1.0,
                whole_qty_before=pos.whole_qty,
                whole_qty_after=pos.whole_qty,
                frac_qty_before=float(pos.fractional_qty),
                frac_qty_after=float(pos.fractional_qty),
                basis_before=float(pos.whole_cost_basis + pos.fractional_cost_basis),
                basis_after=float(pos.whole_cost_basis + pos.fractional_cost_basis),
                source_provenance=(f"{act.source_name}:{act.source_record_id}",),
                status="QUARANTINED",
                reason=reason,
            )
        )

    def _record_ca_audit(
        self, pos: ResearchPosition, act: SourceCorporateAction, session_date: date,
        ev_m: float, comb_m: float, status: str, reason: str,
        w_before: int | None = None, f_before: float | None = None, b_before: float | None = None,
    ) -> None:
        ev = act.economic_event
        prov = f"{act.source_name}:{act.source_record_id}" if act.source_record_id else act.source_name
        wb = pos.whole_qty if w_before is None else w_before
        fb = float(pos.fractional_qty) if f_before is None else f_before
        bb = float(pos.whole_cost_basis + pos.fractional_cost_basis) if b_before is None else b_before
        self.ca_audits.append(
            CorporateActionAuditRecord(
                canonical_key=ev.canonical_key,
                instrument_id=pos.instrument_id,
                isin=ev.isin,
                ex_date=ev.ex_date,
                ex_session_date=session_date,
                applied_multiplier=ev_m,
                combined_multiplier=comb_m,
                whole_qty_before=wb,
                whole_qty_after=pos.whole_qty,
                frac_qty_before=fb,
                frac_qty_after=float(pos.fractional_qty),
                basis_before=bb,
                basis_after=float(pos.whole_cost_basis + pos.fractional_cost_basis),
                source_provenance=(prov,),
                status=status,
                reason=reason,
            )
        )

    def credit_dividends(
        self,
        instrument_id: int,
        dividend_per_share: float | Decimal,
        ex_date: date,
        fractional_policy: str = "UNRESOLVED",
    ) -> None:
        div_ps = _d(dividend_per_share)
        if div_ps <= 0:
            return
        key = (instrument_id, ex_date)
        if key in self.applied_dividend_keys:
            return
        pos = self.positions.get(instrument_id)
        if pos is None:
            return
        self.applied_dividend_keys.add(key)

        if pos.whole_qty > 0:
            whole_div = Decimal(pos.whole_qty) * div_ps
            self.cash += whole_div
            self.total_dividends += whole_div

        if pos.fractional_qty > 0:
            if fractional_policy == "ELIGIBLE":
                frac_div = pos.fractional_qty * div_ps
                self.cash += frac_div
                self.total_dividends += frac_div
                self.frac_div_audits.append(
                    FractionalDividendAuditRecord(instrument_id, ex_date, float(pos.fractional_qty), float(div_ps), float(frac_div), "ELIGIBLE_CREDITED", "ISSUER_CONFIRMED_ELIGIBLE")
                )
            elif fractional_policy == "INELIGIBLE":
                self.frac_div_audits.append(
                    FractionalDividendAuditRecord(instrument_id, ex_date, float(pos.fractional_qty), float(div_ps), 0.0, "INELIGIBLE_ZERO", "ISSUER_CONFIRMED_INELIGIBLE")
                )
            else:
                self.frac_div_audits.append(
                    FractionalDividendAuditRecord(instrument_id, ex_date, float(pos.fractional_qty), float(div_ps), None, "QUARANTINED_FRACTIONAL_DIVIDEND")
                )

    def execute_buy(
        self,
        instrument_id: int,
        symbol: str,
        quantity: int,
        fill_price: float | Decimal,
        costs: float | Decimal,
        trade_date: date,
        stop_price: float | Decimal | None = None,
    ) -> None:
        fp = _d(fill_price)
        c = _d(costs)
        gross = Decimal(quantity) * fp
        total_out = gross + c
        self.cash -= total_out
        self.buy_cash_outflow += total_out
        self.total_costs += c
        self.symbols[instrument_id] = symbol

        pos = self.positions.get(instrument_id)
        if pos is None:
            self.positions[instrument_id] = ResearchPosition(
                instrument_id=instrument_id,
                symbol=symbol,
                whole_qty=quantity,
                fractional_qty=Decimal("0"),
                average_entry_price=fp,
                whole_cost_basis=total_out,
                fractional_cost_basis=Decimal("0"),
                entry_date=trade_date,
                stop_price=_d(stop_price) if stop_price is not None else None,
            )
        else:
            new_w = pos.whole_qty + quantity
            pos.average_entry_price = ((Decimal(pos.whole_qty) * pos.average_entry_price) + gross) / Decimal(new_w)
            pos.whole_qty = new_w
            pos.whole_cost_basis += total_out
            if stop_price is not None:
                pos.stop_price = _d(stop_price)

    def execute_sell(
        self,
        instrument_id: int,
        quantity: int,
        fill_price: float | Decimal,
        costs: float | Decimal,
        dp_charge: float | Decimal,
        trade_date: date,
        exit_reason: str = "SIGNAL_EXIT",
        trigger_price: float | None = None,
        evaluated_price: float | None = None,
    ) -> None:
        pos = self.positions[instrument_id]
        assert 0 <= quantity <= pos.whole_qty
        if quantity == 0:
            return

        fp = _d(fill_price)
        c = _d(costs)
        dp = _d(dp_charge)
        gross = Decimal(quantity) * fp
        net_proceeds = gross - c - dp

        if quantity == pos.whole_qty:
            allocated_basis = pos.whole_cost_basis
        else:
            allocated_basis = (pos.whole_cost_basis * Decimal(quantity)) / Decimal(pos.whole_qty)

        realized = net_proceeds - allocated_basis
        self.realized_pnl += realized
        self.cash += net_proceeds
        self.sell_cash_inflow += net_proceeds
        self.total_costs += c + dp

        entry_cost_alloc = max(Decimal("0"), allocated_basis - (Decimal(quantity) * pos.average_entry_price))
        self.closed_trades.append(
            build_closed_trade_record(
                instrument_id=instrument_id,
                symbol=pos.symbol,
                sector="UNKNOWN",
                entry_date=pos.entry_date,
                exit_date=trade_date,
                quantity=quantity,
                entry_price=float(pos.average_entry_price),
                exit_price=float(fp),
                entry_cost=float(entry_cost_alloc),
                exit_cost=float(c),
                dp_charge=float(dp),
                exit_reason=exit_reason,
                trigger_price=trigger_price,
                evaluated_price=evaluated_price,
            )
        )

        pos.whole_qty -= quantity
        pos.whole_cost_basis -= allocated_basis
        if pos.whole_qty == 0 and pos.fractional_qty == 0:
            self.positions.pop(instrument_id)

    def mark_to_market(self, bars: Mapping[int, object], valuation_date: date) -> PortfolioValuation:
        marked_whole = Decimal("0")
        marked_frac = Decimal("0")
        unresolved_ids: list[int] = []
        unresolved_basis = Decimal("0")

        for iid, pos in sorted(self.positions.items()):
            if iid in bars and _d(getattr(bars[iid], "close")).is_finite() and _d(getattr(bars[iid], "close")) > 0:
                p = _d(getattr(bars[iid], "close"))
                marked_whole += Decimal(pos.whole_qty) * p
                marked_frac += pos.fractional_qty * p
            elif iid in self.last_valid_marks:
                p, _, midx = self.last_valid_marks[iid]
                if (self.current_td_idx - midx) <= self.max_mark_age_sessions:
                    marked_whole += Decimal(pos.whole_qty) * p
                    marked_frac += pos.fractional_qty * p
                else:
                    unresolved_ids.append(iid)
                    unresolved_basis += pos.whole_cost_basis + pos.fractional_cost_basis
            else:
                unresolved_ids.append(iid)
                unresolved_basis += pos.whole_cost_basis + pos.fractional_cost_basis

        known_nav = self.cash + marked_whole + marked_frac
        fully_reconciled = len(unresolved_ids) == 0
        return PortfolioValuation(
            valuation_date=valuation_date,
            cash=self.cash,
            marked_whole_value=marked_whole,
            marked_fractional_value=marked_frac,
            known_nav=known_nav,
            unresolved_instrument_ids=tuple(unresolved_ids),
            unresolved_cost_basis=unresolved_basis,
            unresolved_holding_count=len(unresolved_ids),
            fully_reconciled=fully_reconciled,
            total_nav=known_nav if fully_reconciled else None,
        )

    def build_terminal_valuation(self, valuation_date: date, final_td_idx: int) -> tuple[PortfolioValuation, tuple[TerminalHoldingDisclosure, ...]]:
        val = self.mark_to_market({}, valuation_date)
        disclosures: list[TerminalHoldingDisclosure] = []
        for iid, pos in sorted(self.positions.items()):
            alloc_basis = float(pos.whole_cost_basis + pos.fractional_cost_basis)
            mark_info = self.last_valid_marks.get(iid)
            if mark_info is not None:
                mp, md, midx = mark_info
                age = max(0, final_td_idx - midx)
                if age <= self.max_mark_age_sessions:
                    nv = float((Decimal(pos.whole_qty) + pos.fractional_qty) * mp)
                    liq = "LIQUID" if md == valuation_date else "STALE_MARK"
                    npct = (nv / float(val.known_nav) * 100.0) if val.known_nav > 0 else 0.0
                    disclosures.append(
                        TerminalHoldingDisclosure(
                            iid, pos.symbol, md, age, pos.whole_qty,
                            float(pos.fractional_qty), alloc_basis, float(mp), nv, npct, liq
                        )
                    )
                else:
                    disclosures.append(
                        TerminalHoldingDisclosure(
                            iid, pos.symbol, md, age, pos.whole_qty,
                            float(pos.fractional_qty), alloc_basis, None, None, None,
                            "UNKNOWN_MARK_UNRESOLVED"
                        )
                    )
            else:
                disclosures.append(
                    TerminalHoldingDisclosure(
                        iid, pos.symbol, None, final_td_idx + 1, pos.whole_qty,
                        float(pos.fractional_qty), alloc_basis, None, None, None,
                        "UNKNOWN_MARK_UNRESOLVED"
                    )
                )
        return val, tuple(disclosures)

    def reconcile(self, valuation: PortfolioValuation) -> bool:
        expected = valuation.cash + valuation.marked_whole_value + valuation.marked_fractional_value
        return valuation.known_nav == expected
