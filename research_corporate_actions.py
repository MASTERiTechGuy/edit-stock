"""Shared corporate-action position transformation and fractional-entitlement accounting."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
import math
from types import MappingProxyType
import weakref


SUPPORTED_ACTION_TYPES: frozenset[str] = frozenset({"BONUS", "SPLIT"})
SUPPORTED_MISSING_BAR_CAUSES: frozenset[str] = frozenset(
    {"SUSPENSION", "SYMBOL_TRANSITION", "PRE_LISTING", "INGESTION_GAP", "TRADING_HALT"}
)


@dataclass(frozen=True)
class CanonicalEconomicEvent:
    """Collision-resistant economic corporate-action identity independent of ex_session_date."""

    isin: str
    action_type: str  # "BONUS" or "SPLIT"
    ex_date: date
    ratio_num: int
    ratio_den: int
    upstream_event_id: str | None = None

    @property
    def normalized_isin(self) -> str:
        return self.isin.strip().upper()

    @property
    def normalized_action_type(self) -> str:
        return self.action_type.strip().upper()

    @property
    def exact_multiplier(self) -> Fraction:
        if self.ratio_num <= 0 or self.ratio_den <= 0:
            raise ValueError(f"Invalid corporate-action ratio: {self.ratio_num}:{self.ratio_den}")
        atype = self.normalized_action_type
        if atype == "BONUS":
            return Fraction(1, 1) + Fraction(self.ratio_num, self.ratio_den)
        if atype == "SPLIT":
            return Fraction(self.ratio_num, self.ratio_den)
        raise ValueError(f"Unsupported corporate-action type: {self.action_type!r}")

    @property
    def canonical_key(self) -> tuple[str, str, date, int, int, str]:
        m = self.exact_multiplier
        return (
            self.normalized_isin,
            self.normalized_action_type,
            self.ex_date,
            m.numerator,
            m.denominator,
            (self.upstream_event_id or "").strip(),
        )

    def economic_terms_key(self, instrument_id: int) -> tuple[int, str, str, date, int, int]:
        m = self.exact_multiplier
        return (
            instrument_id,
            self.normalized_isin,
            self.normalized_action_type,
            self.ex_date,
            m.numerator,
            m.denominator,
        )


@dataclass(frozen=True)
class CorporateActionIdentity:
    """Explicit identity classification for a corporate-action source record."""

    identity_type: str  # "UPSTREAM_ID", "SOURCE_RECORD", or "AMBIGUOUS"
    identity_key: str | None
    is_unambiguous: bool
    reason: str | None = None


def resolve_corporate_action_identity(action: "SourceCorporateAction") -> CorporateActionIdentity:
    """Resolve immutable economic event identity; quarantine if missing or ambiguous."""
    ev = action.economic_event
    m = ev.exact_multiplier
    upstream = (ev.upstream_event_id or "").strip()
    if upstream:
        return CorporateActionIdentity(
            identity_type="UPSTREAM_ID",
            identity_key=(
                f"UPSTREAM:{ev.normalized_isin}:{ev.normalized_action_type}:"
                f"{ev.ex_date.isoformat()}:{m.numerator}/{m.denominator}:{upstream}"
            ),
            is_unambiguous=True,
            reason=None,
        )
    src_name = action.source_name.strip()
    src_rec_id = action.source_record_id.strip()
    if src_name and src_rec_id:
        return CorporateActionIdentity(
            identity_type="SOURCE_RECORD",
            identity_key=(
                f"SRC:{ev.normalized_isin}:{ev.normalized_action_type}:"
                f"{ev.ex_date.isoformat()}:{m.numerator}/{m.denominator}:{src_name}:{src_rec_id}"
            ),
            is_unambiguous=True,
            reason=None,
        )
    return CorporateActionIdentity(
        identity_type="AMBIGUOUS",
        identity_key=None,
        is_unambiguous=False,
        reason="MISSING_UPSTREAM_AND_SOURCE_RECORD_IDENTITY",
    )


@dataclass(frozen=True)
class MissingBarEvidenceRecord:
    """Resolvable underlying evidence record for a missing ex-date trading bar."""

    source_reference: str
    instrument_id: int | None = None
    isin: str = ""
    ex_date: date | None = None
    first_subsequent_bar_date: date | None = None
    cause_classification: str = ""
    isin_continuity_verified: bool = False


@dataclass(frozen=True)
class MissingBarEvidence:
    """Structured instrument-level evidence required when an ex_date bar is missing."""

    source_reference: str
    isin_continuity_verified: bool
    cause_classification: str  # One of SUPPORTED_MISSING_BAR_CAUSES
    first_subsequent_bar_date: date | None = None
    rationale: str = ""
    isin: str = ""
    ex_date: date | None = None
    instrument_id: int | None = None

    def is_sufficient(
        self,
        *,
        expected_instrument_id: int | None = None,
        expected_isin: str | None = None,
        expected_ex_date: date | None = None,
        instrument_tdates: list[date] | None = None,
        evidence_records: Mapping[str, object] | None = None,
        evidence_resolver: Callable[[str], object | None] | None = None,
        isin_resolver: object | None = None,
    ) -> bool:
        ok, _ = validate_missing_bar_evidence(
            self,
            expected_instrument_id=expected_instrument_id,
            expected_isin=expected_isin,
            expected_ex_date=expected_ex_date,
            instrument_tdates=instrument_tdates,
            evidence_records=evidence_records,
            evidence_resolver=evidence_resolver,
            isin_resolver=isin_resolver,
        )
        return ok


def _extract_attr_or_key(obj: object, name: str) -> object | None:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def validate_missing_bar_evidence(
    evidence: MissingBarEvidence | None,
    *,
    expected_instrument_id: int | None = None,
    expected_isin: str | None = None,
    expected_ex_date: date | None = None,
    instrument_tdates: list[date] | None = None,
    evidence_records: Mapping[str, object] | None = None,
    evidence_resolver: Callable[[str], object | None] | None = None,
    isin_resolver: object | None = None,
) -> tuple[bool, str]:
    """Validate structured evidence and resolver-backed ISIN continuity.

    This is an in-memory consistency check, not cryptographic authentication or a
    substitute for a separately controlled evidence repository.
    """
    if evidence is None or not isinstance(evidence, MissingBarEvidence):
        return False, "MISSING_EVIDENCE_RECORD"

    ref = evidence.source_reference.strip()
    if not ref:
        return False, "MISSING_EVIDENCE_SOURCE_REFERENCE"

    if expected_instrument_id is None or expected_instrument_id <= 0:
        return False, "MISSING_EXPECTED_INSTRUMENT_ID"
    if evidence.instrument_id is None:
        return False, "MISSING_EVIDENCE_INSTRUMENT_ID"
    if evidence.instrument_id != expected_instrument_id:
        return False, "EVIDENCE_INSTRUMENT_MISMATCH"

    if expected_isin is None or not expected_isin.strip():
        return False, "MISSING_EXPECTED_ISIN"
    ev_isin = evidence.isin.strip().upper()
    if not ev_isin:
        return False, "MISSING_EVIDENCE_ISIN"
    if ev_isin != expected_isin.strip().upper():
        return False, "EVIDENCE_ISIN_MISMATCH"

    if expected_ex_date is None:
        return False, "MISSING_EXPECTED_EX_DATE"
    if evidence.ex_date is None:
        return False, "MISSING_EVIDENCE_EX_DATE"
    if evidence.ex_date != expected_ex_date:
        return False, "EVIDENCE_EX_DATE_MISMATCH"

    if evidence.first_subsequent_bar_date is None:
        return False, "MISSING_EVIDENCE_SUBSEQUENT_BAR_DATE"
    if evidence.first_subsequent_bar_date <= expected_ex_date:
        return False, "EVIDENCE_INVALID_DATE_ORDER"
    if instrument_tdates is None:
        return False, "EVIDENCE_TRADING_DATES_UNAVAILABLE"
    ordered_tdates = sorted(set(instrument_tdates))
    earliest_subsequent = next((d for d in ordered_tdates if d > expected_ex_date), None)
    if earliest_subsequent is None or evidence.first_subsequent_bar_date != earliest_subsequent:
        return False, "EVIDENCE_NOT_FIRST_SUBSEQUENT_TRADING_SESSION"

    cause = evidence.cause_classification.strip().upper()
    if cause not in SUPPORTED_MISSING_BAR_CAUSES:
        return False, "EVIDENCE_UNSUPPORTED_CAUSE"

    if evidence.isin_continuity_verified is not True:
        return False, "EVIDENCE_ISIN_CONTINUITY_NOT_VERIFIED"

    # Source-reference resolution: require an explicit resolver or evidence_records store.
    if evidence_resolver is None and evidence_records is None:
        return False, "MISSING_BAR_EVIDENCE_RESOLVER_UNAVAILABLE"

    resolved: object | None = None
    try:
        if evidence_resolver is not None:
            resolved = evidence_resolver(ref)
        elif evidence_records is not None:
            resolved = evidence_records.get(ref)
    except Exception:
        return False, "EVIDENCE_RESOLVER_FAILED"

    if resolved is None:
        return False, "UNRESOLVABLE_SOURCE_REFERENCE"

    res_ref = _extract_attr_or_key(resolved, "source_reference")
    if not isinstance(res_ref, str) or not res_ref.strip():
        return False, "MISSING_RESOLVED_SOURCE_REFERENCE"
    if res_ref.strip() != ref:
        return False, "EVIDENCE_SOURCE_REFERENCE_MISMATCH"
    if not isinstance(resolved, MissingBarEvidenceRecord):
        return False, "EVIDENCE_RESOLVER_MUST_RETURN_RECORD"

    res_iid = _extract_attr_or_key(resolved, "instrument_id")
    if res_iid is None:
        return False, "MISSING_RESOLVED_EVIDENCE_INSTRUMENT_ID"
    if res_iid != expected_instrument_id:
        return False, "EVIDENCE_INSTRUMENT_MISMATCH"

    res_isin = _extract_attr_or_key(resolved, "isin")
    if not isinstance(res_isin, str) or not res_isin.strip():
        return False, "EVIDENCE_CONTENT_MISMATCH"
    if res_isin.strip().upper() != expected_isin.strip().upper():
        return False, "EVIDENCE_ISIN_MISMATCH"

    res_ex_date = _extract_attr_or_key(resolved, "ex_date")
    if res_ex_date != expected_ex_date:
        return False, "EVIDENCE_EX_DATE_MISMATCH"

    res_sub_date = _extract_attr_or_key(resolved, "first_subsequent_bar_date")
    if res_sub_date != evidence.first_subsequent_bar_date or res_sub_date != earliest_subsequent:
        return False, "EVIDENCE_CONTENT_MISMATCH"

    res_cause = _extract_attr_or_key(resolved, "cause_classification")
    if not isinstance(res_cause, str) or res_cause.strip().upper() != cause:
        return False, "EVIDENCE_CONTENT_MISMATCH"

    res_cont = _extract_attr_or_key(resolved, "isin_continuity_verified")
    if res_cont is not True:
        return False, "EVIDENCE_ISIN_CONTINUITY_NOT_VERIFIED"

    # Independent ISIN continuity verification: mirrored Boolean flags alone cannot prove continuity.
    resolve_fn = getattr(isin_resolver, "resolve", None)
    if not callable(resolve_fn):
        return False, "ISIN_CONTINUITY_EVIDENCE_UNAVAILABLE"

    continuity_dates = sorted({
        expected_ex_date,
        evidence.first_subsequent_bar_date,
        *(
            d for d in ordered_tdates
            if expected_ex_date <= d <= evidence.first_subsequent_bar_date
        ),
    })
    try:
        for continuity_date in continuity_dates:
            hit = resolve_fn(expected_isin.strip().upper(), trade_date=continuity_date)
            if getattr(hit, "instrument_id", None) != expected_instrument_id:
                return False, "ISIN_CONTINUITY_VERIFICATION_FAILED"
    except Exception:
        return False, "ISIN_CONTINUITY_VERIFICATION_FAILED"

    return True, "OK"


@dataclass(frozen=True)
class SourceCorporateAction:
    """Upstream source record linked to a CanonicalEconomicEvent (conservative default: unverified)."""

    economic_event: CanonicalEconomicEvent
    instrument_id: int
    source_name: str
    source_record_id: str = ""
    verified: bool = False
    verification_reason: str = ""
    missing_bar_evidence: MissingBarEvidence | None = None


@dataclass(frozen=True)
class CorporateActionPreflightDecision:
    """Per-record preflight decision and full audit metadata."""

    action: SourceCorporateAction
    identity: CorporateActionIdentity | None
    instrument_id: int
    ex_date: date
    ex_session_date: date | None
    normalized_terms: tuple[int, str, str, date, int, int] | None
    source_provenance: str
    upstream_event_id: str | None
    source_record_id: str
    verified: bool
    evidence_status: str
    decision: str  # "ACCEPTED" or "QUARANTINED"
    reason_code: str
    competing_source_provenances: tuple[str, ...] = ()


_PREFLIGHT_AUTHORITY = object()
_TRUSTED_PREFLIGHTS: dict[int, weakref.ReferenceType[object]] = {}


@dataclass(frozen=True)
class CorporateActionPreflightResult:
    """Immutable, factory-issued complete-batch preflight outcome."""

    accepted_actions: tuple[SourceCorporateAction, ...]
    quarantined_decisions: tuple[CorporateActionPreflightDecision, ...]
    all_decisions: tuple[CorporateActionPreflightDecision, ...]
    applicable_index: Mapping[date, Mapping[int, tuple[SourceCorporateAction, ...]]]
    ambiguous_groups: tuple[tuple[str, ...], ...]
    _authority: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        frozen_index = MappingProxyType({
            day: MappingProxyType({
                iid: tuple(actions) for iid, actions in by_iid.items()
            })
            for day, by_iid in self.applicable_index.items()
        })
        object.__setattr__(self, "applicable_index", frozen_index)
        object.__setattr__(self, "accepted_actions", tuple(self.accepted_actions))
        object.__setattr__(self, "quarantined_decisions", tuple(self.quarantined_decisions))
        object.__setattr__(self, "all_decisions", tuple(self.all_decisions))
        object.__setattr__(self, "ambiguous_groups", tuple(tuple(g) for g in self.ambiguous_groups))


@dataclass(frozen=True)
class FractionalEntitlement:
    """Non-tradable fractional share entitlement with proportionally allocated cost basis."""

    instrument_id: int
    fractional_qty: float
    allocated_cost_basis: float
    last_ex_date: date
    settlement_status: str = "UNSETTLED"


@dataclass(frozen=True)
class CorporateActionAuditRecord:
    """Per-event audit trail keeping ex_date separate from ex_session_date."""

    canonical_key: tuple[str, str, date, int, int, str]
    instrument_id: int
    isin: str
    ex_date: date
    ex_session_date: date
    applied_multiplier: float
    combined_multiplier: float
    whole_qty_before: int
    whole_qty_after: int
    frac_qty_before: float
    frac_qty_after: float
    basis_before: float
    basis_after: float
    source_provenance: tuple[str, ...]
    status: str  # "APPLIED" or "QUARANTINED"
    reason: str = "OK"


@dataclass(frozen=True)
class FractionalDividendAuditRecord:
    """Explicit audit record for dividend events affecting fractional entitlements."""

    instrument_id: int
    ex_date: date
    fractional_qty: float
    dividend_per_share: float
    entitlement_amount: float | None
    status: str  # "QUARANTINED_FRACTIONAL_DIVIDEND", "ELIGIBLE_CREDITED", "INELIGIBLE_ZERO"
    reason: str = "ISSUER_FRACTIONAL_DIVIDEND_TERMS_UNAVAILABLE"


@dataclass(frozen=True)
class TerminalHoldingDisclosure:
    """Disclosure for terminal whole-share and fractional holdings at evaluation end."""

    instrument_id: int
    symbol: str
    last_valid_mark_date: date | None
    mark_age_sessions: int
    unresolved_whole_qty: int
    fractional_qty: float
    allocated_cost_basis: float
    mark_price: float | None
    nav_value: float | None
    nav_pct: float | None
    liquidity_status: str  # "LIQUID", "STALE_MARK", or "UNKNOWN_MARK_UNRESOLVED"


def _source_provenance(act: SourceCorporateAction) -> str:
    src = act.source_name.strip()
    rec = act.source_record_id.strip()
    if src and rec:
        return f"{src}:{rec}"
    if src:
        return src
    if rec:
        return f":{rec}"
    return "UNKNOWN_SOURCE"


def _validate_basic_fields(act: SourceCorporateAction) -> str | None:
    if act.instrument_id <= 0:
        return "INVALID_INSTRUMENT_ID"
    ev = act.economic_event
    if not ev.isin.strip():
        return "MISSING_ISIN"
    if ev.normalized_action_type not in SUPPORTED_ACTION_TYPES:
        return "UNSUPPORTED_ACTION_TYPE"
    if ev.ratio_num <= 0 or ev.ratio_den <= 0:
        return "INVALID_RATIO"
    if not act.source_name.strip():
        return "MISSING_SOURCE_NAME"
    return None


def _action_type_rank(action_type: str) -> int:
    return 0 if action_type.strip().upper() == "SPLIT" else 1


def _sort_key_for_action(act: SourceCorporateAction) -> tuple:
    ev = act.economic_event
    return (
        act.instrument_id,
        ev.ex_date,
        ev.normalized_isin,
        _action_type_rank(ev.action_type),
        ev.normalized_action_type,
        ev.ratio_num,
        ev.ratio_den,
        (ev.upstream_event_id or "").strip(),
        act.source_name.strip(),
        act.source_record_id.strip(),
        act.verified,
    )


def _try_extract_economic_terms(
    act: SourceCorporateAction,
) -> tuple[tuple[int, str, str, date, int, int] | None, str | None]:
    """Extract normalized economic terms without requiring source identity fields."""
    if act.instrument_id <= 0:
        return None, "INVALID_INSTRUMENT_ID"
    ev = act.economic_event
    if not ev.isin.strip():
        return None, "MISSING_ISIN"
    if ev.normalized_action_type not in SUPPORTED_ACTION_TYPES:
        return None, "UNSUPPORTED_ACTION_TYPE"
    if ev.ratio_num <= 0 or ev.ratio_den <= 0:
        return None, "INVALID_RATIO"
    return ev.economic_terms_key(act.instrument_id), None


def preflight_corporate_actions(
    actions: Iterable[SourceCorporateAction],
    trading_dates_by_instrument: Mapping[int, list[date]],
    *,
    evidence_records: Mapping[str, object] | None = None,
    evidence_resolver: Callable[[str], object | None] | None = None,
    isin_resolver: object | None = None,
) -> CorporateActionPreflightResult:
    """Evaluate the complete corporate-action batch deterministically before any event is indexed."""
    raw_actions = sorted(list(actions), key=_sort_key_for_action)

    # Phase 1: extract economic terms (independent of source_name/source_record_id) and group for collisions
    prepared: list[
        tuple[
            SourceCorporateAction,
            tuple[int, str, str, date, int, int] | None,
            str | None,
            CorporateActionIdentity | None,
            str | None,
        ]
    ] = []
    terms_groups_no_upstream: dict[tuple[int, str, str, date, int, int], list[SourceCorporateAction]] = {}
    upstream_scope_groups: dict[str, list[tuple[SourceCorporateAction, tuple[int, str, str, date, int, int] | None]]] = {}
    source_record_groups: dict[tuple[str, str], list[tuple[SourceCorporateAction, tuple[int, str, str, date, int, int] | None]]] = {}
    all_terms_groups: dict[tuple[int, str, str, date, int, int], list[SourceCorporateAction]] = {}

    for act in raw_actions:
        terms, econ_err = _try_extract_economic_terms(act)
        ident = resolve_corporate_action_identity(act) if econ_err is None else None
        field_err = econ_err if econ_err is not None else _validate_basic_fields(act)
        prepared.append((act, terms, econ_err, ident, field_err))

        src_norm = act.source_name.strip().upper()
        rec_norm = act.source_record_id.strip()
        upstream = (act.economic_event.upstream_event_id or "").strip()

        if terms is not None:
            all_terms_groups.setdefault(terms, []).append(act)
            if not upstream:
                terms_groups_no_upstream.setdefault(terms, []).append(act)
        if upstream:
            upstream_scope_groups.setdefault(upstream, []).append((act, terms))
        if src_norm and rec_norm:
            source_record_groups.setdefault((src_norm, rec_norm), []).append((act, terms))

    # Phase 2: detect ambiguous same-terms groups, upstream ID collisions, and source-record ID collisions
    ambiguous_terms: dict[tuple[int, str, str, date, int, int], tuple[str, ...]] = {}
    for terms, grp in sorted(terms_groups_no_upstream.items(), key=lambda kv: kv[0]):
        source_sigs = {(a.source_name.strip(), a.source_record_id.strip()) for a in grp}
        has_missing_src = any(not a.source_name.strip() or not a.source_record_id.strip() for a in grp)
        if len(grp) > 1 and (len(source_sigs) > 1 or has_missing_src):
            ambiguous_terms[terms] = tuple(sorted(_source_provenance(a) for a in grp))
    # A source record without an upstream ID cannot safely be paired with an
    # otherwise identical event that has one: quarantine the no-ID records.
    mixed_upstream_terms: dict[tuple[int, str, str, date, int, int], tuple[str, ...]] = {}
    for terms, grp in all_terms_groups.items():
        if any((a.economic_event.upstream_event_id or "").strip() for a in grp) and any(
            not (a.economic_event.upstream_event_id or "").strip() for a in grp
        ):
            mixed_upstream_terms[terms] = tuple(sorted(_source_provenance(a) for a in grp))

    colliding_upstream_scopes: dict[str, tuple[str, ...]] = {}
    for scope_key, items in sorted(upstream_scope_groups.items(), key=lambda kv: kv[0]):
        distinct_outcomes = {
            t if t is not None else ("MALFORMED", a.instrument_id, a.economic_event.isin, a.economic_event.ex_date, a.economic_event.ratio_num, a.economic_event.ratio_den)
            for a, t in items
        }
        if len(distinct_outcomes) > 1:
            colliding_upstream_scopes[scope_key] = tuple(sorted(_source_provenance(a) for a, _ in items))

    colliding_source_records: dict[tuple[str, str], tuple[str, ...]] = {}
    for src_key, items in sorted(source_record_groups.items(), key=lambda kv: kv[0]):
        distinct_outcomes = {
            (t, (a.economic_event.upstream_event_id or "").strip())
            for a, t in items
        }
        if len(distinct_outcomes) > 1:
            colliding_source_records[src_key] = tuple(sorted(
                f"{_source_provenance(a)}:{t}:UPSTREAM={(a.economic_event.upstream_event_id or '').strip()}"
                for a, t in items
            ))

    # Phase 3: evaluate every record deterministically and deduplicate accepted identical identities
    all_decisions: list[CorporateActionPreflightDecision] = []
    quarantined_decisions: list[CorporateActionPreflightDecision] = []
    accepted_by_identity: dict[str, SourceCorporateAction] = {}
    accepted_actions: list[SourceCorporateAction] = []
    applicable_index: dict[date, dict[int, list[SourceCorporateAction]]] = {}

    for act, terms, econ_err, ident, field_err in prepared:
        ev = act.economic_event
        prov = _source_provenance(act)
        upstream = (ev.upstream_event_id or "").strip() or None
        src_rec = act.source_record_id.strip()
        src_norm = act.source_name.strip().upper()

        tdates = sorted(trading_dates_by_instrument.get(act.instrument_id, []))
        ex_sess = next((d for d in tdates if d >= ev.ex_date), None)

        # Check batch-level collisions & ambiguity BEFORE individual basic-field rejection
        if upstream is not None and upstream in colliding_upstream_scopes:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=act.verified,
                evidence_status="NOT_EVALUATED",
                decision="QUARANTINED",
                reason_code="UPSTREAM_ID_COLLISION",
                competing_source_provenances=colliding_upstream_scopes[upstream],
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        if src_norm and src_rec and (src_norm, src_rec) in colliding_source_records:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=act.verified,
                evidence_status="NOT_EVALUATED",
                decision="QUARANTINED",
                reason_code="SOURCE_RECORD_ID_COLLISION",
                competing_source_provenances=colliding_source_records[(src_norm, src_rec)],
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        if terms is not None and terms in mixed_upstream_terms and upstream is None:
            dec = CorporateActionPreflightDecision(
                action=act, identity=ident, instrument_id=act.instrument_id,
                ex_date=ev.ex_date, ex_session_date=ex_sess, normalized_terms=terms,
                source_provenance=prov, upstream_event_id=None, source_record_id=src_rec,
                verified=act.verified, evidence_status="NOT_EVALUATED",
                decision="QUARANTINED", reason_code="AMBIGUOUS_MIXED_UPSTREAM_IDENTITY",
                competing_source_provenances=mixed_upstream_terms[terms],
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        if terms is not None and terms in ambiguous_terms:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=act.verified,
                evidence_status="NOT_EVALUATED",
                decision="QUARANTINED",
                reason_code="AMBIGUOUS_SAME_TERMS_NO_UPSTREAM_ID",
                competing_source_provenances=ambiguous_terms[terms],
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        if field_err is not None:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=act.verified,
                evidence_status="NOT_EVALUATED",
                decision="QUARANTINED",
                reason_code=field_err,
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        assert ident is not None and terms is not None

        if not ident.is_unambiguous or ident.identity_key is None:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=act.verified,
                evidence_status="NOT_EVALUATED",
                decision="QUARANTINED",
                reason_code=ident.reason or "MISSING_UPSTREAM_AND_SOURCE_RECORD_IDENTITY",
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        if not act.verified:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=False,
                evidence_status="NOT_EVALUATED",
                decision="QUARANTINED",
                reason_code=act.verification_reason or "UNVERIFIED_ACTION",
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        if ex_sess is None:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=None,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=True,
                evidence_status="NO_TRADING_SESSIONS",
                decision="QUARANTINED",
                reason_code="NO_SUBSEQUENT_TRADING_SESSION",
            )
            all_decisions.append(dec)
            quarantined_decisions.append(dec)
            continue

        is_missing_ex_bar = ev.ex_date not in tdates
        ev_status = "NOT_REQUIRED"
        if is_missing_ex_bar:
            ok_ev, ev_reason = validate_missing_bar_evidence(
                act.missing_bar_evidence,
                expected_instrument_id=act.instrument_id,
                expected_isin=ev.normalized_isin,
                expected_ex_date=ev.ex_date,
                instrument_tdates=tdates,
                evidence_records=evidence_records,
                evidence_resolver=evidence_resolver,
                isin_resolver=isin_resolver,
            )
            if not ok_ev:
                dec = CorporateActionPreflightDecision(
                    action=act,
                    identity=ident,
                    instrument_id=act.instrument_id,
                    ex_date=ev.ex_date,
                    ex_session_date=ex_sess,
                    normalized_terms=terms,
                    source_provenance=prov,
                    upstream_event_id=upstream,
                    source_record_id=src_rec,
                    verified=True,
                    evidence_status=f"INVALID:{ev_reason}",
                    decision="QUARANTINED",
                    reason_code=ev_reason,
                )
                all_decisions.append(dec)
                quarantined_decisions.append(dec)
                continue
            ev_status = "VALID"

        if ident.identity_key in accepted_by_identity:
            dec = CorporateActionPreflightDecision(
                action=act,
                identity=ident,
                instrument_id=act.instrument_id,
                ex_date=ev.ex_date,
                ex_session_date=ex_sess,
                normalized_terms=terms,
                source_provenance=prov,
                upstream_event_id=upstream,
                source_record_id=src_rec,
                verified=True,
                evidence_status=ev_status,
                decision="ACCEPTED",
                reason_code="DUPLICATE_IDEMPOTENT_DEDUP",
            )
            all_decisions.append(dec)
            continue

        accepted_by_identity[ident.identity_key] = act
        accepted_actions.append(act)
        applicable_index.setdefault(ex_sess, {}).setdefault(act.instrument_id, []).append(act)
        dec = CorporateActionPreflightDecision(
            action=act,
            identity=ident,
            instrument_id=act.instrument_id,
            ex_date=ev.ex_date,
            ex_session_date=ex_sess,
            normalized_terms=terms,
            source_provenance=prov,
            upstream_event_id=upstream,
            source_record_id=src_rec,
            verified=True,
            evidence_status=ev_status,
            decision="ACCEPTED",
            reason_code="OK",
        )
        all_decisions.append(dec)

    result = CorporateActionPreflightResult(
        accepted_actions=tuple(accepted_actions),
        quarantined_decisions=tuple(quarantined_decisions),
        all_decisions=tuple(all_decisions),
        applicable_index=applicable_index,
        ambiguous_groups=tuple(ambiguous_terms.values()),
        _authority=_PREFLIGHT_AUTHORITY,
    )
    _TRUSTED_PREFLIGHTS[id(result)] = weakref.ref(
        result, lambda _ref, result_id=id(result): _TRUSTED_PREFLIGHTS.pop(result_id, None)
    )
    return result


def is_trusted_preflight_result(result: object) -> bool:
    """Return True only for immutable results issued by this module's preflight factory."""
    return (
        isinstance(result, CorporateActionPreflightResult)
        and result._authority is _PREFLIGHT_AUTHORITY
        and (trusted_ref := _TRUSTED_PREFLIGHTS.get(id(result))) is not None
        and trusted_ref() is result
    )


def build_ex_session_index(
    actions: Iterable[SourceCorporateAction],
    trading_dates_by_instrument: Mapping[int, list[date]],
    *,
    evidence_records: Mapping[str, object] | None = None,
    evidence_resolver: Callable[[str], object | None] | None = None,
    isin_resolver: object | None = None,
) -> Mapping[date, Mapping[int, tuple[SourceCorporateAction, ...]]]:
    """Build immutable deterministic ex-session index after complete-batch preflight."""
    return preflight_corporate_actions(
        actions,
        trading_dates_by_instrument,
        evidence_records=evidence_records,
        evidence_resolver=evidence_resolver,
        isin_resolver=isin_resolver,
    ).applicable_index


def apply_ex_date_to_position(
    *,
    instrument_id: int,
    whole_qty: int,
    frac_entitlement: FractionalEntitlement | None,
    entry_price: float,
    stop_price: float,
    entry_cost: float,
    actions_for_day: list[SourceCorporateAction],
    ex_session_date: date,
    applied_keys: set[tuple[str, str, date, int, int, str]],
    preflight_result: CorporateActionPreflightResult | None = None,
) -> tuple[
    int,
    FractionalEntitlement | None,
    float,
    float,
    float,
    float,
    list[CorporateActionAuditRecord],
]:
    """Apply preflight-accepted corporate actions sequentially; fail closed without valid preflight."""
    cur_whole = whole_qty
    cur_frac = frac_entitlement.fractional_qty if frac_entitlement else 0.0
    cur_frac_basis = frac_entitlement.allocated_cost_basis if frac_entitlement else 0.0
    cur_whole_basis = (cur_whole * entry_price) + entry_cost
    total_basis_before = cur_whole_basis + cur_frac_basis

    audits: list[CorporateActionAuditRecord] = []

    def _quarantine(act: SourceCorporateAction, reason: str, provenance: tuple[str, ...] | None = None) -> None:
        prov = provenance or (_source_provenance(act),)
        ev = act.economic_event
        try:
            safe_key = ev.canonical_key
            safe_multiplier = float(ev.exact_multiplier)
        except (TypeError, ValueError, ZeroDivisionError):
            safe_key = (
                str(getattr(ev, "isin", "")).strip().upper(),
                str(getattr(ev, "action_type", "")).strip().upper(),
                getattr(ev, "ex_date", ex_session_date),
                int(getattr(ev, "ratio_num", 0) or 0),
                int(getattr(ev, "ratio_den", 0) or 0),
                str(getattr(ev, "upstream_event_id", "") or "").strip(),
            )
            safe_multiplier = 1.0
        audits.append(
            CorporateActionAuditRecord(
                canonical_key=safe_key,
                instrument_id=instrument_id,
                isin=ev.normalized_isin,
                ex_date=ev.ex_date,
                ex_session_date=ex_session_date,
                applied_multiplier=safe_multiplier,
                combined_multiplier=1.0,
                whole_qty_before=cur_whole,
                whole_qty_after=cur_whole,
                frac_qty_before=cur_frac,
                frac_qty_after=cur_frac,
                basis_before=total_basis_before,
                basis_after=total_basis_before,
                source_provenance=prov,
                status="QUARANTINED",
                reason=reason,
            )
        )

    ordered_actions = sorted(actions_for_day, key=_sort_key_for_action)

    if (
        not is_trusted_preflight_result(preflight_result)
    ):
        for act in ordered_actions:
            _quarantine(act, "MISSING_OR_UNTRUSTED_PREFLIGHT_RESULT")
        return cur_whole, frac_entitlement, entry_price, stop_price, entry_cost, 1.0, audits

    if cur_whole <= 0 and cur_frac <= 0:
        return cur_whole, frac_entitlement, entry_price, stop_price, entry_cost, 1.0, audits

    allowed_for_session = preflight_result.applicable_index.get(ex_session_date, {}).get(instrument_id, ())
    accepted_set = set(preflight_result.accepted_actions)
    allowed_set = set(allowed_for_session)

    rejected_batch = any(act not in accepted_set or act not in allowed_set for act in ordered_actions)
    if rejected_batch:
        for act in ordered_actions:
            _quarantine(act, "ACTION_NOT_IN_ACCEPTED_PREFLIGHT")
        return cur_whole, frac_entitlement, entry_price, stop_price, entry_cost, 1.0, audits

    verified_candidates: list[SourceCorporateAction] = []
    for act in ordered_actions:
        key = act.economic_event.canonical_key
        if key not in applied_keys:
            verified_candidates.append(act)

    if not verified_candidates:
        return cur_whole, frac_entitlement, entry_price, stop_price, entry_cost, 1.0, audits

    unique_by_econ: dict[tuple[str, str, date, int, int, str], list[SourceCorporateAction]] = {}
    for a in verified_candidates:
        unique_by_econ.setdefault(a.economic_event.canonical_key, []).append(a)

    sorted_keys = sorted(
        unique_by_econ.keys(),
        key=lambda k: (k[2], k[0], _action_type_rank(k[1]), k[1], k[3], k[4], k[5]),
    )

    combined_frac = Fraction(1, 1)
    for key in sorted_keys:
        combined_frac *= unique_by_econ[key][0].economic_event.exact_multiplier
    combined_m = float(combined_frac)
    keys_to_apply: list[tuple[str, str, date, int, int, str]] = []

    step_whole = cur_whole
    step_frac = cur_frac
    step_entry = entry_price
    step_stop = stop_price
    step_basis = total_basis_before

    for key in sorted_keys:
        srcs = unique_by_econ[key]
        keys_to_apply.append(key)
        ev_m_frac = srcs[0].economic_event.exact_multiplier
        ev_m = float(ev_m_frac)
        prov = tuple(sorted(_source_provenance(s) for s in srcs))
        w_before, f_before, b_before = step_whole, step_frac, step_basis
        total_ent_exact = (Fraction(step_whole, 1) + Fraction(str(step_frac))) * ev_m_frac
        step_whole = total_ent_exact.numerator // total_ent_exact.denominator
        step_frac = float(total_ent_exact - step_whole)
        step_entry = step_entry / ev_m if (w_before > 0 or f_before > 0.0) else step_entry
        step_stop = step_stop / ev_m if (w_before > 0 or f_before > 0.0) else step_stop
        audits.append(
            CorporateActionAuditRecord(
                canonical_key=key,
                instrument_id=instrument_id,
                isin=srcs[0].economic_event.normalized_isin,
                ex_date=srcs[0].economic_event.ex_date,
                ex_session_date=ex_session_date,
                applied_multiplier=ev_m,
                combined_multiplier=combined_m,
                whole_qty_before=w_before,
                whole_qty_after=step_whole,
                frac_qty_before=f_before,
                frac_qty_after=step_frac,
                basis_before=b_before,
                basis_after=b_before,
                source_provenance=prov,
                status="APPLIED",
                reason="OK",
            )
        )

    final_ent = step_whole + step_frac
    if final_ent > 0.0:
        new_whole_basis = total_basis_before * (step_whole / final_ent)
        new_frac_basis = total_basis_before * (step_frac / final_ent)
    else:
        new_whole_basis = 0.0
        new_frac_basis = 0.0

    new_entry_cost = (new_whole_basis - (step_whole * step_entry)) if step_whole > 0 else 0.0
    new_frac_obj = (
        FractionalEntitlement(
            instrument_id=instrument_id,
            fractional_qty=step_frac,
            allocated_cost_basis=new_frac_basis,
            last_ex_date=max(a.economic_event.ex_date for a in new_actions_list(unique_by_econ)),
            settlement_status="UNSETTLED",
        )
        if step_frac > 0.0
        else None
    )
    applied_keys.update(keys_to_apply)
    return step_whole, new_frac_obj, step_entry, step_stop, new_entry_cost, combined_m, audits


def new_actions_list(
    unique_by_econ: dict[tuple[str, str, date, int, int, str], list[SourceCorporateAction]],
) -> list[SourceCorporateAction]:
    return [srcs[0] for srcs in unique_by_econ.values()]


def build_terminal_holding_disclosures(
    *,
    positions: dict[int, tuple],
    frac_map: dict[int, FractionalEntitlement],
    last_valid_marks: dict[int, tuple[float, date, int]],
    symbols: dict[int, str],
    final_date: date | None,
    final_td_idx: int,
    total_known_equity: float,
) -> tuple[tuple[TerminalHoldingDisclosure, ...], int, float, float | None]:
    """Build TerminalHoldingDisclosure records without fabricating unknown marks."""
    all_iids = sorted(set(positions.keys()) | set(frac_map.keys()))
    disclosures: list[TerminalHoldingDisclosure] = []
    stale_known_nav = 0.0
    unknown_count = 0
    unknown_basis = 0.0

    for iid in all_iids:
        pos = positions.get(iid)
        w_qty = pos[0] if pos is not None else 0
        ep = pos[1] if pos is not None else 0.0
        ec = pos[4] if (pos is not None and len(pos) == 5) else (pos[3] if pos is not None else 0.0)
        fe = frac_map.get(iid)
        f_qty = fe.fractional_qty if fe is not None else 0.0
        f_basis = fe.allocated_cost_basis if fe is not None else 0.0
        alloc_basis = (w_qty * ep + ec) + f_basis

        mark_info = last_valid_marks.get(iid)
        if mark_info is not None:
            mark_p, mark_d, mark_idx = mark_info
            age = max(0, final_td_idx - mark_idx)
            nav_val: float | None = (w_qty + f_qty) * mark_p
            liq = "LIQUID" if (final_date is not None and mark_d == final_date) else "STALE_MARK"
            if liq == "STALE_MARK":
                stale_known_nav += nav_val
            nav_pct: float | None = (nav_val / total_known_equity * 100.0) if total_known_equity > 0.0 else 0.0
        else:
            mark_p, mark_d, age = None, None, final_td_idx + 1
            nav_val = None
            nav_pct = None
            liq = "UNKNOWN_MARK_UNRESOLVED"
            unknown_count += 1
            unknown_basis += alloc_basis

        disclosures.append(
            TerminalHoldingDisclosure(
                instrument_id=iid,
                symbol=symbols.get(iid, f"ID{iid}"),
                last_valid_mark_date=mark_d,
                mark_age_sessions=age,
                unresolved_whole_qty=w_qty,
                fractional_qty=f_qty,
                allocated_cost_basis=alloc_basis,
                mark_price=mark_p,
                nav_value=nav_val,
                nav_pct=nav_pct,
                liquidity_status=liq,
            )
        )

    if unknown_count > 0:
        return tuple(disclosures), unknown_count, unknown_basis, None
    unres_pct = (stale_known_nav / total_known_equity * 100.0) if total_known_equity > 0.0 else 0.0
    return tuple(disclosures), 0, 0.0, unres_pct
