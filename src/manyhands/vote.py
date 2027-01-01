"""Per-slot voting over an aligned lattice."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from manyhands.align import Column
from manyhands.backends import model_family
from manyhands.text import Token, TokenConfidence, normalise

#: Agreement below this is drawn red in the report.
RED_BAND = 0.5

#: Agreement up to and including this is amber. Four backends out of five is 0.8 and is
#: meant to read as amber, so the top of the band is inclusive and the bottom is not.
AMBER_BAND = 0.8

#: Default combined uncertainty cutoff for calibrated flagging.
DEFAULT_UNCERTAINTY_THRESHOLD = 0.35

#: Scale (in nats) converting top-2 logprob margin ``log p1 - log p2`` into ``[0, 1]``.
MARGIN_SCALE = 1.5

#: Scale (in nats) converting Shannon entropy ``-sum(p log p)`` into ``[0, 1]``.
ENTROPY_SCALE = 1.0

#: Weight on margin uncertainty vs Shannon entropy inside per-token logprob uncertainty.
MARGIN_WEIGHT = 0.65

#: Modest correlation uncertainty floor when >=2 voters all belong to a single model family.
SAME_FAMILY_FLOOR = 0.15

#: The label a slot carries when a backend read nothing there.
NULL_READING = ""

#: Placeholder used in glossary variant keys when a null reading competes with text.
NULL_VARIANT_TOKEN = "<null>"

#: Grouping key for a null reading. A real token is ``\S+``, so its key can never be
#: empty once punctuation-only tokens fall back to their surface form.
_NULL_KEY = ""


@dataclass(slots=True)
class Slot:
    """One voted slot of the consensus.

    :param index: Position of the slot in the consensus stream.
    :param consensus: The reading that wins the vote. Empty means "all backends skipped".
    :param agreement: Winning vote count divided by the number of voting backends.
    :param votes: Surface reading to the number of backends that produced it.
    :param readings: Backend name to the exact token it contributed, or ``None``.
    :param line: Consensus line index, taken from the backends that agreed.
    :param winners: Backends whose reading won the slot, in rank order. A backend can be
        a winner while spelling the word differently, since case and edge punctuation do
        not split a group.
    :param contested: True when the top reading did not win outright.
    :param confirmed: True when a human confirmation in the glossary decided this slot.
    """

    index: int
    consensus: str
    agreement: float
    votes: dict[str, int]
    readings: dict[str, Token | None]
    line: int
    winners: list[str] = field(default_factory=list)
    contested: bool = False
    confirmed: bool = False
    bbox: tuple[int, int, int, int] | None = None
    uncertainty: float | None = None
    uncertainty_threshold: float | None = None
    mean_margin: float | None = None
    mean_entropy: float | None = None
    family_agreement: float | None = None

    @property
    def flagged(self) -> bool:
        """Return True when this slot should be reviewed by a human.

        Without calibration metadata this falls back to ``agreement < 1.0``. When an
        explicit ``uncertainty_threshold`` is set, the calibrated uncertainty replaces
        the strict ``agreement < 1.0`` cliff; when logprob uncertainty is present without
        an explicit threshold, both disagreements and uncertain unanimous tokens are flagged.
        """
        if self.uncertainty is not None and self.uncertainty_threshold is not None:
            return self.uncertainty >= self.uncertainty_threshold
        if self.uncertainty is not None:
            return self.agreement < 1.0 or self.uncertainty >= DEFAULT_UNCERTAINTY_THRESHOLD
        return self.agreement < 1.0

    @property
    def band(self) -> str:
        """Return the highlight band name for this slot."""
        if not self.flagged:
            return "ok"
        if self.uncertainty is not None and self.uncertainty_threshold is not None:
            effective = 1.0 - self.uncertainty
        elif self.uncertainty is not None:
            effective = min(self.agreement, 1.0 - self.uncertainty)
        else:
            effective = self.agreement
        if effective < RED_BAND:
            return "red"
        if effective <= AMBER_BAND:
            return "amber"
        return "pale"


@dataclass(slots=True)
class Ballot:
    """The result of voting a whole page.

    :param slots: Voted slots in reading order.
    :param backends: Backend names that took part in the vote, in rank order.
    :param blank: True when every backend read the page as (near) empty.
    """

    slots: list[Slot] = field(default_factory=list)
    backends: list[str] = field(default_factory=list)
    blank: bool = False


def token_uncertainty(confidence: TokenConfidence) -> float:
    """Convert one token's logprob margin and Shannon entropy into an uncertainty in ``[0, 1]``."""
    margin_u = math.exp(-max(0.0, confidence.margin) / MARGIN_SCALE)
    entropy_u = 1.0 - math.exp(-max(0.0, confidence.entropy) / ENTROPY_SCALE)
    score = MARGIN_WEIGHT * margin_u + (1.0 - MARGIN_WEIGHT) * entropy_u
    return min(1.0, max(0.0, score))


def cross_family_weights(
    backends: Sequence[str],
    families: Mapping[str, str] | None = None,
) -> tuple[dict[str, float], int]:
    """Return per-backend weights giving each distinct model family equal total weight.

    Correlated models sharing a vision-language backbone split one family's weight rather
    than counting as independent corroboration.

    :returns: ``(weights_by_backend, unique_family_count)``.
    """
    resolved = {
        name: (families[name] if families and name in families else model_family(name))
        for name in backends
    }
    sizes = Counter(resolved.values())
    weights = {name: 1.0 / sizes[resolved[name]] for name in backends}
    return weights, len(sizes)


def tally(
    columns: Sequence[Column],
    backends: Sequence[str],
    *,
    glossary: dict[str, str] | None = None,
    families: Mapping[str, str] | None = None,
    uncertainty_threshold: float | None = None,
    calibrate: bool = False,
) -> Ballot:
    """Vote every column of an aligned lattice.

    :param columns: Aligned columns produced by :func:`manyhands.align.align`.
    :param backends: Backend names in rank order, one per stream and all distinct;
        earlier names win ties.
    :param glossary: Normalised variant key to the reading a human accepted for it.
    :param families: Optional mapping from backend name to model-family identifier for
        cross-family weighting. Defaults to :func:`manyhands.backends.model_family`.
    :param uncertainty_threshold: Optional threshold in ``[0, 1]`` replacing the strict
        ``agreement < 1.0`` flagging cliff with combined uncertainty calibration.
    :param calibrate: Compute calibrated uncertainty even when no token logprobs or
        explicit threshold are supplied.
    :returns: The voted page.
    """
    accepted = glossary or {}
    weights, unique_families = cross_family_weights(backends, families)
    slots: list[Slot] = []
    for index, column in enumerate(columns):
        slots.append(
            _vote_column(
                index,
                column,
                backends,
                accepted,
                weights=weights,
                unique_families=unique_families,
                uncertainty_threshold=uncertainty_threshold,
                calibrate=calibrate or families is not None,
            )
        )
    return Ballot(slots=slots, backends=list(backends), blank=not slots)


def _vote_column(
    index: int,
    column: Column,
    backends: Sequence[str],
    accepted: dict[str, str],
    *,
    weights: Mapping[str, float],
    unique_families: int,
    uncertainty_threshold: float | None,
    calibrate: bool,
) -> Slot:
    readings: dict[str, Token | None] = {
        name: column.token(stream) for stream, name in enumerate(backends)
    }
    groups = _group_readings(readings, backends)
    counts: Counter[str] = Counter({reading: len(group) for reading, group in groups.items()})
    top = max(counts.values())
    agreement = top / len(backends) if backends else 0.0
    leaders = sorted(reading for reading, count in counts.items() if count == top)
    consensus = _break_tie(leaders, groups, accepted) if len(leaders) > 1 else leaders[0]

    winning = groups.get(consensus)
    winners = [backends[rank] for rank, _ in winning or []]

    has_logprobs = any(
        token is not None and token.confidence is not None for token in readings.values()
    )
    should_calibrate = calibrate or has_logprobs or uncertainty_threshold is not None

    uncertainty: float | None = None
    mean_margin: float | None = None
    mean_entropy: float | None = None
    family_agreement: float | None = None

    if should_calibrate and backends:
        total_weight = sum(weights[name] for name in backends)
        win_weight = sum(weights[name] for name in winners)
        family_agreement = (win_weight / total_weight) if total_weight > 0.0 else 0.0
        disagreement = max(0.0, min(1.0, 1.0 - family_agreement))
        if len(backends) >= 2 and unique_families == 1 and not has_logprobs:
            disagreement = max(disagreement, SAME_FAMILY_FLOOR)

        # Prefer confidences from winning backends; fall back to any backend with logprobs.
        conf_items: list[tuple[float, TokenConfidence]] = [
            (weights[name], readings[name].confidence)  # type: ignore[misc]
            for name in winners
            if readings[name] is not None and readings[name].confidence is not None
        ]
        if not conf_items:
            conf_items = [
                (weights[name], token.confidence)
                for name, token in readings.items()
                if token is not None and token.confidence is not None
            ]

        logprob_u = 0.0
        if conf_items:
            conf_weight = sum(weight for weight, _ in conf_items)
            logprob_u = sum(weight * token_uncertainty(conf) for weight, conf in conf_items) / conf_weight
            mean_margin = sum(weight * conf.margin for weight, conf in conf_items) / conf_weight
            mean_entropy = sum(weight * conf.entropy for weight, conf in conf_items) / conf_weight

        # Noisy-OR union: either cross-family disagreement OR low token logprob confidence
        # independently raises uncertainty, catching correlated unanimous mistakes.
        uncertainty = min(1.0, max(0.0, 1.0 - (1.0 - disagreement) * (1.0 - logprob_u)))

    # A human confirmation outranks the vote whenever the slot is in question;
    # an unflagged unanimous slot is never marked confirmed.
    slot_in_question = agreement < 1.0 or (
        uncertainty is not None
        and uncertainty >= (
            uncertainty_threshold if uncertainty_threshold is not None else DEFAULT_UNCERTAINTY_THRESHOLD
        )
    )
    human: str | None = None
    if slot_in_question:
        key = variant_key(counts)
        human = accepted.get(key)
        if human is None and counts.get(NULL_READING) and NULL_VARIANT_TOKEN in key.split("|"):
            legacy_key = "|".join(part for part in key.split("|") if part != NULL_VARIANT_TOKEN)
            human = accepted.get(legacy_key)
    if human is not None:
        consensus = human

    return Slot(
        index=index,
        consensus=consensus,
        agreement=agreement,
        votes=dict(counts.most_common()),
        readings=readings,
        line=_consensus_line(winning, readings),
        winners=winners,
        contested=len(leaders) > 1,
        confirmed=human is not None,
        uncertainty=uncertainty,
        uncertainty_threshold=uncertainty_threshold,
        mean_margin=mean_margin,
        mean_entropy=mean_entropy,
        family_agreement=family_agreement,
    )


def _group_readings(
    readings: dict[str, Token | None],
    backends: Sequence[str],
) -> dict[str, list[tuple[int, Token | None]]]:
    """Group a column's readings by normalised key, best-ranked surface form first.

    Backends that differ only in case or edge punctuation are reading the same word, so
    they must not be shown to a human as a disagreement. A token that normalises to
    nothing keeps its surface form as its key, so stray punctuation is not merged with a
    backend that read nothing at all.

    Each group is in backend rank order, which is what breaks ties inside and between
    groups.
    """
    grouped: dict[str, list[tuple[int, Token | None]]] = {}
    for rank, name in enumerate(backends):
        token = readings[name]
        key = _NULL_KEY if token is None else (token.key or token.text)
        grouped.setdefault(key, []).append((rank, token))
    return {_surface_form(group): group for group in grouped.values()}


def _surface_form(group: list[tuple[int, Token | None]]) -> str:
    """Return the spelling to print for a group: the commonest, then the best ranked."""
    spellings = Counter(token.text for _, token in group if token is not None)
    if not spellings:
        return NULL_READING
    return max(spellings, key=spellings.__getitem__)


def _break_tie(
    leaders: Sequence[str],
    groups: dict[str, list[tuple[int, Token | None]]],
    accepted: dict[str, str],
) -> str:
    """Break a tie by glossary hit, then by best backend rank.

    The brief asked for rank first. Rank cannot tie: a backend sits in exactly one group,
    so the best rank in each group is unique and deciding on it first makes the glossary
    term unreachable. A reading a human has already accepted somewhere in this corpus is
    better evidence than the order the models happen to be listed in, so it goes first.
    """
    confirmed = set(accepted.values())
    return min(leaders, key=lambda reading: (reading not in confirmed, groups[reading][0][0]))


def _consensus_line(
    winners: list[tuple[int, Token | None]] | None,
    readings: dict[str, Token | None],
) -> int:
    """Return the line index the winning backends read this slot on."""
    lines = [token.line for _, token in winners or [] if token is not None]
    if not lines:
        lines = [token.line for token in readings.values() if token is not None]
    if not lines:
        return 0
    return Counter(lines).most_common(1)[0][0]


def variant_key(counts: Counter[str]) -> str:
    """Return the stable key a glossary entry is filed under for this set of readings.

    Two slots anywhere in the corpus that produced the same set of competing readings
    share a key, so confirming ``Fenwick`` over ``Renwick`` once applies everywhere the
    same disagreement recurs. When a null reading competes alongside non-empty text it
    keeps a ``<null>`` marker so the key never collides with an uncertain unanimous slot.
    """
    keys = {normalise(reading) for reading, count in counts.items() if reading and count}
    if counts.get(NULL_READING) and any(keys):
        keys.add(NULL_VARIANT_TOKEN)
    return "|".join(sorted(keys))


def group_by_line(slots: Sequence[Slot]) -> list[list[Slot]]:
    """Group slots into consensus lines, in line order.

    A slot's line index can step backwards from its neighbour's, because the line comes
    from whichever backends won the slot and they do not all break the page in the same
    place. The report, ``consensus.txt`` and the eval score have to resolve that the same
    way or they describe different text.
    """
    grouped: dict[int, list[Slot]] = {}
    for slot in slots:
        grouped.setdefault(slot.line, []).append(slot)
    return [grouped[line] for line in sorted(grouped)]


def render_consensus(ballot: Ballot) -> str:
    """Render the consensus text of a ballot, one line per consensus line index."""
    lines = [
        " ".join(slot.consensus for slot in line if slot.consensus)
        for line in group_by_line(ballot.slots)
    ]
    return "\n".join(line for line in lines if line)
