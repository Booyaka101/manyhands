"""Voting, banding, tie-breaking and the glossary override."""

from __future__ import annotations

from collections import Counter

import pytest

from conftest import FENWICK_LINE, stream, vote
from manyhands.align import align
from manyhands.text import Token, TokenConfidence
from manyhands.vote import (
    Ballot,
    Slot,
    cross_family_weights,
    group_by_line,
    render_consensus,
    tally,
    token_uncertainty,
    variant_key,
)

FIVE = ["model-a", "model-b", "model-c", "model-d", "model-e"]


def surname(ballot) -> Slot:
    """Return the slot holding the contested surname of the worked example."""
    position = FENWICK_LINE.split().index("Fenwick")
    return ballot.slots[position]


def test_four_of_five_agree_gives_amber_at_zero_point_eight(fenwick):
    ballot = vote(fenwick, FIVE)
    slot = surname(ballot)

    assert slot.consensus == "Fenwick"
    assert slot.agreement == pytest.approx(0.8)
    assert slot.band == "amber"
    assert slot.votes == {"Fenwick": 4, "Renwick": 1}
    assert slot.contested is False
    assert len(slot.readings) == 5
    assert slot.readings["model-e"].text == "Renwick"


def test_the_rest_of_the_worked_example_is_unanimous(fenwick):
    ballot = vote(fenwick, FIVE)
    flagged = [slot for slot in ballot.slots if slot.flagged]

    assert len(flagged) == 1
    assert flagged[0].consensus == "Fenwick"
    assert all(slot.band == "ok" for slot in ballot.slots if not slot.flagged)


def test_two_two_one_split_is_red_and_contested(split_vote):
    ballot = vote(split_vote, FIVE)
    slot = surname(ballot)

    assert slot.agreement == pytest.approx(0.4)
    assert slot.band == "red"
    assert slot.contested is True
    assert slot.votes == {"Fenwick": 2, "Fenwich": 2, "Renwick": 1}
    assert slot.consensus == "Fenwick"


def test_a_tie_breaks_towards_the_higher_ranked_backend():
    streams = [stream("alpha"), stream("beta")]

    assert vote(streams, ["first", "second"]).slots[0].consensus == "alpha"
    assert vote(streams, ["second", "first"]).slots[0].consensus == "alpha"
    assert vote([stream("beta"), stream("alpha")], ["first", "second"]).slots[0].consensus == "beta"


def test_a_tie_at_equal_rank_prefers_a_glossary_confirmed_reading():
    columns = align([stream("alpha"), stream("beta")])
    column = columns[0]
    # Both readings come from the same rank position, so only the glossary separates them.
    plain = tally(columns, ["a", "b"]).slots[0].consensus
    confirmed = tally(columns, ["a", "b"], glossary={"alpha|beta": "beta"}).slots[0]

    assert plain == "alpha"
    assert confirmed.consensus == "beta"
    assert confirmed.confirmed is True
    assert column.entries[0].text == "alpha"


def test_a_glossary_confirmation_overrides_the_majority(fenwick):
    key = variant_key(Counter({"Fenwick": 4, "Renwick": 1}))
    ballot = vote(fenwick, FIVE, glossary={key: "Renwick"})
    slot = surname(ballot)

    assert key == "fenwick|renwick"
    assert slot.consensus == "Renwick"
    assert slot.confirmed is True
    assert slot.agreement == pytest.approx(0.8)
    assert slot.votes == {"Fenwick": 4, "Renwick": 1}


def test_a_unanimous_slot_is_never_marked_confirmed():
    key = variant_key(Counter({"alpha": 2}))
    ballot = vote([stream("alpha"), stream("alpha")], ["a", "b"], glossary={key: "beta"})

    assert ballot.slots[0].consensus == "alpha"
    assert ballot.slots[0].confirmed is False


def test_a_backend_reading_nothing_counts_as_a_null_vote():
    columns = align([stream("alpha beta"), stream("alpha beta"), stream("alpha")])
    ballot = tally(columns, ["a", "b", "c"])
    slot = ballot.slots[1]

    assert slot.consensus == "beta"
    assert slot.agreement == pytest.approx(2 / 3)
    assert slot.votes == {"beta": 2, "": 1}
    assert slot.readings["c"] is None


def test_a_null_can_win_the_vote_and_leaves_the_word_out_of_the_consensus():
    columns = align([stream("alpha beta"), stream("alpha"), stream("alpha")])
    ballot = tally(columns, ["a", "b", "c"])

    assert ballot.slots[1].consensus == ""
    assert ballot.slots[1].flagged is True
    assert render_consensus(ballot) == "alpha"


@pytest.mark.parametrize(
    ("agreement", "band"),
    [(1.0, "ok"), (0.99, "pale"), (0.81, "pale"), (0.8, "amber"), (0.5, "amber"), (0.49, "red")],
)
def test_band_boundaries(agreement, band):
    slot = Slot(index=0, consensus="x", agreement=agreement, votes={}, readings={}, line=0)
    assert slot.band == band
    assert slot.flagged is (agreement < 1.0)


def test_variant_key_ignores_case_punctuation_and_order():
    left = variant_key(Counter({"Fenwick,": 2, "renwick": 1}))
    right = variant_key(Counter({"Renwick": 1, "'Fenwick'": 3}))

    assert left == right == "fenwick|renwick"


def test_variant_key_separates_null_reading_from_unanimous_uncertain_slot():
    with_null = variant_key(Counter({"Fenwick": 2, "": 1}))
    unanimous = variant_key(Counter({"Fenwick": 3}))

    assert with_null == "<null>|fenwick"
    assert unanimous == "fenwick"
    assert with_null != unanimous

    # A glossary confirmation filed under <null>|fenwick must not hit unanimous-but-uncertain Fenwick.
    uncertain = TokenConfidence(top1_logprob=-0.70, margin=0.10, entropy=1.20)
    unanimous_slot = vote(
        [
            [Token("Fenwick", 0, 0, 7, uncertain)],
            [Token("Fenwick", 0, 0, 7, uncertain)],
            [Token("Fenwick", 0, 0, 7, uncertain)],
        ],
        ["a", "b", "c"],
        glossary={with_null: "Renwick"},
    ).slots[0]
    assert unanimous_slot.flagged is True
    assert unanimous_slot.consensus == "Fenwick"
    assert unanimous_slot.confirmed is False


def test_vote_column_falls_back_to_legacy_glossary_key_without_null_token():
    columns = align([stream("alpha beta"), stream("alpha beta"), stream("alpha")])
    ballot = tally(columns, ["a", "b", "c"], glossary={"beta": "Betta"})
    slot = ballot.slots[1]

    assert slot.votes == {"beta": 2, "": 1}
    assert slot.consensus == "Betta"
    assert slot.confirmed is True

    # New <null>-qualified entry takes precedence over legacy key when both exist.
    preferred = tally(
        columns,
        ["a", "b", "c"],
        glossary={"beta": "Legacy", "<null>|beta": "Modern"},
    ).slots[1]
    assert preferred.consensus == "Modern"
    assert preferred.confirmed is True


def test_render_consensus_keeps_the_line_structure():
    ballot = vote([stream("one two", "three four"), stream("one two", "three four")], ["a", "b"])
    assert render_consensus(ballot) == "one two\nthree four"


def test_tally_with_no_columns_is_a_blank_ballot():
    ballot = tally([], ["a", "b"])
    assert ballot.slots == []
    assert ballot.blank is True
    assert render_consensus(ballot) == ""


def test_the_consensus_line_follows_the_backends_that_agreed():
    columns = align([stream("alpha", "beta"), stream("alpha", "beta"), stream("alpha beta")])
    ballot = tally(columns, ["a", "b", "c"])

    assert [slot.line for slot in ballot.slots] == [0, 1]
    assert isinstance(ballot.slots[1].readings["c"], Token)


def test_a_difference_of_case_alone_is_not_a_disagreement():
    ballot = vote([stream("Journal de Celestine"), stream("JOURNAL DE CELESTINE")], ["a", "b"])

    assert [slot.agreement for slot in ballot.slots] == [1.0, 1.0, 1.0]
    assert render_consensus(ballot) == "Journal de Celestine"


def test_the_consensus_spells_a_word_the_way_the_top_ranked_backend_did():
    lower, upper = stream("the parish,"), stream("THE PARISH")

    assert render_consensus(vote([lower, upper], ["a", "b"])) == "the parish,"
    assert render_consensus(vote([upper, lower], ["a", "b"])) == "THE PARISH"


def test_readings_still_show_each_backends_own_spelling():
    slot = vote([stream("Fenwick"), stream("FENWICK,")], ["a", "b"]).slots[0]

    assert slot.votes == {"Fenwick": 2}
    assert [token.text for token in slot.readings.values()] == ["Fenwick", "FENWICK,"]


def test_a_punctuation_only_token_is_not_the_same_as_reading_nothing():
    slot = vote([stream("John - Fenwick"), stream("John Fenwick")], ["a", "b"]).slots[1]

    assert slot.agreement == pytest.approx(0.5)
    assert slot.votes == {"-": 1, "": 1}


def test_the_commonest_spelling_wins_inside_a_group():
    streams = [stream("THE PARISH"), stream("the parish"), stream("the parish")]

    assert render_consensus(vote(streams, ["a", "b", "c"])) == "the parish"


def test_the_winners_include_a_backend_that_spelled_the_winning_word_differently():
    streams = [stream("John Fenwick"), stream("John FENWICK,"), stream("John Renwick")]

    slot = vote(streams, ["a", "b", "c"]).slots[1]

    assert slot.winners == ["a", "b"]
    assert slot.agreement == pytest.approx(2 / 3)


def test_a_reading_the_human_already_accepted_wins_a_tie_over_backend_order():
    """A 1-1 tie used to go to whichever backend was listed first, glossary or not."""
    streams = [stream("Renwick"), stream("Fenwick")]

    plain = vote(streams, ["model-a", "model-b"])
    informed = vote(streams, ["model-a", "model-b"], glossary={"fenwick|fenwicke": "Fenwick"})

    assert plain.slots[0].consensus == "Renwick"
    assert informed.slots[0].consensus == "Fenwick"
    assert informed.slots[0].contested is True
    assert informed.slots[0].confirmed is False


def test_backend_rank_still_decides_a_tie_nobody_has_confirmed():
    streams = [stream("Renwick"), stream("Fenwick")]

    assert vote(streams, ["model-a", "model-b"]).slots[0].consensus == "Renwick"
    assert vote(streams, ["model-b", "model-a"]).slots[0].consensus == "Renwick"


def test_group_by_line_puts_a_slot_back_with_its_line():
    """Alignment can hand back a line index that steps backwards; grouping repairs it."""
    slots = [
        Slot(index=i, consensus=text, agreement=1.0, votes={}, readings={}, line=line)
        for i, (text, line) in enumerate([("alpha", 0), ("beta", 1), ("gamma", 0)])
    ]

    grouped = group_by_line(slots)

    assert [[slot.consensus for slot in line] for line in grouped] == [
        ["alpha", "gamma"],
        ["beta"],
    ]
    assert render_consensus(Ballot(slots=slots)) == "alpha gamma\nbeta"


def test_a_line_the_vote_emptied_is_left_out_of_the_consensus_text():
    slots = [
        Slot(index=0, consensus="alpha", agreement=1.0, votes={}, readings={}, line=0),
        Slot(index=1, consensus="", agreement=0.4, votes={}, readings={}, line=1),
    ]

    assert render_consensus(Ballot(slots=slots)) == "alpha"


def test_unanimous_but_uncertain_logprob_margin_is_flagged():
    """Correlated VLMs agreeing on a low-margin word must still be flagged for review."""
    confident = TokenConfidence(top1_logprob=-0.01, margin=6.0, entropy=0.02)
    uncertain = TokenConfidence(top1_logprob=-0.65, margin=0.15, entropy=1.10)

    def annotated(surname_conf: TokenConfidence) -> list[Token]:
        return [
            Token("John", 0, 0, 4, confidence=confident),
            Token("Renwick", 0, 5, 12, confidence=surname_conf),
        ]

    ballot = vote([annotated(uncertain), annotated(uncertain), annotated(uncertain)], ["a", "b", "c"])
    first, surname_slot = ballot.slots

    assert first.agreement == 1.0
    assert first.flagged is False
    assert first.band == "ok"

    assert surname_slot.agreement == 1.0
    assert surname_slot.uncertainty is not None
    assert surname_slot.uncertainty > 0.7
    assert surname_slot.flagged is True
    assert surname_slot.band == "red"
    assert surname_slot.mean_margin == pytest.approx(0.15)
    assert surname_slot.mean_entropy == pytest.approx(1.10)


def test_combined_uncertainty_threshold_replaces_strict_agreement_cliff():
    confident = TokenConfidence(top1_logprob=-0.005, margin=7.0, entropy=0.01)
    uncertain = TokenConfidence(top1_logprob=-0.70, margin=0.10, entropy=1.20)

    # 4 of 5 agree on "alpha" with very confident logprobs -> uncertainty ~0.21 (< 0.35).
    # All 5 agree on "beta" with low margin -> uncertainty ~0.82 (>= 0.35).
    streams = [
        [Token("alpha", 0, 0, 5, confident), Token("beta", 0, 6, 10, uncertain)],
        [Token("alpha", 0, 0, 5, confident), Token("beta", 0, 6, 10, uncertain)],
        [Token("alpha", 0, 0, 5, confident), Token("beta", 0, 6, 10, uncertain)],
        [Token("alpha", 0, 0, 5, confident), Token("beta", 0, 6, 10, uncertain)],
        [Token("alphe", 0, 0, 5, confident), Token("beta", 0, 6, 10, uncertain)],
    ]
    ballot = vote(streams, FIVE, uncertainty_threshold=0.35)

    assert ballot.slots[0].agreement == pytest.approx(0.8)
    assert ballot.slots[0].flagged is False
    assert ballot.slots[0].band == "ok"

    assert ballot.slots[1].agreement == pytest.approx(1.0)
    assert ballot.slots[1].flagged is True
    assert ballot.slots[1].band == "red"


def test_cross_family_weighting_downweights_correlated_sibling_models():
    backends = ["allenai/olmOCR-2-7B-1025", "nanonets/Nanonets-OCR2-3B", "PaddlePaddle/PaddleOCR-VL-1.5"]
    weights, unique = cross_family_weights(backends)

    assert unique == 2
    assert weights["allenai/olmOCR-2-7B-1025"] == pytest.approx(0.5)
    assert weights["nanonets/Nanonets-OCR2-3B"] == pytest.approx(0.5)
    assert weights["PaddlePaddle/PaddleOCR-VL-1.5"] == pytest.approx(1.0)

    # Both Qwen siblings agree on "Renwick", Paddle dissents with "Fenwick":
    # raw agreement is 2/3 (0.67), but cross-family agreement is only 1.0/2.0 = 0.50.
    correlated = vote(
        [stream("Renwick"), stream("Renwick"), stream("Fenwick")],
        backends,
        calibrate=True,
    ).slots[0]
    # Independent families (1 Qwen + 1 Paddle) agree on "Fenwick" against 1 Qwen dissenter:
    # cross-family agreement is 1.5/2.0 = 0.75 (lower uncertainty).
    independent = vote(
        [stream("Fenwick"), stream("Renwick"), stream("Fenwick")],
        backends,
        calibrate=True,
    ).slots[0]

    assert correlated.family_agreement == pytest.approx(0.5)
    assert independent.family_agreement == pytest.approx(0.75)
    assert correlated.uncertainty > independent.uncertainty


def test_calibrated_voting_gracefully_falls_back_when_no_logprobs_present():
    ballot = vote([stream("alpha beta"), stream("alpha beta")], ["a", "b"], uncertainty_threshold=0.35)

    assert all(slot.mean_margin is None and slot.mean_entropy is None for slot in ballot.slots)
    assert all(slot.uncertainty == pytest.approx(0.0) for slot in ballot.slots)
    assert all(slot.flagged is False for slot in ballot.slots)


def test_token_uncertainty_is_monotonic_with_margin_and_entropy():
    easy = token_uncertainty(TokenConfidence(-0.01, margin=6.0, entropy=0.02))
    medium = token_uncertainty(TokenConfidence(-0.20, margin=1.5, entropy=0.40))
    hard = token_uncertainty(TokenConfidence(-0.70, margin=0.1, entropy=1.20))

    assert 0.0 <= easy < medium < hard <= 1.0

