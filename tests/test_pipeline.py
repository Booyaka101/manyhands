"""The whole path, end to end, on the two committed sample pages."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from conftest import PAGES, transcripts
from manyhands.backends import (
    TokenConfidence,
    Transcript,
    build_transcript,
    resolve_backends,
)
from manyhands.pipeline import (
    BLANK_TOKENS,
    MIN_VOTERS,
    PipelineError,
    agreement_payload,
    cache_transcript,
    discover_pages,
    line_needs_escalation,
    rasterise_pdf,
    run_crop_cascade_pages,
    run_folder,
    run_payload,
    split_cascade_tiers,
    transcribe_pages,
    vote_page,
    write_page,
)

STUBS = ["stub-a", "stub-b", "stub-c"]
ARTIFACTS = ["agreement.json", "consensus.txt", "report.html"]


@pytest.fixture
def folder(tmp_path):
    """A writable copy of the committed sample pages, cached transcripts included."""
    target = tmp_path / "pages"
    shutil.copytree(PAGES, target)
    return target


def contested(results):
    """The first page the backends actually disagreed on."""
    return next(result for result in results if result.flagged)


@pytest.fixture
def run(folder):
    """The full pipeline over the sample pages, driven by the cached stub transcripts."""
    workspace = folder / ".manyhands"
    backends, problems = resolve_backends(STUBS, workspace)
    assert problems == []
    return folder, run_folder(folder, backends, folder / "manyhands-out", workspace)


def test_the_committed_fixtures_cover_every_stub_and_page():
    cache = PAGES / ".manyhands" / "transcripts"
    pages = sorted(path.stem for path in PAGES.glob("*.jpg"))

    assert len(pages) == 2
    for stub in STUBS:
        assert sorted(path.stem for path in (cache / stub).glob("*.json")) == pages


def test_every_page_gets_the_three_artifacts(run):
    folder, results = run

    assert len(results) == 2
    for result in results:
        for name in ARTIFACTS:
            path = folder / "manyhands-out" / result.stem / name
            assert path.is_file()
            assert path.stat().st_size > 0
    assert (folder / "manyhands-out" / "index.html").is_file()


def test_the_run_finds_real_disagreements_on_real_pages(run):
    _, results = run
    total = sum(len(result.ballot.slots) for result in results)
    flagged = sum(result.flagged for result in results)

    assert total > 200
    assert 0 < flagged < total
    assert all(result.ballot.backends == STUBS for result in results)


def test_agreement_json_has_the_documented_shape(run):
    folder, results = run
    page = contested(results)
    payload = json.loads(
        (folder / "manyhands-out" / page.stem / "agreement.json").read_text(encoding="utf-8")
    )

    assert payload["page"] == page.name
    assert payload["backends"] == STUBS
    assert set(payload["timings"]) == set(STUBS)
    slot = next(entry for entry in payload["slots"] if entry["agreement"] < 1.0)
    assert set(slot) == {
        "i",
        "consensus",
        "agreement",
        "votes",
        "bbox",
        "line",
        "contested",
        "confirmed",
        "readings",
    }
    assert sum(slot["votes"].values()) == len(STUBS)
    assert len(slot["bbox"]) == 4


def test_the_consensus_text_is_what_the_report_shows(run):
    folder, results = run
    result = results[0]
    consensus = (folder / "manyhands-out" / result.stem / "consensus.txt").read_text(encoding="utf-8")
    words = consensus.split()

    assert words
    assert all(word in consensus for word in words[:20])
    assert consensus.endswith("\n")


def test_the_workspace_index_points_at_the_reports(run):
    folder, results = run
    index = json.loads((folder / ".manyhands" / "index.json").read_text(encoding="utf-8"))

    assert set(index) == {result.stem for result in results}
    for result in results:
        assert index[result.stem]["page"] == result.name
        assert (folder / "manyhands-out" / result.stem).samefile(index[result.stem]["out_dir"])


def test_the_run_summary_totals_match_the_pages_it_lists(run):
    folder, results = run
    payload = run_payload(results, folder / "manyhands-out")

    assert payload["slots"] == sum(len(result.ballot.slots) for result in results)
    assert payload["flagged"] == sum(result.flagged for result in results)
    assert payload["flag_rate"] == round(payload["flagged"] / payload["slots"], 4)


def test_a_run_that_found_no_pages_summarises_as_zero_rather_than_dividing_by_it():
    payload = run_payload([], Path("out"))

    assert payload["pages"] == []
    assert payload["flag_rate"] == 0.0


def test_a_rerun_from_the_cache_reproduces_the_same_consensus(run):
    folder, results = run
    first = (folder / "manyhands-out" / results[0].stem / "consensus.txt").read_text(encoding="utf-8")

    backends, _ = resolve_backends(STUBS, folder / ".manyhands")
    again = run_folder(folder, backends, folder / "second", folder / ".manyhands")
    second = (folder / "second" / results[0].stem / "consensus.txt").read_text(encoding="utf-8")

    assert first == second
    assert [len(r.ballot.slots) for r in results] == [len(r.ballot.slots) for r in again]


def test_a_glossary_confirmation_changes_the_next_run(run):
    folder, results = run
    payload = json.loads(
        (folder / "manyhands-out" / contested(results).stem / "agreement.json").read_text(encoding="utf-8")
    )
    slot = next(entry for entry in payload["slots"] if entry["agreement"] < 1.0 and entry["consensus"])
    key = "|".join(sorted({reading.casefold().strip(".,;:'\"") for reading in slot["votes"] if reading}))

    backends, _ = resolve_backends(STUBS, folder / ".manyhands")
    again = run_folder(
        folder,
        backends,
        folder / "second",
        folder / ".manyhands",
        glossary={key: "MANYHANDS-CONFIRMED"},
    )
    changed = [
        slot for result in again for slot in result.ballot.slots if slot.consensus == "MANYHANDS-CONFIRMED"
    ]

    assert changed
    assert all(slot.confirmed for slot in changed)


def test_transcribe_pages_runs_one_backend_at_a_time_and_releases_it(folder):
    order: list[str] = []

    class Recorder:
        def __init__(self, name):
            self.model_id = name

        def transcribe(self, image_path):
            order.append(f"{self.model_id}:{image_path.stem}")
            return Transcript(backend=self.model_id, lines=["alpha beta"])

        def release(self):
            order.append(f"{self.model_id}:release")

    pages = discover_pages(folder, folder / ".manyhands")
    transcribe_pages(pages, [Recorder("one"), Recorder("two")], folder / ".manyhands")

    assert order == [
        "one:journal-p001",
        "one:journal-p002",
        "one:release",
        "two:journal-p001",
        "two:journal-p002",
        "two:release",
    ]


def test_a_transcript_is_cached_as_soon_as_it_lands(folder, tmp_path):
    workspace = tmp_path / "ws"
    pages = discover_pages(folder, workspace)

    class One:
        model_id = "just-one"

        def transcribe(self, image_path):
            return Transcript(backend=self.model_id, lines=["alpha"])

        def release(self):
            pass

    transcribe_pages(pages[:1], [One()], workspace)
    stored = json.loads((workspace / "transcripts" / "just-one" / "journal-p001.json").read_text("utf-8"))

    assert stored["lines"] == ["alpha"]


def test_a_crashed_backend_does_not_take_the_page_down():
    result = vote_page(
        "p.jpg",
        PAGES / "journal-p001.jpg",
        [
            *transcripts(("model-a", "alpha beta gamma"), ("model-b", "alpha beta gamma")),
            Transcript.failed("model-c", "CUDA out of memory"),
        ],
    )

    assert result.ballot.backends == ["model-a", "model-b"]
    assert result.dropped == {"model-c": "CUDA out of memory"}
    assert [slot.consensus for slot in result.ballot.slots] == ["alpha", "beta", "gamma"]


def test_a_backend_with_more_than_three_times_the_median_is_dropped():
    short = "alpha beta gamma delta"
    result = vote_page(
        "p.jpg",
        PAGES / "journal-p001.jpg",
        transcripts(
            ("model-a", short),
            ("model-b", short),
            ("model-c", short),
            ("model-d", " ".join(["word"] * 13)),
        ),
    )

    assert "model-d" in result.dropped
    assert "13 tokens against a page median of 4" in result.dropped["model-d"]
    assert result.ballot.backends == ["model-a", "model-b", "model-c"]


def test_a_looping_backend_is_dropped_as_a_hallucination():
    real = "Samedi 25 Juillet 1914 des bruits de guerre beaucoup plus precis que tous"
    result = vote_page(
        "p.jpg",
        PAGES / "journal-p001.jpg",
        transcripts(
            ("model-a", real),
            ("model-b", real),
            ("model-c", real),
            ("model-d", "de la guerre de la guerre de la guerre de la guerre de la guerre de la guerre"),
        ),
    )

    assert "model-d" in result.dropped
    assert "hallucination loop" in result.dropped["model-d"]


def test_a_backend_that_stopped_a_third_of_the_way_down_is_dropped():
    full = " ".join(f"word{index}" for index in range(30))
    thin = " ".join(f"word{index}" for index in range(8))
    result = vote_page(
        "p.jpg",
        PAGES / "journal-p001.jpg",
        transcripts(("model-a", full), ("model-b", full), ("model-c", full), ("model-d", thin)),
    )

    assert "8 tokens against a page median of 30" in result.dropped["model-d"]
    assert result.ballot.backends == ["model-a", "model-b", "model-c"]


def test_a_backend_that_returned_nothing_does_not_dissent_from_every_word():
    real = "Samedi 25 Juillet 1914"
    result = vote_page(
        "p.jpg",
        PAGES / "journal-p001.jpg",
        transcripts(("model-a", real), ("model-b", real), ("model-c", "")),
    )

    assert result.dropped["model-c"] == "dropped from the vote: returned no text"
    assert [slot.agreement for slot in result.ballot.slots] == [1.0] * 4


def test_outlier_rules_are_suspended_when_too_few_backends_are_left():
    result = vote_page(
        "p.jpg",
        PAGES / "journal-p001.jpg",
        transcripts(("model-a", "alpha beta gamma"), ("model-b", " ".join(["word"] * 40))),
    )

    assert len(result.ballot.backends) < MIN_VOTERS
    assert result.dropped == {}


def test_a_blank_page_produces_an_empty_consensus_and_a_blank_flag(tmp_path):
    blank = tmp_path / "blank.png"
    Image.new("RGB", (600, 400), "white").save(blank)
    result = vote_page("blank.png", blank, transcripts(("model-a", ""), ("model-b", "")))

    assert result.blank is True
    assert result.ballot.slots == []
    assert agreement_payload(result)["blank"] is True
    assert all(len(t.tokens) <= BLANK_TOKENS for t in result.transcripts)

    out = write_page(result, tmp_path / "out")
    assert (out / "consensus.txt").read_text(encoding="utf-8").strip() == ""


def test_discover_pages_explains_an_empty_folder(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing to read", encoding="utf-8")

    with pytest.raises(PipelineError) as caught:
        discover_pages(tmp_path, tmp_path / ".manyhands")

    assert "holds no pages" in str(caught.value)
    assert ".pdf" in str(caught.value)


def test_discover_pages_explains_a_missing_folder(tmp_path):
    with pytest.raises(PipelineError) as caught:
        discover_pages(tmp_path / "nope", tmp_path / ".manyhands")

    assert "no such folder" in str(caught.value)


def test_discover_pages_skips_the_workspace_and_hidden_files(folder):
    pages = discover_pages(folder, folder / ".manyhands")

    assert [name for name, _ in pages] == ["journal-p001.jpg", "journal-p002.jpg"]


def test_a_pdf_is_rasterised_once_and_reused(tmp_path):
    pypdfium2 = pytest.importorskip("pypdfium2")
    source = tmp_path / "book.pdf"
    document = pypdfium2.PdfDocument.new()
    for _ in range(2):
        document.new_page(300, 400)
    document.save(source)
    document.close()

    pages = rasterise_pdf(source, tmp_path / "rendered", dpi=72)
    stamps = [path.stat().st_mtime_ns for _, path in pages]
    again = rasterise_pdf(source, tmp_path / "rendered", dpi=72)

    assert [name for name, _ in pages] == ["book.pdf#1", "book.pdf#2"]
    assert [path.stat().st_mtime_ns for _, path in again] == stamps


def test_a_broken_pdf_is_reported_not_raised_raw(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")

    with pytest.raises(PipelineError) as caught:
        rasterise_pdf(broken, tmp_path / "rendered")

    assert "cannot read broken.pdf" in str(caught.value)


def test_a_page_that_is_not_really_an_image_fails_that_page_only(tmp_path):
    fake = tmp_path / "p001.jpg"
    fake.write_bytes(b"not an image")
    words = "alpha beta gamma"
    result = vote_page("p001.jpg", fake, transcripts(("model-a", words), ("model-b", words)))

    assert result.ballot.slots[0].bbox is None
    assert result.ballot.slots[0].consensus == "alpha"


class _Counting:
    """A backend that records which pages it was actually asked to read."""

    model_id = "counter"

    def __init__(self):
        self.asked: list[str] = []

    def transcribe(self, image_path):
        self.asked.append(image_path.stem)
        return Transcript(backend=self.model_id, lines=["fresh"])

    def release(self):
        pass


@pytest.mark.parametrize("reuse", [True, False])
def test_a_cached_page_is_read_again_only_when_the_cache_is_refused(folder, reuse):
    """A run killed halfway resumes: the pages already done cost nothing the second time."""
    workspace = folder / ".manyhands"
    pages = discover_pages(folder, workspace)
    stems = [path.stem for _, path in pages]
    cache_transcript(Transcript(backend=_Counting.model_id, lines=["cached"]), stems[0], workspace)
    backend = _Counting()

    per_page = transcribe_pages(pages, [backend], workspace, reuse=reuse)

    assert backend.asked == (stems[1:] if reuse else stems)
    assert per_page[0][0].lines == (["cached"] if reuse else ["fresh"])


def _synthetic_page(path: Path, lines: int = 4, *, width: int = 900, height: int = 800) -> Path:
    """Write a synthetic white page with clearly separated horizontal black ink bars."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    pitch = height // (lines + 1)
    for index in range(lines):
        top = pitch // 2 + index * pitch
        draw.rectangle([width // 10, top, width - width // 10, top + pitch // 4], fill="black")
    image.save(path, format="PNG")
    return path


def test_split_cascade_tiers_routes_known_heavy_models_to_escalation_tier():
    class Stub:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

    default_like = [
        Stub("allenai/olmOCR-2-7B-1025"),
        Stub("PaddlePaddle/PaddleOCR-VL-1.5"),
        Stub("kristaller486/dots.ocr-1.5"),
        Stub("opendatalab/MinerU2.5-2509-1.2B"),
        Stub("nanonets/Nanonets-OCR2-3B"),
    ]
    fast, heavy = split_cascade_tiers(default_like)

    assert [b.model_id for b in fast] == [
        "opendatalab/MinerU2.5-2509-1.2B",
        "nanonets/Nanonets-OCR2-3B",
    ]
    assert [b.model_id for b in heavy] == [
        "allenai/olmOCR-2-7B-1025",
        "PaddlePaddle/PaddleOCR-VL-1.5",
        "kristaller486/dots.ocr-1.5",
    ]

    # Explicit fast_count overrides tier heuristic.
    fast_custom, heavy_custom = split_cascade_tiers([Stub("a"), Stub("b"), Stub("c")], fast_count=1)
    assert [b.model_id for b in fast_custom] == ["a"]
    assert [b.model_id for b in heavy_custom] == ["b", "c"]


def test_line_needs_escalation_handles_easy_disagreed_uncertain_and_fallback_cases():
    confident = [TokenConfidence(-0.01, margin=6.0, entropy=0.02)] * 2
    uncertain = [
        TokenConfidence(-0.01, margin=6.0, entropy=0.02),
        TokenConfidence(-0.65, margin=0.12, entropy=1.10),
    ]

    # Easy agreed confident line -> skip heavy tier.
    easy = [
        build_transcript("fast-a", "John Fenwick", token_confidences=confident),
        build_transcript("fast-b", "John Fenwick", token_confidences=confident),
    ]
    assert line_needs_escalation(easy) is False

    # Disagreement between fast models -> escalate.
    disagreed = [
        build_transcript("fast-a", "John Fenwick", token_confidences=confident),
        build_transcript("fast-b", "John Renwick", token_confidences=confident),
    ]
    assert line_needs_escalation(disagreed) is True

    # Unanimous fast models with low logprob margin -> escalate (breaks correlated blindness).
    correlated = [
        build_transcript("fast-a", "John Renwick", token_confidences=uncertain),
        build_transcript("fast-b", "John Renwick", token_confidences=uncertain),
    ]
    assert line_needs_escalation(correlated) is True

    # Single fast model without logprobs cannot self-certify -> escalate.
    assert line_needs_escalation([build_transcript("fast-a", "John Fenwick")]) is True

    # Single fast model with confident logprobs -> skip heavy tier.
    assert (
        line_needs_escalation([build_transcript("fast-a", "John Fenwick", token_confidences=confident)])
        is False
    )

    # Empty noise band agreed empty by fast tier -> skip heavy tier.
    assert (
        line_needs_escalation([build_transcript("fast-a", ""), build_transcript("fast-b", "")]) is False
    )


def test_crop_cascade_segments_lines_and_skips_heavy_tier_on_easy_lines(tmp_path):
    folder = tmp_path / "book"
    folder.mkdir()
    page_path = _synthetic_page(folder / "p001.png", lines=4, width=1000, height=900)
    workspace = folder / ".manyhands"
    out_root = folder / "out"

    confident = [TokenConfidence(-0.01, margin=6.0, entropy=0.02)] * 2
    uncertain = [
        TokenConfidence(-0.01, margin=6.0, entropy=0.02),
        TokenConfidence(-0.65, margin=0.10, entropy=1.15),
    ]
    events: list[str] = []

    class LineStub:
        def __init__(self, model_id: str, responses: dict[int, tuple[str, list[TokenConfidence] | None]]):
            self.model_id = model_id
            self.responses = responses
            self.seen_sizes: list[tuple[int, int]] = []
            self.seen_lines: list[int] = []

        def transcribe(self, image_path: Path) -> Transcript:
            line_idx = int(image_path.stem.rsplit("line-", 1)[1])
            with Image.open(image_path) as crop:
                self.seen_sizes.append(crop.size)
            self.seen_lines.append(line_idx)
            events.append(f"{self.model_id}:line-{line_idx}")
            text, confs = self.responses[line_idx]
            return build_transcript(self.model_id, text, seconds=0.1, token_confidences=confs)

        def release(self) -> None:
            events.append(f"{self.model_id}:release")

    fast_a = LineStub(
        "opendatalab/MinerU2.5-2509-1.2B",
        {
            0: ("First line", confident),
            1: ("John Fenwick", confident),
            2: ("Third Renwick", uncertain),
            3: ("Fourth line", confident),
        },
    )
    fast_b = LineStub(
        "nanonets/Nanonets-OCR2-3B",
        {
            0: ("First line", confident),
            1: ("John Renwick", confident),  # disagrees with fast_a
            2: ("Third Renwick", uncertain),  # agrees with fast_a, but low logprob margin!
            3: ("Fourth line", confident),
        },
    )
    heavy_dots = LineStub(
        "kristaller486/dots.ocr-1.5",
        {
            0: ("SHOULD NOT RUN", confident),
            1: ("John Fenwick", confident),
            2: ("Third Fenwick", confident),
            3: ("SHOULD NOT RUN", confident),
        },
    )

    results = run_folder(
        folder,
        [heavy_dots, fast_a, fast_b],
        out_root,
        workspace,
        mode="crop-cascade",
    )

    assert len(results) == 1
    result = results[0]
    assert result.cascade is not None
    assert result.cascade.lines_total == 4
    assert result.cascade.lines_escalated == 2
    assert result.cascade.lines_skipped == 2
    assert result.cascade.escalated_line_indices == [1, 2]
    assert result.cascade.heavy_calls_made == 2
    assert result.cascade.heavy_calls_saved == 2

    # Heavy dots.ocr-1.5 ONLY ran on escalated lines 1 and 2, NEVER on easy lines 0 and 3.
    assert fast_a.seen_lines == [0, 1, 2, 3]
    assert fast_b.seen_lines == [0, 1, 2, 3]
    assert heavy_dots.seen_lines == [1, 2]

    # Every image passed to heavy_dots was a compact line crop, far smaller than the full page.
    assert all(h < 200 and w <= 1000 for w, h in heavy_dots.seen_sizes)

    # Backend-major order with release between every model so VRAM is never shared.
    assert events.index("opendatalab/MinerU2.5-2509-1.2B:release") < events.index(
        "nanonets/Nanonets-OCR2-3B:line-0"
    )
    assert events.index("nanonets/Nanonets-OCR2-3B:release") < events.index(
        "kristaller486/dots.ocr-1.5:line-1"
    )
    assert events[-1] == "kristaller486/dots.ocr-1.5:release"

    # Artifacts are written and agreement.json records cascade telemetry & uncertainty.
    payload = json.loads((out_root / page_path.stem / "agreement.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "crop-cascade"
    assert payload["cascade"]["lines_escalated"] == 2
    assert payload["cascade"]["heavy_calls_saved"] == 2
    assert all("uncertainty" in slot for slot in payload["slots"])
    assert (out_root / page_path.stem / "report.html").is_file()

    # Re-running with reuse=True reads every line transcript from cache with 0 model calls.
    fast_a.seen_lines.clear()
    fast_b.seen_lines.clear()
    heavy_dots.seen_lines.clear()
    again = run_crop_cascade_pages(
        [(page_path.name, page_path)],
        [heavy_dots, fast_a, fast_b],
        workspace,
        reuse=True,
    )
    assert fast_a.seen_lines == []
    assert fast_b.seen_lines == []
    assert heavy_dots.seen_lines == []
    assert [s.consensus for s in again[0].ballot.slots] == [
        s.consensus for s in result.ballot.slots
    ]


def test_crop_cascade_never_loads_heavy_tier_when_all_lines_are_easy(tmp_path):
    page_path = _synthetic_page(tmp_path / "easy.png", lines=2)
    workspace = tmp_path / ".manyhands"
    confident = [TokenConfidence(-0.01, margin=7.0, entropy=0.01)] * 2

    class CountingStub:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id
            self.calls = 0
            self.released = 0

        def transcribe(self, image_path: Path) -> Transcript:
            self.calls += 1
            return build_transcript(self.model_id, "clean line", token_confidences=confident)

        def release(self) -> None:
            self.released += 1

    fast_a = CountingStub("fast-a")
    fast_b = CountingStub("fast-b")
    heavy = CountingStub("heavy-c")

    results = run_crop_cascade_pages(
        [(page_path.name, page_path)],
        [fast_a, fast_b, heavy],
        workspace,
    )

    assert fast_a.calls == 2
    assert fast_b.calls == 2
    assert heavy.calls == 0
    assert heavy.released == 0
    assert results[0].cascade is not None
    assert results[0].cascade.lines_escalated == 0
    assert results[0].cascade.heavy_calls_saved == 2
    assert results[0].flagged == 0


def test_crop_cascade_handles_blank_page_without_calling_models(tmp_path):
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (600, 400), "white").save(blank_path)
    calls: list[str] = []

    class NoCall:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def transcribe(self, image_path: Path) -> Transcript:
            calls.append(image_path.name)
            return build_transcript(self.model_id, "nope")

        def release(self) -> None:
            pass

    results = run_crop_cascade_pages(
        [("blank.png", blank_path)],
        [NoCall("fast-a"), NoCall("heavy-b")],
        tmp_path / ".manyhands",
    )

    assert calls == []
    assert results[0].blank is True
    assert results[0].ballot.slots == []


def test_run_folder_rejects_unknown_mode(folder):
    backends, _ = resolve_backends(STUBS, folder / ".manyhands")
    with pytest.raises(PipelineError, match="unknown mode"):
        run_folder(folder, backends, folder / "out", folder / ".manyhands", mode="bogus")


def test_crop_cascade_cache_keys_include_geometry_and_invalidate_on_box_change(tmp_path, monkeypatch):
    from manyhands import pipeline
    from manyhands.layout import Band, LineCrop

    page_path = _synthetic_page(tmp_path / "geom.png", lines=1, width=600, height=300)
    workspace = tmp_path / ".manyhands"
    img_a = Image.new("RGB", (400, 60), "white")
    img_b = Image.new("RGB", (420, 60), "white")
    crop_sets = [
        [LineCrop(index=0, band=Band(50, 50, 400, 40), crop_box=(34, 42, 466, 98), image=img_a)],
        [LineCrop(index=0, band=Band(50, 50, 400, 40), crop_box=(20, 30, 480, 110), image=img_b)],
    ]
    call_idx = {"n": 0}

    def fake_segment(_page):
        selected = crop_sets[call_idx["n"]]
        call_idx["n"] += 1
        return selected

    monkeypatch.setattr(pipeline, "segment_line_crops", fake_segment)
    confident = [TokenConfidence(-0.01, margin=6.0, entropy=0.02)] * 3

    class CountingStub:
        def __init__(self, model_id: str, word: str) -> None:
            self.model_id = model_id
            self.word = word
            self.calls = 0

        def transcribe(self, _image_path: Path) -> Transcript:
            self.calls += 1
            return build_transcript(self.model_id, self.word, token_confidences=confident)

        def release(self) -> None:
            pass

    fast_a = CountingStub("fast-a", "Alpha one two")
    fast_b = CountingStub("fast-b", "Beta one two")
    heavy_c = CountingStub("heavy-c", "Alpha one two")

    run_crop_cascade_pages(
        [(page_path.name, page_path)], [fast_a, fast_b, heavy_c], workspace, reuse=True
    )
    assert fast_a.calls == 1
    assert fast_b.calls == 1
    assert heavy_c.calls == 1

    # Changed crop_box must miss the stale cache and re-transcribe both Stage 1 and Stage 2.
    fast_a.word = "Gamma one two"
    fast_b.word = "Delta one two"
    heavy_c.word = "Gamma one two"
    results = run_crop_cascade_pages(
        [(page_path.name, page_path)], [fast_a, fast_b, heavy_c], workspace, reuse=True
    )
    assert fast_a.calls == 2
    assert fast_b.calls == 2
    assert heavy_c.calls == 2
    assert [s.consensus for s in results[0].ballot.slots] == ["Gamma", "one", "two"]

    cached_files = sorted(p.stem for p in (workspace / "transcripts" / "fast-a").glob("*.json"))
    assert cached_files == ["geom__line-0000_20-30-480-110", "geom__line-0000_34-42-466-98"]
    heavy_cached = sorted(p.stem for p in (workspace / "transcripts" / "heavy-c").glob("*.json"))
    assert heavy_cached == ["geom__line-0000_20-30-480-110", "geom__line-0000_34-42-466-98"]


def test_crop_cascade_emits_on_transcript_live_per_model_page(tmp_path):
    p1 = _synthetic_page(tmp_path / "p001.png", lines=1, width=600, height=300)
    p2 = _synthetic_page(tmp_path / "p002.png", lines=1, width=600, height=300)
    workspace = tmp_path / ".manyhands"
    confident = [TokenConfidence(-0.01, margin=6.0, entropy=0.02)]
    events: list[str] = []

    class LiveStub:
        def __init__(self, model_id: str, word: str) -> None:
            self.model_id = model_id
            self.word = word

        def transcribe(self, image_path: Path) -> Transcript:
            events.append(f"run:{self.model_id}:{image_path.stem.split('__')[0]}")
            return build_transcript(self.model_id, self.word, token_confidences=confident)

        def release(self) -> None:
            events.append(f"release:{self.model_id}")

    fast_a = LiveStub("fast-a", "Fenwick")
    fast_b = LiveStub("fast-b", "Renwick")
    heavy_c = LiveStub("heavy-c", "Fenwick")

    run_crop_cascade_pages(
        [(p1.name, p1), (p2.name, p2)],
        [fast_a, fast_b, heavy_c],
        workspace,
        on_transcript=lambda page_name, t: events.append(f"cb:{t.backend}:{page_name}"),
    )

    assert events.index("cb:fast-a:p001.png") < events.index("run:fast-a:p002")
    assert events.index("cb:fast-a:p002.png") < events.index("release:fast-a")
    assert events.index("cb:fast-b:p001.png") < events.index("run:fast-b:p002")
    assert events.index("cb:fast-b:p002.png") < events.index("release:fast-b")
    assert events.index("cb:heavy-c:p001.png") < events.index("run:heavy-c:p002")
    assert events.index("cb:heavy-c:p002.png") < events.index("release:heavy-c")


def test_cache_transcript_writes_atomically_and_cleans_up_on_failure(tmp_path, monkeypatch):
    from manyhands import backends, pipeline

    workspace = tmp_path / ".manyhands"
    first = build_transcript("atomic-model", "original reading")
    cache_transcript(first, "p001", workspace)
    directory = backends.cache_dir(workspace, "atomic-model")
    target = directory / "p001.json"
    original_content = target.read_text(encoding="utf-8")
    assert list(directory.glob("*.tmp")) == []

    def boom(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        cache_transcript(build_transcript("atomic-model", "partial write"), "p001", workspace)

    assert target.read_text(encoding="utf-8") == original_content
    assert list(directory.glob("*.tmp")) == []
