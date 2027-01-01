"""Walking a folder, running the ensemble over every page, and writing the artifacts."""

from __future__ import annotations

import json
import os
import statistics
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from manyhands import report
from manyhands.align import align
from manyhands.backends import (
    BackendLike,
    Transcript,
    cache_dir,
    model_tier,
    read_cached,
    repetition_ratio,
)
from manyhands.layout import LineCrop, detect_bands, place_line_slots, place_slots, segment_line_crops
from manyhands.text import Token, plural
from manyhands.vote import (
    Ballot,
    Slot,
    group_by_line,
    render_consensus,
    tally,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_SUFFIXES = {".pdf"}

#: A backend whose token count exceeds this multiple of the page median is not reading
#: the same page as the others, so it is dropped from the vote.
OUTLIER_RATIO = 3.0

#: And one under this share of the median stopped somewhere down the page, so its silence
#: over the rest is not a disagreement either.
THIN_RATIO = 1 / 3

#: Above this share of looped n-grams the transcript is a hallucination, not a reading.
REPETITION_CUTOFF = 0.5

#: A page where every backend read at most this many tokens is treated as blank.
BLANK_TOKENS = 2

#: Below this many usable backends the outlier rules are suspended; there is nothing to
#: compare against and dropping one would leave no vote at all.
MIN_VOTERS = 3

#: Supported transcription execution modes.
PIPELINE_MODES: tuple[str, ...] = ("page", "crop-cascade")

#: Default uncertainty cutoff in ``crop-cascade`` mode above which a line crop is
#: escalated from the fast tier to the heavy tier.
CASCADE_ESCALATION_THRESHOLD = 0.25


@dataclass(slots=True)
class CascadeStats:
    """Telemetry recorded for one page processed in ``crop-cascade`` mode."""

    mode: str = "crop-cascade"
    lines_total: int = 0
    lines_escalated: int = 0
    lines_skipped: int = 0
    fast_backends: list[str] = field(default_factory=list)
    heavy_backends: list[str] = field(default_factory=list)
    escalated_line_indices: list[int] = field(default_factory=list)
    heavy_calls_made: int = 0
    heavy_calls_saved: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary for ``agreement.json``."""
        return {
            "lines_total": self.lines_total,
            "lines_escalated": self.lines_escalated,
            "lines_skipped": self.lines_skipped,
            "fast_backends": list(self.fast_backends),
            "heavy_backends": list(self.heavy_backends),
            "escalated_line_indices": list(self.escalated_line_indices),
            "heavy_calls_made": self.heavy_calls_made,
            "heavy_calls_saved": self.heavy_calls_saved,
        }


@dataclass(slots=True)
class PageResult:
    """Everything one page produced.

    :param name: The page's original file name.
    :param stem: The page's slug, used for the output folder and the cache.
    :param image_path: Path to the image actually transcribed.
    :param ballot: The voted page.
    :param transcripts: Every transcript, including the failed and dropped ones.
    :param dropped: Backend name to the reason it was kept out of the vote.
    :param blank: True when every backend read the page as empty.
    :param out_dir: Folder the artifacts were written to.
    :param cascade: Cascade telemetry when run in ``crop-cascade`` mode, else ``None``.
    """

    name: str
    stem: str
    image_path: Path
    ballot: Ballot
    transcripts: list[Transcript]
    dropped: dict[str, str] = field(default_factory=dict)
    blank: bool = False
    out_dir: Path | None = None
    cascade: CascadeStats | None = None

    @property
    def flagged(self) -> int:
        """Return the number of slots the backends did not agree on."""
        return sum(1 for slot in self.ballot.slots if slot.flagged)


class PipelineError(RuntimeError):
    """Raised for input problems the user needs to fix before a run can start."""


def discover_pages(folder: Path, workspace: Path) -> list[tuple[str, Path]]:
    """Find every page in a folder, rasterising PDFs into the workspace.

    :param folder: Folder of page images and/or PDFs.
    :param workspace: The ``.manyhands`` workspace, used to hold rasterised PDF pages.
    :returns: ``(display name, image path)`` pairs in a stable order.
    :raises PipelineError: If the folder is missing or holds nothing readable.
    """
    if not folder.exists():
        message = f"no such folder: {folder}"
        raise PipelineError(message)
    if not folder.is_dir():
        message = f"not a folder: {folder}"
        raise PipelineError(message)

    pages: list[tuple[str, Path]] = []
    for path in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.casefold()
        if suffix in IMAGE_SUFFIXES:
            pages.append((path.name, path))
        elif suffix in PDF_SUFFIXES:
            pages.extend(rasterise_pdf(path, workspace / "pdf-pages"))

    if not pages:
        wanted = ", ".join(sorted(IMAGE_SUFFIXES | PDF_SUFFIXES))
        message = f"{folder} holds no pages. manyhands reads: {wanted}"
        raise PipelineError(message)
    return pages


def rasterise_pdf(pdf_path: Path, out_dir: Path, *, dpi: int = 300) -> list[tuple[str, Path]]:
    """Render a PDF to one PNG per page, skipping pages already rendered.

    :raises PipelineError: If the PDF cannot be opened.
    """
    try:
        import pypdfium2
    except ImportError as exc:  # pragma: no cover - pypdfium2 is a hard dependency
        message = "reading PDFs needs pypdfium2: pip install pypdfium2"
        raise PipelineError(message) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        document = pypdfium2.PdfDocument(pdf_path)
    except Exception as exc:  # noqa: BLE001 - pypdfium2 raises several unrelated types
        message = f"cannot read {pdf_path.name}: {exc}"
        raise PipelineError(message) from exc

    pages: list[tuple[str, Path]] = []
    try:
        for index in range(len(document)):
            target = out_dir / f"{pdf_path.stem}-p{index + 1:04d}.png"
            if not target.is_file():
                page = document[index]
                page.render(scale=dpi / 72).to_pil().save(target)
            pages.append((f"{pdf_path.name}#{index + 1}", target))
    finally:
        document.close()
    return pages


def transcribe_pages(
    pages: Sequence[tuple[str, Path]],
    backends: Sequence[BackendLike],
    workspace: Path,
    *,
    reuse: bool = True,
    on_transcript: Callable[[str, Transcript], None] | None = None,
) -> list[list[Transcript]]:
    """Transcribe every page with every backend, one model at a time.

    Backend-major order, not page-major: the default five-model ensemble does not fit in
    24 GB of VRAM together, so each model is loaded, run over the whole folder, and
    released before the next one loads. Every transcript is cached the moment it lands
    and a cached page is not read again, so a run killed halfway resumes for free.

    :param pages: ``(display name, image path)`` pairs.
    :param backends: Resolved backends, in rank order.
    :param workspace: The ``.manyhands`` workspace holding the transcript cache.
    :param reuse: Set False to re-transcribe pages that are already in the cache.
    :param on_transcript: Called with ``(page name, transcript)`` as each one lands.
    :returns: One list of transcripts per page, in backend rank order.
    """
    per_page: list[list[Transcript]] = [[] for _ in pages]
    for backend in backends:
        directory = cache_dir(workspace, backend.model_id)
        try:
            for index, (name, image_path) in enumerate(pages):
                transcript = read_cached(directory, image_path.stem) if reuse else None
                if transcript is None:
                    transcript = backend.transcribe(image_path)
                    if transcript.ok:
                        cache_transcript(transcript, image_path.stem, workspace)
                else:
                    # The vote labels backends by what the user asked for, not by whatever
                    # name the cache file was written under.
                    transcript.backend = backend.model_id
                per_page[index].append(transcript)
                if on_transcript is not None:
                    on_transcript(name, transcript)
        finally:
            backend.release()
    return per_page


def vote_page(
    name: str,
    image_path: Path,
    transcripts: Sequence[Transcript],
    *,
    glossary: dict[str, str] | None = None,
    image: Image.Image | None = None,
    uncertainty_threshold: float | None = None,
    families: Mapping[str, str] | None = None,
    calibrate: bool = False,
) -> PageResult:
    """Align, vote and locate one page from transcripts that are already in hand.

    Backend failures are recorded, never raised: a page with one model down is still
    worth reading with the rest.
    """
    usable, dropped = _select_voters(list(transcripts))

    columns = align([transcript.tokens for transcript in usable])
    ballot = tally(
        columns,
        [transcript.backend for transcript in usable],
        glossary=glossary,
        families=families,
        uncertainty_threshold=uncertainty_threshold,
        calibrate=calibrate,
    )
    blank = bool(usable) and all(len(transcript.tokens) <= BLANK_TOKENS for transcript in usable)
    if blank:
        ballot = Ballot(slots=[], backends=ballot.backends, blank=True)

    if not blank and ballot.slots:
        _locate_slots(ballot.slots, image_path, image=image)

    return PageResult(
        name=name,
        stem=image_path.stem,
        image_path=image_path,
        ballot=ballot,
        transcripts=list(transcripts),
        dropped=dropped,
        blank=blank,
    )


def split_cascade_tiers(
    backends: Sequence[BackendLike],
    *,
    fast_count: int | None = None,
) -> tuple[list[BackendLike], list[BackendLike]]:
    """Split backends into a fast tier and a heavy escalation tier for ``crop-cascade`` mode.

    When ``fast_count`` is omitted and the ensemble mixes known fast and heavy models,
    known heavy models (such as ``olmOCR-2-7B``, ``PaddleOCR-VL-1.5`` and ``dots.ocr-1.5``)
    are placed in the heavy tier while lighter models run first. Otherwise the ensemble is
    partitioned in order so at least half of a 3+ model ensemble forms the fast tier.
    """
    ordered = list(backends)
    if len(ordered) <= 1:
        return ordered, []
    if fast_count is not None:
        cutoff = max(1, min(fast_count, len(ordered) - 1))
        return ordered[:cutoff], ordered[cutoff:]

    known_fast = [b for b in ordered if model_tier(b.model_id) == "fast"]
    known_heavy = [b for b in ordered if model_tier(b.model_id) == "heavy"]
    if known_fast and known_heavy:
        fast = [b for b in ordered if model_tier(b.model_id) != "heavy"]
        heavy = known_heavy
        return fast, heavy

    cutoff = 1 if len(ordered) == 2 else max(2, len(ordered) // 2)
    cutoff = min(cutoff, len(ordered) - 1)
    return ordered[:cutoff], ordered[cutoff:]


def _reline_tokens(tokens: Sequence[Token], line_index: int) -> list[Token]:
    """Pin every token from a single line crop onto ``line_index``."""
    return [
        Token(
            text=token.text,
            line=line_index,
            start=token.start,
            end=token.end,
            confidence=token.confidence,
        )
        for token in tokens
    ]


def line_needs_escalation(
    transcripts: Sequence[Transcript],
    *,
    threshold: float = CASCADE_ESCALATION_THRESHOLD,
    families: Mapping[str, str] | None = None,
) -> bool:
    """Return True when a line crop's fast-tier readings are uncertain and need heavy models."""
    if not transcripts:
        return True
    if any(not transcript.ok for transcript in transcripts):
        return True
    non_empty = [transcript for transcript in transcripts if transcript.tokens]
    if not non_empty:
        return False
    if len(non_empty) < len(transcripts):
        return True

    usable, dropped = _select_voters(list(transcripts))
    if not usable or dropped:
        return True

    has_logprobs = any(
        token.confidence is not None for transcript in usable for token in transcript.tokens
    )
    if len(usable) == 1 and not has_logprobs:
        return True

    columns = align([_reline_tokens(transcript.tokens, 0) for transcript in usable])
    ballot = tally(
        columns,
        [transcript.backend for transcript in usable],
        families=families,
        uncertainty_threshold=threshold,
        calibrate=True,
    )
    for slot in ballot.slots:
        if slot.agreement < 1.0:
            return True
        if slot.uncertainty is not None and slot.uncertainty >= threshold:
            return True
    return False


def _materialize_page_crops(
    image_path: Path, workspace: Path
) -> list[tuple[LineCrop, Path]]:
    """Segment one page into compact line crops and write them to the workspace cache."""
    try:
        with Image.open(image_path) as page:
            crops = segment_line_crops(page)
    except (OSError, UnidentifiedImageError, ValueError):
        return []
    if not crops:
        return []
    crop_dir = workspace / "crops" / image_path.stem
    crop_dir.mkdir(parents=True, exist_ok=True)
    materialized: list[tuple[LineCrop, Path]] = []
    for crop in crops:
        crop_path = crop_dir / f"{image_path.stem}__line-{crop.index:04d}.png"
        crop.image.save(crop_path, format="PNG")
        materialized.append((crop, crop_path))
    return materialized


def _line_stem(image_path: Path, crop: LineCrop) -> str:
    """Build a cache stem incorporating crop box geometry."""
    left, top, right, bottom = crop.crop_box
    return f"{image_path.stem}__line-{crop.index:04d}_{left}-{top}-{right}-{bottom}"


def _transcribe_line_cached(
    backend: BackendLike,
    directory: Path,
    workspace: Path,
    image_path: Path,
    crop: LineCrop,
    crop_path: Path,
    *,
    reuse: bool,
) -> Transcript:
    """Return a line crop's transcript, reusing a geometry-matched cache entry when allowed."""
    stem = _line_stem(image_path, crop)
    transcript = read_cached(directory, stem) if reuse else None
    if transcript is None:
        transcript = backend.transcribe(crop_path)
        if transcript.ok:
            cache_transcript(transcript, stem, workspace)
    else:
        transcript.backend = backend.model_id
    return transcript


def _summarize_backend_page(
    backend_id: str,
    crops: Sequence[tuple[LineCrop, Path]],
    page_line_map: Mapping[int, Mapping[str, Transcript]],
    *,
    is_heavy: bool,
    lines_escalated: int,
) -> Transcript:
    """Collapse one backend's line-crop transcripts on a page into a summary transcript."""
    lines_total = len(crops)
    lines_skipped = lines_total - lines_escalated
    collected = [
        page_line_map[crop.index][backend_id]
        for crop, _ in crops
        if backend_id in page_line_map[crop.index]
    ]
    ok_lines = [t for t in collected if t.ok]
    failed_lines = [t for t in collected if not t.ok]
    total_seconds = sum(t.seconds for t in collected)
    merged_lines: list[str] = []
    merged_tokens: list[Token] = []
    for crop, _ in crops:
        t = page_line_map[crop.index].get(backend_id)
        if t is None or not t.ok:
            continue
        line_text = " ".join(t.lines).strip()
        if line_text:
            merged_lines.append(line_text)
            merged_tokens.extend(_reline_tokens(t.tokens, crop.index))

    notes: list[str] = []
    if is_heavy:
        if lines_escalated == 0:
            notes.append(
                f"crop-cascade: skipped all {plural(lines_total, 'line')} "
                "(resolved by fast tier)"
            )
        else:
            notes.append(
                f"crop-cascade: ran on {lines_escalated}/{lines_total} escalated "
                f"{'line' if lines_total == 1 else 'lines'} "
                f"(skipped {lines_skipped} easy)"
            )
    if failed_lines and not ok_lines:
        summary_transcript = Transcript.failed(
            backend_id,
            failed_lines[0].error or "backend failed",
            seconds=total_seconds,
        )
        summary_transcript.notes.extend(notes)
        return summary_transcript
    if failed_lines:
        notes.append(
            f"failed on {plural(len(failed_lines), 'line')}: {failed_lines[0].error}"
        )
    return Transcript(
        backend=backend_id,
        raw="\n".join(merged_lines),
        lines=merged_lines,
        tokens=merged_tokens,
        seconds=total_seconds,
        notes=notes,
    )


def run_crop_cascade_pages(
    pages: Sequence[tuple[str, Path]],
    backends: Sequence[BackendLike],
    workspace: Path,
    *,
    glossary: dict[str, str] | None = None,
    reuse: bool = True,
    uncertainty_threshold: float | None = None,
    escalation_threshold: float | None = None,
    fast_count: int | None = None,
    families: Mapping[str, str] | None = None,
    on_transcript: Callable[[str, Transcript], None] | None = None,
) -> list[PageResult]:
    """Transcribe and vote pages via ink-segmented line crops and speculative escalation.

    Each page is segmented into horizontal ink line bands before VLM inference. Fast-tier
    backends run backend-major over all line crops (releasing VRAM between models). Only
    lines whose fast-tier voters disagree or exceed ``escalation_threshold`` are escalated
    to heavy-tier backends, which also run backend-major on compact line crops only.
    """
    esc_threshold = (
        escalation_threshold
        if escalation_threshold is not None
        else (uncertainty_threshold if uncertainty_threshold is not None else CASCADE_ESCALATION_THRESHOLD)
    )
    fast_backends, heavy_backends = split_cascade_tiers(backends, fast_count=fast_count)
    fast_ids = [b.model_id for b in fast_backends]
    heavy_ids = [b.model_id for b in heavy_backends]
    ordered_ids = [b.model_id for b in backends]

    page_crops: list[list[tuple[LineCrop, Path]]] = [
        _materialize_page_crops(image_path, workspace) for _, image_path in pages
    ]

    # page_index -> line_index -> {backend_id: Transcript}
    line_transcripts: list[dict[int, dict[str, Transcript]]] = [
        {crop.index: {} for crop, _ in crops} for crops in page_crops
    ]
    backend_page_transcripts: dict[tuple[int, str], Transcript] = {}

    # Stage 1: Fast tier over every segmented line crop, one model at a time.
    for backend in fast_backends:
        directory = cache_dir(workspace, backend.model_id)
        try:
            for page_idx, (name, image_path) in enumerate(pages):
                for crop, crop_path in page_crops[page_idx]:
                    line_transcripts[page_idx][crop.index][backend.model_id] = _transcribe_line_cached(
                        backend, directory, workspace, image_path, crop, crop_path, reuse=reuse
                    )
                summary = _summarize_backend_page(
                    backend.model_id,
                    page_crops[page_idx],
                    line_transcripts[page_idx],
                    is_heavy=False,
                    lines_escalated=len(page_crops[page_idx]),
                )
                backend_page_transcripts[(page_idx, backend.model_id)] = summary
                if on_transcript is not None:
                    on_transcript(name, summary)
        finally:
            backend.release()

    # Decide which line crops need escalation to the heavy tier.
    escalated_by_page: list[list[tuple[LineCrop, Path]]] = [[] for _ in pages]
    for page_idx, crops in enumerate(page_crops):
        for crop, crop_path in crops:
            fast_results = [
                line_transcripts[page_idx][crop.index][backend_id]
                for backend_id in fast_ids
                if backend_id in line_transcripts[page_idx][crop.index]
            ]
            if heavy_backends and line_needs_escalation(
                fast_results, threshold=esc_threshold, families=families
            ):
                escalated_by_page[page_idx].append((crop, crop_path))

    # Stage 2: Heavy tier over ONLY escalated line crops, one model at a time.
    has_escalated = any(escalated_by_page)
    for backend in heavy_backends:
        directory = cache_dir(workspace, backend.model_id)
        try:
            for page_idx, (name, image_path) in enumerate(pages):
                targets = escalated_by_page[page_idx]
                if has_escalated:
                    for crop, crop_path in targets:
                        line_transcripts[page_idx][crop.index][backend.model_id] = _transcribe_line_cached(
                            backend, directory, workspace, image_path, crop, crop_path, reuse=reuse
                        )
                summary = _summarize_backend_page(
                    backend.model_id,
                    page_crops[page_idx],
                    line_transcripts[page_idx],
                    is_heavy=True,
                    lines_escalated=len(targets),
                )
                backend_page_transcripts[(page_idx, backend.model_id)] = summary
                if on_transcript is not None:
                    on_transcript(name, summary)
        finally:
            if has_escalated:
                backend.release()

    # Assemble per-page ballots, exact line-band bounding boxes, and summaries.
    results: list[PageResult] = []
    for page_idx, (name, image_path) in enumerate(pages):
        crops = page_crops[page_idx]
        escalated_indices = [crop.index for crop, _ in escalated_by_page[page_idx]]
        lines_total = len(crops)
        lines_escalated = len(escalated_indices)
        lines_skipped = lines_total - lines_escalated
        stats = CascadeStats(
            lines_total=lines_total,
            lines_escalated=lines_escalated,
            lines_skipped=lines_skipped,
            fast_backends=list(fast_ids),
            heavy_backends=list(heavy_ids),
            escalated_line_indices=list(escalated_indices),
            heavy_calls_made=lines_escalated * len(heavy_ids),
            heavy_calls_saved=lines_skipped * len(heavy_ids),
        )
        page_transcripts = [
            backend_page_transcripts[(page_idx, backend_id)] for backend_id in ordered_ids
        ]

        if not crops:
            results.append(
                PageResult(
                    name=name,
                    stem=image_path.stem,
                    image_path=image_path,
                    ballot=Ballot(slots=[], backends=list(ordered_ids), blank=True),
                    transcripts=page_transcripts,
                    dropped={},
                    blank=True,
                    cascade=stats,
                )
            )
            continue

        all_slots: list[Slot] = []
        participating: set[str] = set()
        page_dropped: dict[str, str] = {}
        for crop, _ in crops:
            line_map = line_transcripts[page_idx][crop.index]
            ordered_line = [
                line_map[backend_id]
                for backend_id in ordered_ids
                if backend_id in line_map
            ]
            usable, line_dropped = _select_voters(ordered_line)
            for backend_id, reason in line_dropped.items():
                page_dropped.setdefault(backend_id, reason)
            if not usable:
                continue
            participating.update(t.backend for t in usable)
            streams = [_reline_tokens(t.tokens, crop.index) for t in usable]
            columns = align(streams)
            line_ballot = tally(
                columns,
                [t.backend for t in usable],
                glossary=glossary,
                families=families,
                uncertainty_threshold=uncertainty_threshold,
                calibrate=True,
            )
            if not line_ballot.slots:
                continue
            boxes = place_line_slots(
                [[slot.consensus or " " for slot in line_ballot.slots]],
                [crop.band],
            )[0]
            for slot, box in zip(line_ballot.slots, boxes, strict=True):
                slot.index = len(all_slots)
                slot.line = crop.index
                slot.bbox = box
                all_slots.append(slot)

        active_backends = [b for b in ordered_ids if b in participating]
        # Only report a backend as dropped at page level if it never voted on any line.
        page_dropped = {b: r for b, r in page_dropped.items() if b not in participating}
        blank = len(all_slots) <= BLANK_TOKENS and bool(active_backends or all(
            not t.tokens for t in page_transcripts if t.ok
        ))
        if blank:
            ballot = Ballot(slots=[], backends=active_backends, blank=True)
        else:
            ballot = Ballot(slots=all_slots, backends=active_backends, blank=not all_slots)

        results.append(
            PageResult(
                name=name,
                stem=image_path.stem,
                image_path=image_path,
                ballot=ballot,
                transcripts=page_transcripts,
                dropped=page_dropped,
                blank=blank,
                cascade=stats,
            )
        )
    return results


def _select_voters(transcripts: list[Transcript]) -> tuple[list[Transcript], dict[str, str]]:
    """Return the transcripts that vote, and why each of the others does not."""
    dropped: dict[str, str] = {
        transcript.backend: transcript.error or "backend failed"
        for transcript in transcripts
        if not transcript.ok
    }
    alive = [transcript for transcript in transcripts if transcript.ok]
    if any(transcript.tokens for transcript in alive):
        # A backend that returned nothing where the others found text has failed at the page,
        # whatever its exit status. Its silence would otherwise dissent from every word.
        for transcript in alive:
            if not transcript.tokens:
                dropped[transcript.backend] = "dropped from the vote: returned no text"
        alive = [transcript for transcript in alive if transcript.tokens]
    if len(alive) < MIN_VOTERS:
        return alive, dropped

    counts = [len(transcript.tokens) for transcript in alive]
    median = statistics.median(counts)
    kept: list[Transcript] = []
    for transcript in alive:
        count = len(transcript.tokens)
        looped = repetition_ratio(transcript.tokens)
        if looped > REPETITION_CUTOFF:
            dropped[transcript.backend] = (
                f"dropped from the vote: {looped:.0%} of the transcript is a repeated phrase, "
                "which is what a hallucination loop looks like"
            )
            continue
        if median > 0 and not median * THIN_RATIO <= count <= median * OUTLIER_RATIO:
            dropped[transcript.backend] = (
                f"dropped from the vote: returned {plural(count, 'token')} "
                f"against a page median of {median:.0f}, so it was not reading the same page "
                "as the others"
            )
            continue
        kept.append(transcript)

    if len(kept) < MIN_VOTERS:
        # Dropping would leave too few voters to mean anything, so keep everyone and say so.
        for transcript in alive:
            if transcript.backend in dropped:
                transcript.notes.append(
                    "kept in the vote despite looking like an outlier: too few backends left"
                )
                dropped.pop(transcript.backend, None)
        return alive, dropped
    return kept, dropped


def _locate_slots(slots: list[Slot], image_path: Path, *, image: Image.Image | None = None) -> None:
    """Attach an estimated bounding box to every slot, in place."""
    try:
        if image is not None:
            bands = detect_bands(image)
        else:
            with Image.open(image_path) as page:
                bands = detect_bands(page)
    except (OSError, UnidentifiedImageError, ValueError):
        return
    if not bands:
        return

    ordered = group_by_line(slots)
    placed = place_slots([[slot.consensus or " " for slot in line] for line in ordered], bands)
    for line, boxes in zip(ordered, placed, strict=True):
        for slot, box in zip(line, boxes, strict=True):
            slot.bbox = box


def agreement_payload(result: PageResult) -> dict[str, Any]:
    """Build the ``agreement.json`` document for one page."""
    slots_payload: list[dict[str, Any]] = []
    for slot in result.ballot.slots:
        entry: dict[str, Any] = {
            "i": slot.index,
            "consensus": slot.consensus,
            "agreement": round(slot.agreement, 4),
            "votes": slot.votes,
            "bbox": list(slot.bbox) if slot.bbox else None,
            "line": slot.line,
            "contested": slot.contested,
            "confirmed": slot.confirmed,
            "readings": {
                name: (token.text if token is not None else None)
                for name, token in slot.readings.items()
            },
        }
        if slot.uncertainty is not None:
            entry["uncertainty"] = round(slot.uncertainty, 4)
            entry["flagged"] = slot.flagged
            if slot.mean_margin is not None:
                entry["mean_margin"] = round(slot.mean_margin, 4)
            if slot.mean_entropy is not None:
                entry["mean_entropy"] = round(slot.mean_entropy, 4)
            if slot.family_agreement is not None:
                entry["family_agreement"] = round(slot.family_agreement, 4)
        slots_payload.append(entry)

    payload: dict[str, Any] = {
        "page": result.name,
        "blank": result.blank,
        "backends": result.ballot.backends,
        "dropped": result.dropped,
        "slots": slots_payload,
        "timings": {
            transcript.backend: round(transcript.seconds, 3) for transcript in result.transcripts
        },
    }
    if result.cascade is not None:
        payload["mode"] = result.cascade.mode
        payload["cascade"] = result.cascade.to_dict()
    return payload


def run_payload(results: Sequence[PageResult], out_root: Path) -> dict[str, Any]:
    """Build the folder-level summary of a run, for ``--json``.

    Per-page detail stays in each page's ``agreement.json``; this is the level a caller
    scripting over a whole folder needs, so it carries the path to each of those files.
    """
    rows = report.page_rows(results)
    by_stem = {result.stem: result for result in results}
    for row in rows:
        out_dir = by_stem[row["stem"]].out_dir
        row["out_dir"] = str(out_dir) if out_dir else None
        row["flag_rate"] = round(row["flag_rate"], 4)
    slots = sum(row["slots"] for row in rows)
    flagged = sum(row["flagged"] for row in rows)
    return {
        "out": str(out_root),
        "index": str(out_root / "index.html"),
        "pages": rows,
        "slots": slots,
        "flagged": flagged,
        "flag_rate": round(flagged / slots, 4) if slots else 0.0,
    }


def write_page(result: PageResult, out_root: Path, siblings: Sequence[str] = ()) -> Path:
    """Write ``consensus.txt``, ``agreement.json`` and ``report.html`` for one page.

    :param siblings: Every page stem in the run, in page order, for the report's navigation.
    """
    out_dir = out_root / result.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "consensus.txt").write_text(render_consensus(result.ballot) + "\n", encoding="utf-8")
    (out_dir / "agreement.json").write_text(
        json.dumps(agreement_payload(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.html").write_text(
        report.render_page(result, siblings), encoding="utf-8"
    )
    result.out_dir = out_dir
    return out_dir


def cache_transcript(transcript: Transcript, stem: str, workspace: Path) -> None:
    """Store one transcript atomically so an interrupted run never leaves truncated JSON."""
    directory = cache_dir(workspace, transcript.backend)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{stem}.json"
    payload = json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=f".{stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def write_folder_index(out_root: Path, results: Sequence[PageResult]) -> Path:
    """Write the ``index.html`` that links every page report in a run."""
    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / "index.html"
    path.write_text(report.render_index(results), encoding="utf-8")
    return path


def write_index(workspace: Path, results: Sequence[PageResult]) -> None:
    """Record where each page's report went, so ``manyhands confirm`` can find it."""
    index = {
        result.stem: {
            "page": result.name,
            "image": str(result.image_path),
            "out_dir": str(result.out_dir) if result.out_dir else None,
        }
        for result in results
    }
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_folder(
    folder: Path,
    backends: Sequence[BackendLike],
    out_root: Path,
    workspace: Path,
    *,
    glossary: dict[str, str] | None = None,
    reuse: bool = True,
    mode: str = "page",
    uncertainty_threshold: float | None = None,
    fast_count: int | None = None,
    families: Mapping[str, str] | None = None,
    on_transcript: Callable[[str, Transcript], None] | None = None,
    on_page: Callable[[PageResult], None] | None = None,
) -> list[PageResult]:
    """Run the whole pipeline over a folder and write every artifact.

    :param folder: Folder of page images and/or PDFs.
    :param backends: Resolved backends, in rank order.
    :param out_root: Folder the per-page artifacts are written under.
    :param workspace: The ``.manyhands`` workspace for cache, glossary and index.
    :param glossary: Variant key to accepted reading, consulted for contested slots.
    :param reuse: Set False to re-transcribe pages that are already in the cache.
    :param mode: ``"page"`` (default full-page ensemble) or ``"crop-cascade"``
        (ink-segmented line crops with speculative escalation).
    :param uncertainty_threshold: Optional calibrated uncertainty cutoff in ``[0, 1]``.
    :param fast_count: Optional fast-tier backend count in ``crop-cascade`` mode.
    :param families: Optional backend-to-family mapping for cross-family weighting.
    :param on_transcript: Called with ``(page name, transcript)`` as each one lands.
    :param on_page: Called with each page result as soon as it is written.
    :returns: One result per page, in page order.
    :raises PipelineError: If the folder holds nothing readable or ``mode`` is invalid.
    """
    if mode not in PIPELINE_MODES:
        supported = ", ".join(PIPELINE_MODES)
        message = f"unknown mode {mode!r}; expected one of: {supported}"
        raise PipelineError(message)

    pages = discover_pages(folder, workspace)
    stems = [image_path.stem for _, image_path in pages]

    if mode == "crop-cascade":
        results = run_crop_cascade_pages(
            pages,
            backends,
            workspace,
            glossary=glossary,
            reuse=reuse,
            uncertainty_threshold=uncertainty_threshold,
            fast_count=fast_count,
            families=families,
            on_transcript=on_transcript,
        )
        for result in results:
            write_page(result, out_root, stems)
            if on_page is not None:
                on_page(result)
    else:
        per_page = transcribe_pages(
            pages, backends, workspace, reuse=reuse, on_transcript=on_transcript
        )
        results = []
        for (name, image_path), transcripts in zip(pages, per_page, strict=True):
            result = vote_page(
                name,
                image_path,
                transcripts,
                glossary=glossary,
                uncertainty_threshold=uncertainty_threshold,
                families=families,
            )
            write_page(result, out_root, stems)
            results.append(result)
            if on_page is not None:
                on_page(result)

    write_index(workspace, results)
    write_folder_index(out_root, results)
    return results

