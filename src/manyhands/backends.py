"""Backend adapters: run one local vision-OCR model and normalise what it returns.

churro-ocr owns model loading, prompting and the per-model postprocessors, so nothing
here touches transformers. What it does own is the mess that arrives afterwards: the
five default models return the same page as markdown with tables, as a bare block of
text, as HTML-ish layout markup, or as XML lines, and each has its own idea of where a
line ends. :func:`to_lines` flattens all of that to display lines so the aligner sees
one grammar.

Diversity in the ensemble comes only from using different models. Of the five defaults,
four resolve to ``do_sample: False`` and olmOCR-2 to ``temperature: 0.1``, so resampling
one model gives either the same text twice or a near copy of it. There is deliberately
no temperature path here.
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from manyhands.text import Token, TokenConfidence, split_lines, tokenize

#: Default ensemble. Permissively licensed, all runnable locally through churro-ocr.
DEFAULT_MODELS: tuple[str, ...] = (
    "allenai/olmOCR-2-7B-1025",
    "PaddlePaddle/PaddleOCR-VL-1.5",
    "kristaller486/dots.ocr-1.5",
    "opendatalab/MinerU2.5-2509-1.2B",
    "nanonets/Nanonets-OCR2-3B",
)

#: Short names accepted on the command line, in the same order as DEFAULT_MODELS.
ALIASES: dict[str, str] = {
    "olmocr": "allenai/olmOCR-2-7B-1025",
    "olmocr-fp8": "allenai/olmOCR-2-7B-1025-FP8",
    "paddle": "PaddlePaddle/PaddleOCR-VL-1.5",
    "dots": "kristaller486/dots.ocr-1.5",
    "dots-mocr": "rednote-hilab/dots.mocr",
    "mineru": "opendatalab/MinerU2.5-2509-1.2B",
    "nanonets": "nanonets/Nanonets-OCR2-3B",
    "chandra": "datalab-to/chandra-ocr-2",
    "deepseek": "deepseek-ai/DeepSeek-OCR-2",
    "glm": "zai-org/GLM-OCR",
    "infinity": "infly/Infinity-Parser-7B",
    "lfm": "LiquidAI/LFM2.5-VL-1.6B",
    "churro": "stanford-oval/churro-3B",
}

#: Seconds one page may generate for before the model is stopped and whatever it has
#: produced so far is kept. A document VLM that falls into a repetition loop will
#: otherwise run to its token ceiling, which on a 200-page folder is the difference
#: between an overnight run and an unfinished one.
PAGE_TIMEOUT = 600.0

#: Consecutive page failures after which a model is dropped for the rest of the run.
#: dots.ocr-1.5 runs out of VRAM on every archive scan on a 24 GB card, and each attempt
#: can cost ten minutes before it does.
GIVE_UP_AFTER = 3

#: How much of an exception message reaches the report footer.
ERROR_MESSAGE_LIMIT = 200

#: Models whose weights are not under a permissive licence. Opt-in, with a notice.
RESTRICTED_LICENCES: dict[str, str] = {
    "stanford-oval/churro-3B": "Qwen-research",
}

#: Model architecture/base families used for cross-family weighting so correlated models
#: built on the same backbone cannot outvote an independent family on their own.
MODEL_FAMILIES: dict[str, str] = {
    "allenai/olmOCR-2-7B-1025": "qwen2.5-vl",
    "allenai/olmOCR-2-7B-1025-FP8": "qwen2.5-vl",
    "nanonets/Nanonets-OCR2-3B": "qwen2.5-vl",
    "stanford-oval/churro-3B": "qwen2.5-vl",
    "PaddlePaddle/PaddleOCR-VL-1.5": "paddle-vl",
    "kristaller486/dots.ocr-1.5": "dots-vl",
    "rednote-hilab/dots.mocr": "dots-vl",
    "opendatalab/MinerU2.5-2509-1.2B": "mineru-vl",
    "datalab-to/chandra-ocr-2": "chandra-vl",
    "deepseek-ai/DeepSeek-OCR-2": "deepseek-vl",
    "zai-org/GLM-OCR": "glm-vl",
    "infly/Infinity-Parser-7B": "infinity-vl",
    "LiquidAI/LFM2.5-VL-1.6B": "lfm-vl",
}

#: Lightweight / fast models routed first in crop-cascade mode.
FAST_MODELS: frozenset[str] = frozenset(
    {
        "opendatalab/MinerU2.5-2509-1.2B",
        "LiquidAI/LFM2.5-VL-1.6B",
        "nanonets/Nanonets-OCR2-3B",
        "zai-org/GLM-OCR",
        "stanford-oval/churro-3B",
    }
)

#: Heavy, slow, or VRAM-hungry models reserved for escalated lines in crop-cascade mode.
HEAVY_MODELS: frozenset[str] = frozenset(
    {
        "allenai/olmOCR-2-7B-1025",
        "allenai/olmOCR-2-7B-1025-FP8",
        "PaddlePaddle/PaddleOCR-VL-1.5",
        "kristaller486/dots.ocr-1.5",
        "rednote-hilab/dots.mocr",
        "infly/Infinity-Parser-7B",
        "deepseek-ai/DeepSeek-OCR-2",
        "datalab-to/chandra-ocr-2",
    }
)

_MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_MARKDOWN_QUOTE = re.compile(r"^\s{0,3}>\s?")
_MARKDOWN_BULLET = re.compile(r"^\s{0,3}(?:[-*+]|\d{1,3}[.)])\s+")
_MARKDOWN_RULE = re.compile(r"^\s{0,3}(?:[-*_]\s*){3,}$")
_TABLE_DIVIDER = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_EMPHASIS = re.compile(r"(\*\*|__|\*|_|~~|`)")
_HTML_TAG = re.compile(r"<[^>\n]{1,120}>")
_XML_LINE = re.compile(r"<\s*(?:Line|TextLine|line)\b[^>]*>(.*?)<\s*/\s*(?:Line|TextLine|line)\s*>", re.S)
_IMAGE_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_MD = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_LATEX_DELIM = re.compile(r"\$\$?")


@dataclass(slots=True)
class Transcript:
    """One backend's reading of one page.

    :param backend: Display name of the backend, normally the model id.
    :param raw: Exactly what the backend returned, before normalisation.
    :param lines: Normalised display lines.
    :param tokens: Flat token stream built from ``lines``.
    :param seconds: Wall clock spent on this page.
    :param error: Failure message when the backend did not produce usable output.
    :param notes: Quality warnings raised while normalising, shown in the report footer.
    """

    backend: str
    raw: str = ""
    lines: list[str] = field(default_factory=list)
    tokens: list[Token] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None
    notes: list[str] = field(default_factory=list)
    token_confidences: list[TokenConfidence | None] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return True when this transcript can take part in the vote."""
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form used for the transcript cache."""
        payload: dict[str, Any] = {
            "backend": self.backend,
            "raw": self.raw,
            "lines": self.lines,
            "seconds": round(self.seconds, 3),
            "error": self.error,
            "notes": self.notes,
        }
        if self.token_confidences:
            payload["token_confidences"] = [
                conf.to_dict() if conf is not None else None for conf in self.token_confidences
            ]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Transcript:
        """Rebuild a transcript from its cached form."""
        lines = [str(line) for line in payload.get("lines") or []]
        tokens = tokenize(lines)
        raw_confs = payload.get("token_confidences")
        confidences: list[TokenConfidence | None] = []
        if isinstance(raw_confs, list):
            for item in raw_confs:
                if isinstance(item, dict):
                    try:
                        confidences.append(TokenConfidence.from_dict(item))
                    except (KeyError, TypeError, ValueError):
                        confidences.append(None)
                else:
                    confidences.append(None)
            if len(confidences) == len(tokens):
                tokens = [
                    Token(
                        text=token.text,
                        line=token.line,
                        start=token.start,
                        end=token.end,
                        confidence=conf,
                    )
                    for token, conf in zip(tokens, confidences, strict=True)
                ]
        return cls(
            backend=str(payload["backend"]),
            raw=str(payload.get("raw") or ""),
            lines=lines,
            tokens=tokens,
            seconds=float(payload.get("seconds") or 0.0),
            error=payload.get("error"),
            notes=[str(note) for note in payload.get("notes") or []],
            token_confidences=confidences,
        )

    @classmethod
    def failed(cls, backend: str, message: str, seconds: float = 0.0) -> Transcript:
        """Build the transcript recorded when a backend crashed or timed out."""
        return cls(backend=backend, seconds=seconds, error=message)


def resolve_model(name: str) -> str:
    """Return the Hugging Face model id for a short alias or a full id."""
    cleaned = name.strip()
    if cleaned.startswith("hf:"):
        cleaned = cleaned[3:]
    return ALIASES.get(cleaned.casefold(), cleaned)


def model_family(backend: str) -> str:
    """Return the model family key for cross-family weighting.

    Models that share a vision-language backbone (for example Qwen2.5-VL derivatives)
    map to the same family so they cannot falsely corroborate one another. Unknown or
    custom backend names default to their own distinct family.
    """
    resolved = resolve_model(backend)
    return MODEL_FAMILIES.get(resolved, resolved.casefold())


def model_tier(backend: str) -> str:
    """Return ``"fast"``, ``"heavy"``, or ``"unknown"`` for crop-cascade tiering."""
    resolved = resolve_model(backend)
    if resolved in FAST_MODELS:
        return "fast"
    if resolved in HEAVY_MODELS:
        return "heavy"
    return "unknown"


def licence_notice(model_id: str) -> str | None:
    """Return the notice to print before running a model with a restricted licence."""
    licence = RESTRICTED_LICENCES.get(model_id)
    if licence is None:
        return None
    return (
        f"{model_id} is opt-in: its weights are released under the {licence} licence, "
        "not a permissive open-source licence. Check the terms before using its output."
    )


def to_lines(raw: str) -> tuple[list[str], list[str]]:
    """Normalise one backend's raw output to display lines.

    :param raw: Text as churro-ocr's postprocessor handed it over.
    :returns: The display lines, and any notes worth showing in the report footer.
    """
    notes: list[str] = []
    text = raw.strip()
    if not text:
        return [], notes

    xml_lines = [match.group(1) for match in _XML_LINE.finditer(text)]
    if xml_lines:
        notes.append("output was XML line markup; line elements used as display lines")
        return [clean for clean in (_clean_inline(line) for line in xml_lines) if clean], notes

    text = _strip_front_matter(text)
    lines: list[str] = []
    in_table = False
    for line in split_lines(text):
        if _MARKDOWN_RULE.match(line) or _TABLE_DIVIDER.match(line):
            in_table = in_table or bool(_TABLE_DIVIDER.match(line))
            continue
        if line.startswith("|") and line.count("|") >= 2:
            in_table = True
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            cleaned = _clean_inline(" ".join(cell for cell in cells if cell))
            if cleaned:
                lines.append(cleaned)
            continue
        stripped = _MARKDOWN_HEADING.sub("", line)
        stripped = _MARKDOWN_QUOTE.sub("", stripped)
        stripped = _MARKDOWN_BULLET.sub("", stripped)
        cleaned = _clean_inline(stripped)
        if cleaned:
            lines.append(cleaned)
    if in_table:
        notes.append("output contained a markdown table; cells were flattened into lines")
    return lines, notes


def _strip_front_matter(text: str) -> str:
    """Drop the YAML front matter olmOCR-style outputs put above the page text."""
    if not text.startswith("---"):
        return text
    parts = text.split("\n")
    for index in range(1, len(parts)):
        if parts[index].strip() in {"---", "..."}:
            return "\n".join(parts[index + 1 :]).strip()
    return text


def _clean_inline(line: str) -> str:
    """Strip inline markup that carries no reading, leaving the words untouched."""
    cleaned = _IMAGE_MD.sub(" ", line)
    cleaned = _LINK_MD.sub(r"\1", cleaned)
    cleaned = _HTML_TAG.sub(" ", cleaned)
    cleaned = _EMPHASIS.sub("", cleaned)
    cleaned = _LATEX_DELIM.sub("", cleaned)
    return " ".join(cleaned.split())


def _to_float_array(values: Any) -> np.ndarray | None:
    """Convert a sequence, numpy array, or torch tensor to a 1D float64 numpy array."""
    if values is None:
        return None
    obj = values
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "float"):
        obj = obj.float()
    if hasattr(obj, "numpy"):
        obj = obj.numpy()
    try:
        arr = np.asarray(obj, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 2 and arr.shape[0] >= 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.size == 0:
        return None
    return arr


def token_confidence_from_logits(
    logits: Any,
    *,
    chosen_index: int | None = None,
    text: str = "",
) -> TokenConfidence:
    """Compute top-1 logprob, top-2 logprob margin, and Shannon entropy from raw logits.

    Works on plain Python lists, NumPy arrays, or PyTorch tensors without requiring torch.
    """
    arr = _to_float_array(logits)
    if arr is None:
        return TokenConfidence(top1_logprob=0.0, margin=0.0, entropy=0.0, text=text)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return TokenConfidence(top1_logprob=0.0, margin=0.0, entropy=0.0, text=text)

    valid = arr[finite_mask]
    max_val = float(valid.max())
    shifted = valid - max_val
    probs_unnorm = np.exp(shifted)
    sum_exp = float(probs_unnorm.sum())
    log_denom = math.log(sum_exp) if sum_exp > 0.0 else 0.0
    valid_log_probs = shifted - log_denom
    probs = probs_unnorm / sum_exp if sum_exp > 0.0 else np.zeros_like(valid)
    entropy = max(0.0, float(-np.sum(probs * valid_log_probs)))

    if (
        chosen_index is not None
        and 0 <= chosen_index < arr.size
        and bool(finite_mask[chosen_index])
    ):
        top1_logprob = float(arr[chosen_index] - max_val - log_denom)
        if valid.size == 1:
            margin = 0.0
        else:
            other_mask = finite_mask.copy()
            other_mask[chosen_index] = False
            runner_up = float(arr[other_mask].max() - max_val - log_denom)
            margin = max(0.0, top1_logprob - runner_up)
    elif valid.size == 1:
        top1_logprob = float(valid_log_probs[0])
        margin = 0.0
    else:
        top2 = np.partition(valid_log_probs, -2)[-2:]
        top1_logprob = float(top2.max())
        runner_up = float(top2.min())
        margin = max(0.0, top1_logprob - runner_up)

    return TokenConfidence(
        top1_logprob=top1_logprob,
        margin=margin,
        entropy=entropy,
        text=text,
    )


def token_confidence_from_logprobs(entry: Mapping[str, Any]) -> TokenConfidence | None:
    """Extract :class:`TokenConfidence` from an OpenAI/vLLM/dict logprobs token entry."""
    if not isinstance(entry, Mapping):
        return None
    if {"top1_logprob", "margin", "entropy"} <= set(entry):
        try:
            return TokenConfidence.from_dict(dict(entry))
        except (KeyError, TypeError, ValueError):
            return None

    text = str(entry.get("token") or entry.get("text") or "")
    raw_lp = entry.get("logprob")
    top_entries = entry.get("top_logprobs")
    logprobs: list[float] = []

    if isinstance(top_entries, Mapping):
        for value in top_entries.values():
            if isinstance(value, (int, float)) and math.isfinite(value):
                logprobs.append(float(value))
    elif isinstance(top_entries, Sequence) and not isinstance(top_entries, (str, bytes)):
        for item in top_entries:
            if isinstance(item, Mapping):
                lp = item.get("logprob")
                if isinstance(lp, (int, float)) and math.isfinite(lp):
                    logprobs.append(float(lp))
            elif isinstance(item, (int, float)) and math.isfinite(item):
                logprobs.append(float(item))

    chosen_lp: float | None = (
        float(raw_lp) if isinstance(raw_lp, (int, float)) and math.isfinite(raw_lp) else None
    )
    if chosen_lp is None and not logprobs:
        return None

    if chosen_lp is not None and (not logprobs or all(abs(lp - chosen_lp) > 1e-9 for lp in logprobs)):
        logprobs.append(chosen_lp)

    logprobs = sorted((min(0.0, lp) for lp in logprobs), reverse=True)
    top1 = chosen_lp if chosen_lp is not None else logprobs[0]
    top1 = min(0.0, top1)

    if len(logprobs) >= 2:
        others = [lp for lp in logprobs if abs(lp - top1) > 1e-9]
        runner_up = others[0] if others else logprobs[1]
        margin = max(0.0, top1 - runner_up)
    else:
        p1 = math.exp(top1)
        tail = max(1e-12, 1.0 - p1)
        margin = max(0.0, top1 - math.log(tail))

    probs = [math.exp(lp) for lp in logprobs]
    total_p = sum(probs)
    if total_p > 1.0:
        probs = [p / total_p for p in probs]
        total_p = 1.0
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    tail_p = max(0.0, 1.0 - total_p)
    if tail_p > 1e-9:
        entropy -= tail_p * math.log(tail_p)

    return TokenConfidence(
        top1_logprob=top1,
        margin=margin,
        entropy=max(0.0, entropy),
        text=text,
    )


def extract_hf_scores(
    scores: Sequence[Any],
    *,
    token_ids: Sequence[int] | None = None,
    tokenizer: Any | None = None,
) -> list[TokenConfidence]:
    """Extract per-step :class:`TokenConfidence` from HF ``GenerateOutput.scores``."""
    results: list[TokenConfidence] = []
    decode = getattr(tokenizer, "decode", None) if tokenizer is not None else None
    for step, step_scores in enumerate(scores):
        chosen: int | None = None
        text = ""
        if token_ids is not None and step < len(token_ids):
            try:
                chosen = int(token_ids[step])
            except (TypeError, ValueError):
                chosen = None
            if chosen is not None and callable(decode):
                try:
                    text = str(decode([chosen], skip_special_tokens=True))
                except TypeError:
                    try:
                        text = str(decode([chosen]))
                    except Exception:  # noqa: BLE001 - optional tokenizer quirk
                        text = ""
                except Exception:  # noqa: BLE001 - optional tokenizer quirk
                    text = ""
        results.append(token_confidence_from_logits(step_scores, chosen_index=chosen, text=text))
    return results


def extract_logprobs(response: Any) -> list[TokenConfidence]:
    """Extract per-token confidence from any backend response that exposes logprobs or scores.

    Supports HF ``GenerateOutput`` objects (``output_scores=True``), OpenAI/vLLM-style
    ``logprobs`` dicts/lists, and churro ``DocumentPage.ocr_metadata`` payloads. Returns
    an empty list gracefully when the backend does not expose logprobs.
    """
    if response is None:
        return []

    if isinstance(response, Mapping):
        if "token_confidences" in response:
            return _extract_confidence_sequence(response["token_confidences"])
        if "scores" in response and response["scores"] is not None:
            scores = response["scores"]
            if isinstance(scores, Sequence) and not isinstance(scores, (str, bytes)):
                raw_ids = response.get("token_ids")
                token_ids = (
                    raw_ids
                    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes))
                    else None
                )
                return extract_hf_scores(scores, token_ids=token_ids)
        if "logprobs" in response and response["logprobs"] is not None:
            return _extract_logprobs_payload(response["logprobs"])
        if "content" in response and isinstance(response["content"], Sequence):
            return _extract_logprobs_payload(response["content"])
        return []

    scores = getattr(response, "scores", None)
    if scores is not None and isinstance(scores, Sequence) and not isinstance(scores, (str, bytes)):
        token_ids = _generated_token_ids(getattr(response, "sequences", None), len(scores))
        return extract_hf_scores(scores, token_ids=token_ids)

    logprobs = getattr(response, "logprobs", None)
    if logprobs is not None:
        extracted = _extract_logprobs_payload(logprobs)
        if extracted:
            return extracted

    for attr in ("ocr_metadata", "metadata"):
        meta = getattr(response, attr, None)
        if isinstance(meta, Mapping):
            extracted = extract_logprobs(meta)
            if extracted:
                return extracted
    return []


def _generated_token_ids(sequences: Any, step_count: int) -> list[int] | None:
    """Return the last ``step_count`` generated token ids from an HF ``sequences`` tensor."""
    if sequences is None or step_count <= 0:
        return None
    obj = sequences
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and obj:
        row = obj[0] if isinstance(obj[0], Sequence) and not isinstance(obj[0], (str, bytes)) else obj
        if len(row) >= step_count:
            try:
                return [int(tid) for tid in row[-step_count:]]
            except (TypeError, ValueError):
                return None
    return None


def _extract_confidence_sequence(items: Any) -> list[TokenConfidence]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    out: list[TokenConfidence] = []
    for item in items:
        if isinstance(item, TokenConfidence):
            out.append(item)
        elif isinstance(item, Mapping):
            parsed = token_confidence_from_logprobs(item)
            if parsed is not None:
                out.append(parsed)
    return out


def _extract_logprobs_payload(payload: Any) -> list[TokenConfidence]:
    if isinstance(payload, Mapping):
        if "content" in payload:
            return _extract_logprobs_payload(payload["content"])
        single = token_confidence_from_logprobs(payload)
        return [single] if single is not None else []
    return _extract_confidence_sequence(payload)


def _aggregate_confidences(items: Sequence[TokenConfidence], text: str) -> TokenConfidence:
    """Aggregate subword confidences onto one word using weakest-link semantics.

    A single uncertain glyph inside a multi-subword word (such as ``Fen`` vs ``Ren`` in
    ``Fenwick``) determines whether the word is error-prone, so we preserve the minimum
    logprob margin and maximum Shannon entropy across its constituent subwords.
    """
    return TokenConfidence(
        top1_logprob=min(item.top1_logprob for item in items),
        margin=min(item.margin for item in items),
        entropy=max(item.entropy for item in items),
        text=text,
    )


def _clean_subword(piece: str) -> str:
    return piece.replace("\u0120", " ").replace("\u2581", " ")


def align_confidences_to_words(
    tokens: Sequence[Token],
    confidences: Sequence[TokenConfidence | None],
) -> list[TokenConfidence | None]:
    """Align subword or step-level confidences onto whitespace-delimited transcript tokens."""
    if not tokens or not confidences:
        return []
    present = [conf for conf in confidences if conf is not None]
    if not present:
        return []

    if len(confidences) == len(tokens):
        texts_blank = all(not conf.text for conf in present)
        texts_match = all(
            conf is None or conf.text.strip().casefold() == token.text.casefold()
            for token, conf in zip(tokens, confidences, strict=True)
        )
        if texts_blank or texts_match:
            return [
                (
                    TokenConfidence(
                        top1_logprob=conf.top1_logprob,
                        margin=conf.margin,
                        entropy=conf.entropy,
                        text=token.text,
                    )
                    if conf is not None
                    else None
                )
                for token, conf in zip(tokens, confidences, strict=True)
            ]

    if any(conf.text for conf in present):
        stream_parts: list[str] = []
        spans: list[tuple[int, int, TokenConfidence]] = []
        offset = 0
        for conf in present:
            piece = _clean_subword(conf.text)
            if not piece:
                continue
            stream_parts.append(piece)
            spans.append((offset, offset + len(piece), conf))
            offset += len(piece)
        full_text = "".join(stream_parts)
        full_lower = full_text.casefold()

        aligned: list[TokenConfidence | None] = []
        cursor = 0
        for token in tokens:
            needle = token.text.casefold()
            pos = full_lower.find(needle, cursor) if needle else -1
            if pos < 0:
                aligned.append(None)
                continue
            end = pos + len(needle)
            cursor = end
            covered = [conf for s, e, conf in spans if e > pos and s < end]
            aligned.append(_aggregate_confidences(covered, token.text) if covered else None)
        if any(item is not None for item in aligned):
            return aligned

    # Fallback when subword texts are unavailable (for example raw logit steps captured
    # via LogitsProcessor): partition steps proportionally across words by character count.
    total_chars = sum(max(1, len(token.text)) for token in tokens)
    n_steps = len(present)
    aligned = []
    char_cursor = 0
    for token in tokens:
        width = max(1, len(token.text))
        start = min(n_steps - 1, int(char_cursor * n_steps / total_chars))
        char_cursor += width
        stop = min(n_steps, max(start + 1, round(char_cursor * n_steps / total_chars)))
        aligned.append(_aggregate_confidences(present[start:stop], token.text))
    return aligned


def build_transcript(
    backend: str,
    raw: str,
    seconds: float = 0.0,
    *,
    token_confidences: Sequence[TokenConfidence | None] | None = None,
) -> Transcript:
    """Normalise raw backend output into a transcript ready for alignment."""
    lines, notes = to_lines(raw)
    tokens = tokenize(lines)
    aligned: list[TokenConfidence | None] = []
    if token_confidences:
        aligned = align_confidences_to_words(tokens, token_confidences)
        if len(aligned) == len(tokens):
            tokens = [
                Token(
                    text=token.text,
                    line=token.line,
                    start=token.start,
                    end=token.end,
                    confidence=conf,
                )
                for token, conf in zip(tokens, aligned, strict=True)
            ]
    return Transcript(
        backend=backend,
        raw=raw,
        lines=lines,
        tokens=tokens,
        seconds=seconds,
        notes=notes,
        token_confidences=aligned,
    )


def repetition_ratio(tokens: list[Token], window: int = 6) -> float:
    """Return the share of the stream covered by an immediately repeated n-gram.

    Historical-document VLMs fail by looping: the model latches onto a phrase and emits
    it until it runs out of tokens. A high ratio means the transcript is a loop, not a
    reading.
    """
    if len(tokens) < window * 2:
        return 0.0
    keys = [token.key for token in tokens]
    repeated = 0
    index = 0
    while index + window * 2 <= len(keys):
        if keys[index : index + window] == keys[index + window : index + window * 2]:
            repeated += window
            index += window
        else:
            index += 1
    return repeated / len(keys)


class _Deadline:
    """A transformers stopping criterion that remembers whether it fired.

    ``MaxTimeCriteria`` reports nothing back, so without this a page that simply ran long
    looks the same as one the deadline cut short. They are not the same: several churro
    profiles reach ``generate`` by a path that never consults ``stopping_criteria``.
    """

    def __init__(self, seconds: float) -> None:
        from transformers import MaxTimeCriteria

        self._criteria = MaxTimeCriteria(seconds)
        self.fired = False

    def restart(self) -> None:
        """Start the clock again for a new page."""
        self._criteria.initial_timestamp = time.time()
        self.fired = False

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        done = self._criteria(input_ids, scores, **kwargs)
        if bool(done.all()) if hasattr(done, "all") else bool(done):
            self.fired = True
        return done


class _LogitUncertaintyCollector:
    """A transformers-compatible LogitsProcessor that records per-step margin and entropy.

    churro-ocr passes ``generation_kwargs`` directly into ``model.generate()`` and expects
    a plain token-id tensor back rather than a ``GenerateOutput`` dataclass, so passing
    ``return_dict_in_generate=True`` breaks its decoder. Observing next-token logits in a
    LogitsProcessor captures exact top-2 logprob margins and Shannon entropy at every step
    without altering logits or the return shape.
    """

    def __init__(self) -> None:
        self.steps: list[TokenConfidence] = []

    def restart(self) -> None:
        """Reset recorded decoding steps for a new page or line crop."""
        self.steps.clear()

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        try:
            row = scores[0]
            torch = sys.modules.get("torch")
            if torch is not None and isinstance(row, torch.Tensor):
                with torch.no_grad():
                    row_f = row.detach().float()
                    log_probs = torch.log_softmax(row_f, dim=-1)
                    probs = torch.exp(log_probs)
                    finite = torch.isfinite(log_probs)
                    entropy = max(0.0, float(-(probs[finite] * log_probs[finite]).sum().item()))
                    if log_probs.numel() >= 2:
                        top2 = torch.topk(log_probs, k=2).values
                        top1 = float(top2[0].item())
                        margin = max(0.0, top1 - float(top2[1].item()))
                    else:
                        top1 = float(log_probs[0].item())
                        margin = 0.0
                self.steps.append(TokenConfidence(top1_logprob=top1, margin=margin, entropy=entropy))
            else:
                self.steps.append(token_confidence_from_logits(row))
        except Exception:  # noqa: BLE001 - never let uncertainty capture break generation
            pass
        return scores


class OCRRunner:
    """Runs one model over page images through churro-ocr's Hugging Face backend.

    The model is loaded once and reused for every page, because loading a 7B VLM costs
    far more than transcribing a page with it.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        timeout: float | None = PAGE_TIMEOUT,
        collect_logprobs: bool = False,
    ) -> None:
        """Create a runner for one model.

        :param model_id: Hugging Face model id passed to churro-ocr.
        :param device_map: ``device_map`` forwarded to transformers.
        :param torch_dtype: ``torch_dtype`` forwarded to transformers.
        :param timeout: Seconds one page may generate for, or ``None`` for no limit.
        :param collect_logprobs: Capture per-step logprob margins and entropy during HF
            generation when supported by the backend.
        """
        self.model_id = model_id
        self.timeout = timeout
        self.collect_logprobs = collect_logprobs
        self._device_map = device_map
        self._torch_dtype = torch_dtype
        self._client: Any | None = None
        self._deadline: Any | None = None
        self._logits_collector: _LogitUncertaintyCollector | None = None
        self._load_seconds = 0.0
        self._loaded_page = False
        self._skip_reason: str | None = None
        self._failures = 0

    def _generation_kwargs(self) -> dict[str, Any]:
        """Return the generation overrides, holding on to the per-page deadline.

        Merged into whatever the model's churro profile already pins, so the profiles
        that fix ``do_sample`` keep fixing it.
        """
        kwargs: dict[str, Any] = {}
        if self.timeout is not None:
            from transformers import StoppingCriteriaList

            self._deadline = _Deadline(self.timeout)
            kwargs["stopping_criteria"] = StoppingCriteriaList([self._deadline])
        if self.collect_logprobs:
            from transformers import LogitsProcessorList

            self._logits_collector = _LogitUncertaintyCollector()
            kwargs["logits_processor"] = LogitsProcessorList([self._logits_collector])
        return kwargs

    def _load(self) -> Any:
        if self._client is not None:
            return self._client
        started = time.perf_counter()
        try:
            from churro_ocr.ocr import OCRClient
            from churro_ocr.providers import (
                HuggingFaceOptions,
                OCRBackendSpec,
                build_ocr_backend,
            )

            # Inside the guard because this reaches for transformers, which is half of what
            # the extra installs and is missing exactly when churro's own imports are not.
            generation_kwargs = self._generation_kwargs()
        except ImportError as exc:
            message = (
                "Local model inference needs churro-ocr's Hugging Face extra. "
                "Install it with: pip install 'manyhands[hf]' (and a torch build for your GPU)."
            )
            raise BackendUnavailable(message) from exc

        from churro_ocr.providers import hf as hf_presets

        repair_preset_super(hf_presets)

        backend = build_ocr_backend(
            OCRBackendSpec(
                provider="hf",
                model=self.model_id,
                options=HuggingFaceOptions(
                    model_kwargs={"device_map": self._device_map, "torch_dtype": self._torch_dtype},
                    generation_kwargs=generation_kwargs,
                ),
            )
        )
        self._client = OCRClient(backend)
        self._load_seconds = time.perf_counter() - started
        return self._client

    def transcribe(self, image_path: Path) -> Transcript:
        """Transcribe one page image, returning a failed transcript instead of raising."""
        started = time.perf_counter()
        if self._skip_reason is not None:
            return Transcript.failed(self.model_id, self._skip_reason)
        try:
            from churro_ocr.page_detection import DocumentPage

            client = self._load()
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - an unloadable model must not take the run down
            return self._give_up(_short_error(exc), started, after=1)
        if self._deadline is not None:
            self._deadline.restart()
        if self._logits_collector is not None:
            self._logits_collector.restart()
        try:
            page = client.ocr(DocumentPage.from_image_path(image_path))
            raw = page.text or ""
        except Exception as exc:  # noqa: BLE001 - a page must never take the run down
            return self._give_up(_short_error(exc), started, after=GIVE_UP_AFTER)
        self._failures = 0
        elapsed = time.perf_counter() - started
        confidences = extract_logprobs(page)
        if not confidences and self._logits_collector is not None and self._logits_collector.steps:
            confidences = list(self._logits_collector.steps)
        transcript = build_transcript(
            self.model_id,
            raw,
            elapsed,
            token_confidences=confidences or None,
        )
        transcript.notes.extend(self._timing_notes(elapsed))
        return transcript

    def _give_up(self, message: str, started: float, *, after: int) -> Transcript:
        """Record a failure and stop calling this model once it has failed ``after`` pages.

        A model that will not download, or that runs out of VRAM on every scan in a folder,
        does the same on page two. Retrying it per page costs hours and buys no votes.
        """
        self._failures += 1
        if self._failures >= after:
            self._skip_reason = f"{message} (not retried on later pages)"
            message = self._skip_reason
        return Transcript.failed(self.model_id, message, time.perf_counter() - started)

    def _timing_notes(self, elapsed: float) -> list[str]:
        """Describe a page's wall clock, once, for the report footer."""
        notes = []
        generating = elapsed - self._load_seconds
        if self._deadline is not None and self._deadline.fired:
            notes.append(
                f"stopped at the {self.timeout:.0f}s page timeout; the reading may be cut short"
            )
        elif self.timeout is not None and generating >= self.timeout:
            # Some churro profiles reach generate() by a path that never consults
            # stopping_criteria, so the deadline is set and simply not honoured.
            notes.append(
                f"generated for {generating:.0f}s, past the {self.timeout:.0f}s page timeout: "
                "this backend does not stop when asked"
            )
        if not self._loaded_page:
            # churro-ocr defers most of the weight load to the first ocr() call, so the
            # honest thing to say is which page paid for it, not how many seconds it cost.
            notes.append("first page for this model, so it includes the one-off weight load")
            self._loaded_page = True
        self._load_seconds = 0.0
        return notes

    def release(self) -> None:
        """Drop the loaded model and free its VRAM.

        The default ensemble does not fit in 24 GB all at once, so the pipeline runs one
        model over the whole folder and calls this before loading the next.
        """
        if self._client is None:
            return
        self._client = None
        self._deadline = None
        self._logits_collector = None
        self._load_seconds = 0.0
        self._loaded_page = False
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():  # pragma: no cover - needs a GPU
            torch.cuda.empty_cache()


#: churro-ocr 0.3.0 preset backends whose overrides call zero-argument ``super()``.
_STALE_SUPER_PRESETS = (
    "ChandraOCR2OCRBackend",
    "DotsOCR15OCRBackend",
    "PaddleOCRVL15OCRBackend",
    "LFM25VLOCRBackend",
)


def repair_preset_super(module: Any) -> list[str]:
    """Re-point the stale ``__class__`` cell in churro-ocr's slotted preset backends.

    ``@dataclass(slots=True)`` builds a replacement class object, so the ``__class__``
    cell captured by the original class body still names the discarded class and any
    zero-argument ``super()`` inside raises TypeError. Four churro-ocr 0.3.0 presets are
    affected, two of them in the default ensemble, so without this dots.ocr-1.5 and
    PaddleOCR-VL-1.5 fail on every page. CPython 3.13 repoints the cell itself, so on 3.13
    this finds nothing and returns an empty list. Reported upstream; see docs/churro-issue.md.

    :param module: ``churro_ocr.providers.hf``.
    :returns: The names of the classes that needed repairing.
    """
    repaired: list[str] = []
    for name in _STALE_SUPER_PRESETS:
        target = getattr(module, name, None)
        if not isinstance(target, type):
            continue
        for attribute in vars(target).values():
            code = getattr(attribute, "__code__", None)
            if code is None or "__class__" not in code.co_freevars:
                continue
            cell = attribute.__closure__[code.co_freevars.index("__class__")]
            if cell.cell_contents is not target:
                cell.cell_contents = target
                repaired.append(name)
                break
    return repaired


class BackendUnavailable(RuntimeError):
    """Raised when local inference is not installed at all, which no page can recover from."""


def _short_error(exc: BaseException) -> str:
    """Return one line naming the exception, short enough for a report footer.

    A CUDA out-of-memory message runs to several hundred characters of allocator
    statistics, and the part that tells you what happened is the first sentence.
    """
    text = str(exc).strip() or exc.__class__.__name__
    first = text.splitlines()[0]
    if len(first) > ERROR_MESSAGE_LIMIT:
        sentence = first.rfind(". ", 0, ERROR_MESSAGE_LIMIT)
        first = first[: sentence + 1] if sentence > 0 else first[:ERROR_MESSAGE_LIMIT].rstrip() + "..."
    return f"{exc.__class__.__name__}: {first}"


class CachedBackend:
    """Serves transcripts that a previous run stored, instead of loading a model.

    This is how ``manyhands run`` re-votes a folder after a glossary change without
    spending another GPU hour, and how the test fixtures drive the whole pipeline.
    """

    def __init__(self, name: str, directory: Path) -> None:
        """Create a cached backend.

        :param name: Backend name as it appears in the report.
        :param directory: Folder holding ``<page-stem>.json`` transcripts.
        """
        self.model_id = name
        self.directory = directory

    def transcribe(self, image_path: Path) -> Transcript:
        """Return the stored transcript for a page, or a failed one if it is not usable."""
        transcript = read_cached(self.directory, image_path.stem)
        if transcript is None:
            path = self.directory / f"{image_path.stem}.json"
            return Transcript.failed(self.model_id, f"no usable cached transcript at {path}")
        transcript.backend = self.model_id
        return transcript

    def release(self) -> None:
        """Nothing to free; present so backends are interchangeable."""


BackendLike = OCRRunner | CachedBackend


def cache_dir(workspace: Path, backend: str) -> Path:
    """Return the transcript cache folder for one backend inside a workspace."""
    return workspace / "transcripts" / _safe_name(backend)


def read_cached(directory: Path, stem: str) -> Transcript | None:
    """Return the transcript stored for one page, or None when there is nothing usable.

    A cache file that will not parse is treated as absent rather than fatal, so a run
    interrupted mid-write costs one page rather than the folder.
    """
    path = directory / f"{stem}.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return Transcript.from_dict(payload)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _safe_name(backend: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", backend)


def resolve_backends(
    names: Iterable[str],
    workspace: Path,
    *,
    allow_cached: bool = True,
    timeout: float | None = PAGE_TIMEOUT,
    collect_logprobs: bool = False,
) -> tuple[list[BackendLike], list[str]]:
    """Turn command-line backend names into runnable backends.

    A name resolves to a model when churro-ocr knows it or it looks like a Hugging Face
    id; otherwise it resolves to a cached backend if that cache exists. Anything else is
    an error, reported to the caller rather than raised.

    A model id always resolves to the model, never to its cache. Skipping pages that are
    already transcribed is the pipeline's job, so a half-finished cache resumes instead
    of pinning the backend to the pages it happens to hold.

    Two names for one model resolve once. ``--backends olmocr,allenai/olmOCR-2-7B-1025``
    is one model, and letting it vote twice would report its reading as corroborated when
    nothing corroborated it.

    :param names: Backend names or aliases as typed by the user.
    :param workspace: The ``.manyhands`` workspace holding the transcript cache.
    :param allow_cached: Set False to refuse cached transcripts and force real inference.
    :param timeout: Seconds a model may spend generating one page, or ``None`` for no limit.
    :returns: The resolved backends, and a message for every name that did not resolve.
    """
    resolved: list[BackendLike] = []
    problems: list[str] = []
    seen: dict[str, str] = {}
    for name in names:
        cleaned = name.strip()
        if not cleaned:
            continue
        model_id = resolve_model(cleaned)
        first = seen.get(model_id)
        if first is not None:
            problems.append(
                f"{cleaned!r} is {model_id}, which {first!r} already covers; "
                "it votes once. A model cannot corroborate itself."
            )
            continue
        if "/" in model_id:
            seen[model_id] = cleaned
            resolved.append(
                OCRRunner(model_id, timeout=timeout, collect_logprobs=collect_logprobs)
            )
            continue
        cached = cache_dir(workspace, cleaned)
        if allow_cached and cached.is_dir() and any(cached.glob("*.json")):
            seen[model_id] = cleaned
            resolved.append(CachedBackend(cleaned, cached))
            continue
        problems.append(
            f"unknown backend {cleaned!r}: use a Hugging Face model id such as "
            f"'{DEFAULT_MODELS[0]}', one of the aliases ({', '.join(sorted(ALIASES))}), "
            f"or the name of a cached transcript folder under {workspace / 'transcripts'}"
        )
    return resolved, problems
