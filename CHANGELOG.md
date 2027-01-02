# Changelog

## 1.3.0

Booyaka v3 design system for `index.html` and `report.html` with paired light/dark themes, filtering, search, and keyboard shortcuts.

- Replaced legacy warm-paper styling in `index.html` and `report.html` with Pure Paper Light and Crisp Obsidian Dark tokens, Signal Terracotta accents, a sticky 46px top bar, and hairline metric ledgers with zero CDN dependencies.
- Added theme persistence under `localStorage["booyaka:theme"]` (defaulting to `prefers-color-scheme`), same-origin `postMessage` theme sync, and `?embed=1` chrome hiding.
- Added run-index filtering (`All`, `High rate`, `Dropped`, `Low rate`), `/` search input with `aria-label`, proportional flag-rate bars, status left accent borders, and `?` shortcuts popover.
- Added report highlight band filtering (`All`, `Red`, `Amber`, `Pale`), Prev/Next buttons, proportional band telemetry bar, `/` word find input, `?` shortcuts popover, and fixed `step()` wrap when stepping backward while a word outside the active band filter is selected.

## 1.2.0

Interactive in-report proofreading, calibrated uncertainty and cascade UI, and cache, progress, glossary, and evaluation fixes.

- Calibrated uncertainty and `crop-cascade` telemetry in `report.html` and `index.html`: when uncertainty scores are present, reports label the count `flagged` instead of `disagreed`, explain unanimous-but-uncertain tokens in the legend and word tooltips, and display `uncertainty`, `family agreement`, `margin`, and `entropy` in the side panel. Pages run in `crop-cascade` mode show a compact header chip and an index column with escalated line counts and heavy calls saved.
- Offline interactive proofreading inside `report.html`: clicking any model reading button (or typing a custom reading and pressing Enter) updates the word live with a `reviewed` indicator, persists decisions in `localStorage` keyed by page stem and slot count, and provides `Download corrected .txt` and `Export decisions.json`. Replaced `window.onresize` assignment with a single `resize` event listener and guarded `n`/`p` shortcuts while typing in form inputs.
- `manyhands confirm <page> --from-json PATH` imports exported `decisions.json` arrays directly into `.manyhands/glossary.json` with validation against the target page's flagged slots.
- Geometry-aware `crop-cascade` line cache keys (`pipeline._line_stem`) append `LineCrop.crop_box` coordinates so changing line segmentation or padding never serves stale line transcripts.
- Live `crop-cascade` progress callbacks emit `on_transcript` per model-page as each Stage 1 and Stage 2 backend finishes a page instead of deferring all callbacks to final assembly, while keeping heavy backends unloaded when no lines escalate.
- Atomic `cache_transcript` writes to a sibling temporary file in the same directory and moves it into place with `os.replace`, cleaning up on error.
- `vote.variant_key` retains a `<null>` marker when `NULL_READING` competes alongside non-empty readings so `{"Fenwick": 2, "": 1}` (`<null>|fenwick`) never collides with unanimous-but-uncertain `{"Fenwick": 3}` (`fenwick`), with legacy glossary read fallback in `_vote_column`.
- `evaluate.score_page` checks `i2 - 1` (and trailing zero-width gaps at `i2 - 1` and `i2`) when attributing missing characters in `replace` hunks.

## 1.1.0

Line-crop cascade mode and logprob-margin uncertainty calibration.

- `--mode crop-cascade` on `manyhands run` and `manyhands eval` segments horizontal ink line
  bands before VLM inference (`layout.segment_line_crops`), with neighbour-clamped padding and
  bounded crop dimensions (`1600x256` max) so memory-hungry models such as `dots.ocr-1.5` run
  on compact line crops instead of full high-resolution pages.
- Speculative fast-to-heavy cascade (`pipeline.run_crop_cascade_pages`, `--fast-tiers`) runs
  fast-tier models first (backend-major, freeing VRAM between models) and escalates only lines
  whose voters disagree or exceed the uncertainty threshold, skipping heavy models on easy
  lines and caching per-line transcripts under `.manyhands/transcripts/`.
- Per-token logprob-margin and Shannon-entropy extraction (`backends.py`, `--logprobs`) captures
  Hugging Face generation logits via a `LogitsProcessor` without changing `churro-ocr`'s tensor
  return contract, supports `output_scores` and OpenAI/vLLM `logprobs` payloads, aggregates
  subwords to words with weakest-link semantics, and falls back gracefully when a backend does
  not expose logprobs.
- Combined uncertainty calibration (`vote.py`, `--uncertainty-threshold`) pairs cross-family
  weighting (splitting weight among sibling models sharing a base architecture such as
  Qwen2.5-VL) with noisy-OR logprob uncertainty so unanimous-but-uncertain tokens are flagged
  instead of relying solely on a strict `agreement < 1.0` cliff.
- `manyhands confirm` now accepts slots flagged via uncertainty calibration as well as
  disagreed slots. Default `page` mode output remains backwards compatible.

## 1.0.0

First release.

- `manyhands run <folder>` transcribes a folder of page images or PDFs with several local
  vision-OCR models, aligns the transcripts, and writes `consensus.txt`, `agreement.json`
  and a self-contained `report.html` per page, plus an index across the folder.
- The report highlights every disagreement in three bands by agreement ratio. Clicking one
  shows the crop of the page beside each model's reading, `n` and `p` step through them, and
  the reports link to each other and to the folder index.
- `manyhands confirm <page>` records accepted readings into `.manyhands/glossary.json`,
  filed by the competing readings so one decision settles every later page that repeats it.
- `manyhands eval <dataset-dir>` scores flags against ALTO or PAGE-XML ground truth and
  reports error-capture rate, flag rate and CER against a target set by `--target-capture`
  and `--target-flag`. It scores the consensus text the run would write, character for
  character, and warns when a ground-truth file names a page other than the one its stem
  paired it with.
- Five permissively-licensed default models, driven through churro-ocr. `stanford-oval/churro-3B`
  is opt-in and prints its licence notice.
- Anchor-based progressive alignment with null tokens, majority voting with agreement ratios,
  and ties broken by a reading the glossary already confirms, then by backend rank.
- A model named twice, once by alias and once by id, votes once and the run says so. A model
  cannot corroborate itself.
- `--json` on `run` writes a folder-level summary, slots and flags per page with the path to
  each page's `agreement.json`, for anyone scripting over the output.
- Per-page transcript cache, so an interrupted run resumes and a re-report costs no GPU time.
- Backends that crash, loop, return nothing, or return a wildly different amount of text are
  kept out of the vote and named in the report footer rather than failing the page. One that
  fails to load, or fails three pages in a row, is not tried again for the rest of the run.
