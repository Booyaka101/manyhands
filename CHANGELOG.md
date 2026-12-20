# Changelog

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
