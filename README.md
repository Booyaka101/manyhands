<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg">
  <img alt="manyhands: Run several local OCR models over one page and show which words disagree. Nothing leaves the machine." src=".github/assets/banner-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg"><img alt="Quick Start" src=".github/assets/btn-1-dark.svg" height="34"></picture></a>&nbsp;&nbsp;
  <a href="https://github.com/Booyaka101/manyhands/releases/tag/v1.3.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg"><img alt="Release v1.3.0" src=".github/assets/btn-2-dark.svg" height="34"></picture></a>&nbsp;&nbsp;
  <a href="https://pypi.org/project/manyhands/"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg"><img alt="PyPI Package" src=".github/assets/btn-3-dark.svg" height="34"></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/manyhands/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/manyhands/ci.yml?branch=main&style=flat-square&label=CI&labelColor=181816&color=1f6f4a"></a>
  <a href="https://github.com/Booyaka101/manyhands/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/Booyaka101/manyhands?style=flat-square&label=release&labelColor=181816&color=c24d2c"></a>
  <a href="https://pypi.org/project/manyhands/"><img alt="PyPI" src="https://img.shields.io/pypi/v/manyhands?style=flat-square&label=pypi&labelColor=181816&color=c24d2c"></a>
  <a href="https://pypi.org/project/manyhands/"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-5c5a54?style=flat-square&labelColor=181816"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-5c5a54?style=flat-square&labelColor=181816"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#report-shortcuts">Report Shortcuts</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>
</p>

A single vision model transcribing a parish register gives you a wall of confident text. Some of it is wrong, and nothing in the output tells you where. **manyhands** runs the page through several different local models, aligns what they produced, and highlights every word they did not all agree on. You read the highlights instead of proofreading the page.

Everything runs locally. No API keys, no uploads, no model weights in this package.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="tests/data/pages/journal-p002.jpg" alt="Source scan: page two of the 1914 French cursive diary">
      <br><sub><b>Input scan</b> (<code>journal-p002.jpg</code>, dense 1914 French cursive).</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/report.png" alt="A manyhands report: consensus text with the disagreements highlighted, and a panel showing the crop of the page next to what each model read">
      <br><sub><b>Output report</b> (<code>report.html</code>): <code>si</code> is red because the four voters read <code>si</code>, <code>sion</code>, <code>mon</code> and <code>son</code>.</sub>
    </td>
  </tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg">
  <img alt="manyhands terminal replay on tests/data/pages" src=".github/assets/demo-dark.svg" width="100%">
</picture>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Quick Start

Python 3.12 or newer. Install the CLI, alignment, voting, and reporting code first (it does not pull `torch`, because the right build depends on your CUDA version):

```bash
pip install manyhands
```

To run local models, install `torch` for your CUDA build and the `hf` extra:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or your CUDA build
pip install 'manyhands[hf]'
```

Model weights download from Hugging Face on first use into the normal `HF_HOME` cache. The five default weight sets are 34 GB together: 16.6, 7.5, 6.1, 2.3 and 1.9 GB. On Windows without developer mode the cache keeps two copies of each file, so budget double that.

`dots.ocr-1.5` is the exception: `churro-ocr` fetches it with `snapshot_download(local_dir=...)` into `~/.cache/churro-ocr/hf/DotsOCR_1_5/`, so it ignores `HF_HOME` and lands on the system drive whatever you set (5.7 GB here).

### Core commands

```bash
manyhands run <folder>                  # transcribe every page and write the reports
manyhands confirm <page>                # record the readings you accept into glossary.json
manyhands eval <dataset-dir>            # score the flags against ALTO/PAGE-XML ground truth
```

`manyhands run scans/parish-register` walks the folder for `.png .jpg .jpeg .tif .tiff .bmp .webp` and PDFs, rasterising PDF pages at 300 dpi into `.manyhands/pdf-pages`. Each model is loaded once, run over the whole folder, then released, because the default five do not fit in 24 GB together.

### What you get per page

```text
manyhands-out/
  index.html
  journal-p001/
    consensus.txt     the majority reading, one line per aligned line
    agreement.json    every slot, its vote counts, its agreement ratio, its bbox
    report.html       the consensus with disagreements highlighted, self-contained
```

`report.html` opens in a browser with no server and no network. Click a highlighted word and a panel shows the cropped line region of the page image alongside one row per model (plus uncertainty metrics and `crop-cascade` savings when enabled). Click any reading or enter a custom correction to mark the slot reviewed in-browser, persisted in `localStorage`, then download a corrected `consensus.txt` or export `decisions.json`.

Every transcript is cached under `<folder>/.manyhands/transcripts/<model>/` as it lands, and a page already in the cache is not read again. A run killed on page 80 of 200 picks up at page 80, and re-running after `manyhands confirm` costs no GPU time at all.

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg">
  <img alt="manyhands 5-stage pipeline: Ingest, Transcribe, Align, Vote and Score, Report" src=".github/assets/pipeline-dark.svg" width="100%">
</picture>

- **Transcribe.** Each backend returns markdown with tables, HTML-ish layout markup, XML line elements, or bare text. `backends.py` flattens all of it to display lines so the aligner sees one grammar.
- **Align.** `align.py` does anchor-based progressive multiple alignment, ROVER style. Tokens whose normalised key occurs exactly once in every stream become single-token anchor columns and cut the page into independent gaps. Each gap recurses the same way; when no anchors remain it falls back to pairwise alignment against the longest stream, where null tokens appear.
- **Vote and calibrate.** `vote.py` groups each column's readings by normalised key, takes the majority, and records the agreement ratio. Ties go to a reading the glossary already confirms, then to the best-ranked backend holding it (`"contested": true` in `agreement.json`). With `--logprobs` or `--mode crop-cascade`, `backends.py` extracts weakest-link per-word top-2 logprob margins and Shannon entropy, and `vote.py` combines them with cross-family weighted agreement (splitting weight among models that share a base architecture such as Qwen2.5-VL). Unanimous-but-uncertain tokens are flagged instead of slipping through on agreement alone; backends without logprobs fall back to agreement.
- **Line-crop cascade (`--mode crop-cascade`).** `layout.py` segments horizontal ink line bands first with neighbour-clamped padding and size bounds (`1600x256` max), keeping memory-hungry models such as `dots.ocr-1.5` on compact line crops instead of full high-resolution scans. Fast-tier backends run over every line crop first (one model at a time, freeing VRAM between models); only lines where fast voters disagree or exceed `--uncertainty-threshold` escalate to heavy-tier backends.
- **Locate.** Because the models return text rather than coordinates, `layout.py` finds line bands itself: Otsu threshold, horizontal ink projection, dense core per line grown over ascenders and descenders, dark scanner frame trimmed first. Bands are assigned to consensus lines in proportion to character count, and words are laid along the bands their line covers. The vertical band is measured; position along it is an estimate, so the report displays the whole line crop with the slot boxed.

### Disagreement example

Five models read a parish register line; four return `Fenwick` and one returns `Renwick`:

```diff
  olmOCR-2      : Buried this day John Fenwick of the parish
  PaddleOCR-VL  : Buried this day John Fenwick of the parish
  dots.ocr      : Buried this day John Fenwick of the parish
  MinerU2.5     : Buried this day John Fenwick of the parish
- Nanonets-OCR2 : Buried this day John Renwick of the parish
+ consensus     : Buried this day John Fenwick of the parish   # agreement 0.8 (amber)
```

Split the vote two ways (two read `Fenwick`, two read `Fenwich`, one reads `Renwick`) and agreement drops to `0.4` (red) with `"contested": true` because no plurality reading won outright.

| agreement | colour | meaning |
| --- | --- | --- |
| `1.0` | none | every model read the same word |
| above `0.8` | pale | one dissenter in a large ensemble |
| `0.5` to `0.8` | amber | four of five, or three of four (inclusive top) |
| below `0.5` | red | no reading held a majority |

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Report Shortcuts

Inside each self-contained `report.html` and the interactive `manyhands confirm` prompt:

| context | key | action |
| --- | --- | --- |
| `report.html` | <kbd>n</kbd> | jump to the next highlighted disagreement |
| `report.html` | <kbd>p</kbd> | jump to the previous highlighted disagreement |
| `report.html` | <kbd>Enter</kbd> / <kbd>Space</kbd> | open the focused word's line crop and model readings |
| `manyhands confirm` | <kbd>1</kbd>..<kbd>N</kbd> | accept one of the offered readings (or type your own) |
| `manyhands confirm` | <kbd>Enter</kbd> | skip the current slot |
| `manyhands confirm` | <kbd>q</kbd> | stop and keep decisions already recorded |

Confirmed decisions are filed in `.manyhands/glossary.json` under the set of competing readings rather than a page and slot, so confirming `Fenwick` over `Renwick` once settles every later page where the same models repeat that disagreement. For batch import from `report.html`, run `manyhands confirm <page-dir> --from-json decisions.json`; for scripting one slot, pass `--slot 42 --reading Fenwick`.

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg">
  <img alt="manyhands measured telemetry on HTR-United cursive and typescript eval sets" src=".github/assets/metrics-dark.svg" width="100%">
</picture>

Measured with the default five models on an RTX 4090 (24 GB, CUDA 12.8) across two HTR-United datasets (four pages each, neither bundled here). The target bar is catching at least 70% of wrong characters while highlighting under 20% of words. Neither dataset clears it, and they miss in opposite directions:

- On **1914 French cursive**, capture is **84.8%** (`1105/1303` wrong chars) at an **82.2%** flag rate (`1460/1776` words), consensus CER **13.2%**. On a hand this hard, manyhands orders your attention rather than saving you the reading.
- On **20th-century French typescript** (excluding the title page whose ALTO only transcribes 72 chars), capture is **48.0%** (`292/608` wrong chars) at a **21.8%** flag rate, consensus CER **24.8%**. Half the errors sit in words all five models agreed on.
- Fewer models is worse on both axes except raw capture: dropping to 3 backends (`olmocr,paddle,mineru`) on the cursive set raises flag rate to **92.1%** and consensus CER to **16.4%**.

Run manyhands when the material is hard enough that models disagree usefully and your alternative is reading every word yourself. On clean print, a single good model plus a spellchecker costs far less.

<details>
<summary><strong>Full eval outputs and sample run log (HTR-United)</strong></summary>

Two datasets, both published through [HTR-United](https://htr-united.github.io/), neither bundled here; clone [dataset-celestine-doniau-danest](https://github.com/HTR-United/dataset-celestine-doniau-danest) and [tapuscorpus](https://github.com/HTR-United/tapuscorpus) to reproduce. Model loading and per-page progress lines are trimmed from the `eval` blocks.

**Sample run on `tests/data/pages` (default five):**

```text
$ manyhands run tests/data/pages
  allenai/olmOCR-2-7B-1025 · journal-p001.jpg: 11 tokens (119.2s)
  allenai/olmOCR-2-7B-1025 · journal-p002.jpg: 365 tokens (181.1s)
  PaddlePaddle/PaddleOCR-VL-1.5 · journal-p001.jpg: 11 tokens (37.0s)
  PaddlePaddle/PaddleOCR-VL-1.5 · journal-p002.jpg: 288 tokens (810.0s)
  kristaller486/dots.ocr-1.5 · journal-p001.jpg: 0 tokens (63.0s)
  kristaller486/dots.ocr-1.5 · journal-p002.jpg: 0 tokens (36.7s)
  opendatalab/MinerU2.5-2509-1.2B · journal-p001.jpg: 11 tokens (47.2s)
  opendatalab/MinerU2.5-2509-1.2B · journal-p002.jpg: 343 tokens (176.3s)
  nanonets/Nanonets-OCR2-3B · journal-p001.jpg: 11 tokens (47.6s)
  nanonets/Nanonets-OCR2-3B · journal-p002.jpg: 365 tokens (162.2s)
  journal-p001.jpg: 0/11 flagged (0%)
    kristaller486/dots.ocr-1.5: dropped from the vote: returned no text
  journal-p002.jpg: 340/416 flagged (82%)
    kristaller486/dots.ocr-1.5: dropped from the vote: returned no text

2 pages, 340 of 427 slots flagged (79.6%)
reports: tests\data\pages\manyhands-out\index.html
```

82% on page two is the answer, not a bug: against `Samedi 25 Juillet 1914` two of the four surviving models return `Lamedi` and `Jameedi`, and against `bruits` they return `briro` and `bulto`. Page one is a sparse title page where survivors agree on all eleven words.

**1914 French cursive, four pages (default five):**

```text
$ manyhands eval datasets/celestine-doniau-danest/data --per-page
  10c3fa40-d683-4703-8bc4-94b48936ce85.jpg: capture 88%, flag 91%, CER 15.0%
  7f841dee-0d18-4eef-9966-f13cc9f4589c.jpg: capture 87%, flag 79%, CER 12.3%
  9ee628b4-e868-4236-a2bf-cd563acda597.jpg: capture 81%, flag 76%, CER 12.1%
  e1c22fc0-d84b-4d17-96fb-e3269b4d048d.jpg: capture 0%, flag 40%, CER 8.3%

page                                slots  flagged   flag%  capture%    CER%
----------------------------------------------------------------------------
10c3fa40-d683-4703-8bc4-94b48936c     690      627   90.9%     87.8%   15.0%
7f841dee-0d18-4eef-9966-f13cc9f45     402      316   78.6%     86.7%   12.3%
9ee628b4-e868-4236-a2bf-cd563acda     669      511   76.4%     81.1%   12.1%
e1c22fc0-d84b-4d17-96fb-e3269b4d0      15        6   40.0%      0.0%    8.3%

pages scored          4
slots                 1776
flagged slots         1460

error-capture rate    84.8%  (1105 of 1303 wrong characters sit in a flagged word)
flag rate             82.2%  (1460 of 1776 words highlighted for review)
consensus CER         13.2%

target                capture >= 70%, flag rate < 20%  [not met]
```

**20th-century French typescript, four pages (`tapuscorpus`, *Le Jardin des Caresses*):**

```text
$ manyhands eval datasets/tapus-jardin --per-page
  16_7e494_default.jpg: capture 99%, flag 75%, CER 1311.1%
  18_9f102_default.jpg: capture 61%, flag 22%, CER 12.9%
  20_21abf_default.jpg: capture 54%, flag 25%, CER 23.2%
  22_c266f_default.jpg: capture 42%, flag 20%, CER 33.3%

page                                slots  flagged   flag%  capture%    CER%
----------------------------------------------------------------------------
16_7e494_default.jpg                   20       15   75.0%     99.1% 1311.1%
18_9f102_default.jpg                  129       28   21.7%     61.4%   12.9%
20_21abf_default.jpg                  129       32   24.8%     54.4%   23.2%
22_c266f_default.jpg                  177       35   19.8%     41.9%   33.3%

pages scored          4
slots                 455
flagged slots         110

error-capture rate    79.3%  (1243 of 1568 wrong characters sit in a flagged word)
flag rate             24.2%  (110 of 455 words highlighted for review)
consensus CER         63.9%

target                capture >= 70%, flag rate < 20%  [not met]
```

`16_7e494_default.jpg` and its 1311% CER is a ground-truth coverage artefact: the ALTO transcribes only the seven-line title block (72 characters), while the models read the full page including margin numbers `85 89 97 164 53` and a decorative rule of dashes (1013 consensus characters). Those 960 characters are 61% of the dataset's error total and lift headline capture to 79.3%. Quote the per-page rows, not that number. The fourth cursive page (`0%` capture) is 15 words long with 6 wrong characters, sample size rather than signal.

**1914 French cursive, three backends (`olmocr,paddle,mineru`):**

```text
$ manyhands eval datasets/celestine-doniau-danest/data --per-page --backends olmocr,paddle,mineru
  10c3fa40-d683-4703-8bc4-94b48936ce85.jpg: capture 92%, flag 91%, CER 17.4%
  7f841dee-0d18-4eef-9966-f13cc9f4589c.jpg: capture 90%, flag 77%, CER 15.6%
  9ee628b4-e868-4236-a2bf-cd563acda597.jpg: capture 90%, flag 96%, CER 16.0%
  e1c22fc0-d84b-4d17-96fb-e3269b4d048d.jpg: capture 0%, flag 40%, CER 8.3%

page                                slots  flagged   flag%  capture%    CER%
----------------------------------------------------------------------------
10c3fa40-d683-4703-8bc4-94b48936c     684      620   90.6%     92.2%   17.4%
7f841dee-0d18-4eef-9966-f13cc9f45     387      299   77.3%     89.9%   15.6%
9ee628b4-e868-4236-a2bf-cd563acda    1835     1765   96.2%     90.0%   16.0%
e1c22fc0-d84b-4d17-96fb-e3269b4d0      15        6   40.0%      0.0%    8.3%

pages scored          4
slots                 2921
flagged slots         2690

error-capture rate    90.5%  (1465 of 1618 wrong characters sit in a flagged word)
flag rate             92.1%  (2690 of 2921 words highlighted for review)
consensus CER         16.4%

target                capture >= 70%, flag rate < 20%  [not met]
```

| backends | capture | flag rate | consensus CER |
| --- | --- | --- | --- |
| olmOCR-2, PaddleOCR-VL, MinerU2.5 | 90.5% | 92.1% | 16.4% |
| the default five | 84.8% | 82.2% | 13.2% |

Page `9ee628b4` gains 1166 extra slots because MinerU2.5 returned 1725 tokens against about 600 from other models, and with only three voters that repetition survives into the consensus.

</details>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Reference

<details>
<summary><strong>CLI flags (<code>run</code>, <code>confirm</code>, <code>eval</code>)</strong></summary>

**`manyhands run <folder>` options:**

| option | what it does |
| --- | --- |
| `--models N` | use the first N of the five defaults. Fewer models is faster, but flags more and reads worse |
| `--backends a,b,c` | pick models by Hugging Face id, by alias, or by cached folder name |
| `--out DIR` | write reports somewhere other than `<folder>/manyhands-out` |
| `--page-timeout S` | stop a model after S seconds on one page and keep what it read. Default 600 |
| `--no-cache` | re-transcribe pages that are already in the cache |
| `--no-glossary` | ignore confirmed readings for this run |
| `--json FILE` | write a folder-level summary: slots, flags and the report path per page |
| `--mode MODE` | `page` (default full-page ensemble) or `crop-cascade` (ink-segmented line crops with fast-to-heavy escalation) |
| `--uncertainty-threshold F` | combined uncertainty cutoff in `[0, 1]` replacing strict `agreement < 1.0` flagging (and controlling escalation in `crop-cascade` mode) |
| `--fast-tiers N` | number of fast-tier backends to run first in `crop-cascade` mode |
| `--logprobs / --no-logprobs` | capture per-token logprob margins and Shannon entropy during Hugging Face generation |

**`manyhands eval <dataset-dir>`** expects each page image next to an ALTO or PAGE-XML file with the same stem. It accepts the same `--models`, `--backends`, `--page-timeout`, `--no-cache`, `--mode`, `--uncertainty-threshold`, `--fast-tiers` and `--logprobs` options as `run`, plus:

| option | what it does |
| --- | --- |
| `--per-page` | print a row per page as well as the totals |
| `--limit N` | score only the first N pages |
| `--out DIR` | also write the page reports and an index there |
| `--json FILE` | write the scores as JSON |
| `--target-capture F` | the capture the `[met]` line is judged against, default 0.70 |
| `--target-flag F` | the flag rate the `[met]` line is judged against, default 0.20 |

**`manyhands confirm <page>`** walks flagged slots interactively, imports exported report decisions with `--from-json PATH`, or accepts `--slot N --reading TEXT` for scripting.

</details>

<details>
<summary><strong>Default ensemble, aliases and wall-clock performance</strong></summary>

Default ensemble in rank order (rank breaks ties the glossary does not):

| alias | model | params | weights |
| --- | --- | --- | --- |
| `olmocr` | `allenai/olmOCR-2-7B-1025` | 7B | 16.6 GB |
| `paddle` | `PaddlePaddle/PaddleOCR-VL-1.5` | 0.9B | 1.9 GB |
| `dots` | `kristaller486/dots.ocr-1.5` | 3B | 6.1 GB |
| `mineru` | `opendatalab/MinerU2.5-2509-1.2B` | 1.2B | 2.3 GB |
| `nanonets` | `nanonets/Nanonets-OCR2-3B` | 3B | 7.5 GB |

`dots.ocr-1.5` contributed nothing to any page reported here: on the two sample pages it returned zero tokens after 63s and 37s, and on all eight eval pages it hit `CUDA out of memory. Tried to allocate 27.76 GiB` on a 24 GB card because it requests the whole page at native resolution. It remains in the default five because it works on smaller images and larger cards (and `--mode crop-cascade` keeps it on compact line crops). If it fails, the footer notes it and it stops being tried after the third page. Drop it outright with `--backends` to skip those three attempts.

Other aliases that resolve to models `churro-ocr` knows: `olmocr-fp8`, `dots-mocr`, `chandra`, `deepseek`, `glm`, `infinity`, `lfm`, `churro`. Any Hugging Face id works too.

`stanford-oval/churro-3B` is opt-in and prints a notice when used: its weights carry the Qwen-research licence rather than a permissive open-source licence.

Diversity comes only from using different models. Four of the five default `churro-ocr` profiles resolve to `do_sample: False` and `olmOCR-2` to `temperature: 0.1`, so sampling one model five times returns the same answer five times. There is deliberately no temperature path.

**Measured performance (RTX 4090, 24 GB, CUDA 12.8, warm cache):**

The two sample pages with the default five took 28 minutes end to end (12:16:08 to 12:44:15):

| page | five models | what dominates it |
| --- | --- | --- |
| `journal-p001.jpg`, sparse title page, 11 words | 5m 14s | loading five sets of weights |
| `journal-p002.jpg`, dense cursive, ~400 words | 22m 46s | PaddleOCR-VL alone, 810s of it |

Excluding a nearly blank page that took 90 seconds, the eight eval pages ranged from 12 to 41 minutes each (median 15.6 minutes). `PaddleOCR-VL` alone spent 484s to 869s on the seven dense eval pages, against 42s to 418s for `olmOCR-2`. Dropping it with `--backends` roughly halves wall clock and costs one vote.

Because models run one at a time over the whole folder, a two-page folder and a two-hundred-page folder both pay for five weight loads. Budget this for a folder overnight; cached transcripts make subsequent `confirm` rebuilds free.

</details>

<details>
<summary><strong>Failure handling, limitations and non-goals</strong></summary>

Each failure mode has a defined behaviour:

- **Crash or download failure:** the rest of the ensemble votes without it and the footer names the reason. A model that fails to load or fails three pages in a row is not retried on later pages.
- **Loops:** a transcript more than half covered by an immediately repeated n-gram is dropped from the vote and named in the footer.
- **Timeouts:** after `--page-timeout` seconds (default 600) the model is stopped and partial output kept with a note. Some `churro-ocr` profiles bypass the transformers stopping criterion, so the footer reports which happened.
- **Wrong page / hallucination:** transcripts over 3x or under 1/3 of the page's median token count are dropped from the vote.
- **Empty output:** dropped like a crash so silence does not count as dissent against every word.
- **Too few voters left:** below three usable voters, outlier rules are suspended and notes say so.
- **Blank page:** if every model reads empty, consensus is empty and flagged `blank`.
- **Every model failed:** `manyhands run` exits `3` instead of reporting zero flags.
- **Duplicate backend alias:** `--backends olmocr,allenai/olmOCR-2-7B-1025` votes once and warns on stderr.

**Limitations:**

- Agreement is agreement, not accuracy. Models sharing a base architecture can be confidently wrong together.
- Case and edge punctuation are folded (`JOURNAL` and `Journal,` match), along with long s, ligatures, and typographic quotes. Letters and diacritics are never folded.
- Bounding boxes are estimates: vertical line bands are measured from ink, horizontal word position is proportional to character count.
- Multi-column and table pages align per detected line block; v1 does not reconstruct cross-column reading order.

**Non-goals:** no model training or fine-tuning, no cloud or API backends, no layout editor, no translation, no GUI app, no hosted service, and no model weights shipped in this package.

</details>

<details>
<summary><strong>Prior art, benchmarks on your material, status and development</strong></summary>

**Prior art.** [Calamari-OCR](https://github.com/Calamari-OCR/calamari) is the reference implementation for cross-model voting in HTR; if you have segmented line images and train your own models, use Calamari. **manyhands** differs by voting across heterogeneous third-party document VLMs with different output grammars, operating on whole-page scans without ground truth or pre-segmentation, and spending the disagreement on the human rather than only on a merged string.

**Run it on your own material.** Eight scored pages from two French documents is thin evidence. If you have an HTR-United dataset or any folder with ALTO or PAGE-XML ground truth, run `manyhands eval` and open an issue with your error-capture rate, flag rate, hand description, and backends.

**Status.** `1.3.0`, and the trove classifier still says Beta. Everything documented here runs and is covered by tests; the empirical evidence remains eight scored pages on one GPU.

**Development:**

```bash
git clone https://github.com/Booyaka101/manyhands
cd manyhands
python -m venv .venv && .venv/Scripts/activate    # or source .venv/bin/activate
pip install -e '.[dev]'
pytest
ruff check .
```

`backends.py` includes `repair_preset_super()`, a Python 3.12 workaround for four `churro-ocr 0.3.0` preset backends combining `@dataclass(slots=True)` with zero-argument `super()` (fixed in Python 3.13 itself). See [docs/churro-issue.md](https://github.com/Booyaka101/manyhands/blob/main/docs/churro-issue.md).

The test suite runs without a GPU or `torch` on Linux and Windows, Python 3.12 and 3.13 (`.github/workflows/ci.yml`), using frozen transcript fixtures from three default models under `tests/data/pages/.manyhands/transcripts/`.

</details>

## Licence

MIT. See [LICENSE](LICENSE).

The two sample pages under `tests/data/pages/` come from the [Célestine Doniau-Danest journal](https://github.com/HTR-United/dataset-celestine-doniau-danest) dataset, CC-BY-4.0. The eval numbers above also use [tapuscorpus](https://github.com/HTR-United/tapuscorpus), CC-BY-4.0, which is not bundled here. Both are published through HTR-United. Model weights are downloaded from Hugging Face and carry their own licences.
