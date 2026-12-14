# System One Extraction

Two Qwen3.5 models that turn emails, OCR text and transcripts into JSON. Give the model a document, a question and a JSON Schema. It answers in one generation.

**[9B weights](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix)** · **[4B weights](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3)** · [Run an example](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix#run-the-example) · [Training recipe](docs/training.md) · [Evaluation](docs/strategy.md) · [Challenge leaderboard](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026#leaderboard)

I built these models for the **Interfaze System One Extraction Challenge** in Bengaluru on 13 December 2026. The 9B was my highest-scoring entry. The 4B answered the same development requests in **35% less time** on average.

## Choose a model

| Merged FP8 checkpoint | Mean | Median | p95 | Weight shards |
|---|---:|---:|---:|---:|
| [4B · faster inference](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3) | **1.24 s** | 0.99 s | 2.68 s | 5.51 GB |
| [9B · higher accuracy](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix) | **1.90 s** | 1.51 s | 4.27 s | 11.91 GB |

I measured **98 identical requests per model** on a warmed Modal RTX PRO 6000, using vLLM 0.29.0, one request at a time. Timing includes chat formatting and generation. It excludes model loading and network travel. Both models returned 98 schema-valid responses with zero truncations. [Protocol and reproduction](docs/strategy.md#measure-inference) · [Aggregate results](experiments/latency.json)

![Mean request time by document type. The 4B was faster across all five categories. Meetings took 2.65 seconds on the 4B and 4.06 seconds on the 9B.](docs/latency.svg)

### Hidden challenge results

| Submission | Event points | Benchmark quality | Value accuracy | Email | OCR | Transcripts |
|---|---:|---:|---:|---:|---:|---:|
| 4B | 74.30 | 73.99% | 60.8% | 81.7% | 63.1% | 32.2% |
| **9B** | **74.82** | **75.63%** | **65.0%** | **85.9%** | **67.5%** | **35.3%** |

These are the organizer’s scores. The last three columns break down value accuracy by source. The event weighted benchmark quality at 90% and speed at 10%. The latency measurements above come from a separate practice run. [All four submissions and scoring details](model-cards/sys1-extract-9b-mix.md#the-challenge-and-the-four-submissions)

## What made a difference

> PO-82 covers 12 boxes of folders and one stapler. Cancel the stapler only. Change the folders to 10 boxes.

The buyer cancelled a line. The order is still active. For a schema that asks for the final state, the expected answer is

```json
{
  "active_po": "PO-82",
  "cancelled_po": null,
  "cancelled_lines": 1,
  "folder_boxes": 10
}
```

Getting the missing values right accounted for **1.50 of the 2.19 percentage points** of practice value accuracy gained between my first and final 9B submissions. Several parts of training changed together, so this tells us where the gain appeared. [Field analysis](docs/strategy.md#where-the-9b-improved)

Three choices shaped the training data.

- **Vary the keys.** The practice set had 441 paths for calculated fields but just 42 distinct descriptions. I varied nesting and names while preserving the requested calculation.
- **Calculate before rendering.** Python generated the underlying transactions and computed monetary targets in integer paise. I then rendered documents with broken columns, revisions and distractors.
- **Make plausible mistakes visible.** A single ₹900 item has the highest unit price. Ten ₹200 items have the larger line total. Examples like this distinguish two questions that often share the same answer.

**Check financial amounts independently.** Both 9B entries missed all 31 final order totals selected by my practice filter. A valid JSON object can contain a wrong number. The models expect English text, including OCR or transcripts for images and audio.

## Reproduce the data and checks

Use [uv](https://docs.astral.sh/uv/) and Python 3.12. The commands below run on CPU. They download a [pinned public practice snapshot](https://huggingface.co/datasets/interfaze-ai/system-one-extraction/tree/e0a065716e0a3d053f20a59854eaf7f7fbe8499e) and regenerate the synthetic training inputs.

```sh
git clone https://github.com/suraj-ranganath/sys-1-extraction.git
cd sys-1-extraction
uv sync --locked --group cloud
uv run --group cloud python -m sys1.practice
uv run --group cloud python -m sys1.audit
uv run --group cloud python -m sys1.prepare
uv run --group cloud pytest -q
uv run --group cloud ruff check .
```

The preparation step verifies all eight outputs against the [training manifest](experiments/training-files.json). Generated data, raw predictions and checkpoints stay out of Git. The [training guide](docs/training.md) and [evaluation guide](docs/strategy.md) give the Modal GPU commands and pinned model revisions.

### Explore the repository

| Start here | What it contains |
|---|---|
| [Training](docs/training.md) | Both model lineages, learning rates, loss weights and FP8 export |
| [Evaluation](docs/strategy.md) | Data splits, timing boundaries, paired comparisons and limitations |
| [Trial ledger](experiments/results.tsv) · [Finalists](experiments/finalists.json) | Aggregate results, including experiments that failed |
| [Core package](sys1/) · [Research utilities](research/) · [Tests](tests/) | Document generation, grading, diagnostics and regression tests |
| [9B model card](model-cards/sys1-extract-9b-mix.md) · [4B model card](model-cards/sys1-extract-4b-v3.md) | Usage, hardware, training times and intended use |

I used the [Structured Output Benchmark evaluator](sys1/vendor/README.md) under its [MIT license](sys1/vendor/LICENSE). I kept SOB records, practice documents and practice answers out of training. Some development questions and schemas were reused with fresh synthetic documents and labels. The two model releases carry their own Apache 2.0 licenses.
