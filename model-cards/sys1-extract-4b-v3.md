---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
- en
tags:
- information-extraction
- structured-output
- json-schema
- fp8
- vllm
- document-understanding
---

# System One 4B · Schema-guided extraction

This was my fastest submission to the [Interfaze System One Extraction Challenge](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026). I fine-tuned [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) to turn a document, question and JSON Schema into one JSON object.

**1.24 seconds per request** on my 98-document development set. The 4B used about 35% less time per request than the [mixed 9B](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix) on the same workload. The 9B led by 4.2 percentage points of value accuracy in the challenge.

[Source and evaluation code](https://github.com/suraj-ranganath/sys-1-extraction) · [Training recipe](https://github.com/suraj-ranganath/sys-1-extraction/blob/main/docs/training.md) · [Complete example](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix#run-the-example)

## Inference latency

| My development set | Mean | Median | p95 | Schema valid |
|---|---:|---:|---:|---:|
| **4B** | **1.24 s** | **0.99 s** | **2.68 s** | 98/98 |
| [9B](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix) | 1.90 s | 1.51 s | 4.27 s | 98/98 |

I timed one request at a time on a warmed Modal RTX PRO 6000 with vLLM 0.29.0, schema constraints and prefix caching off. The timer includes formatting and generation and excludes model loading and network travel. Neither run truncated a response. See [timing by document type](https://github.com/suraj-ranganath/sys-1-extraction/blob/main/experiments/latency.json).

## Challenge results

| Official result | This 4B | [Mixed 9B](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix) |
|---|---:|---:|
| Event points | 74.30 | **74.82** |
| Benchmark quality | 73.99% | 75.63% |
| Value accuracy | 60.8% | 65.0% |
| Email value accuracy | 81.7% | 85.9% |
| OCR value accuracy | 63.1% | 67.5% |
| Transcript value accuracy | 32.2% | 35.3% |
| Weight shards | 5.51 GB | 11.91 GB |

I submitted the [4B weights](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3/tree/56daf22d7a791abea802fb4c0a678464b680cc19) at **14:45 IST on 13 December 2026** in Bengaluru. The [challenge](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026#leaderboard) used a private variant of the [Structured Output Benchmark](https://interfaze.ai/leaderboards/structured-output-benchmark) and weighted benchmark quality at 90% and speed at 10%. The scores above use the organizer’s hidden evaluation. I measured the latency table separately.

## How I trained it

The model went through two rounds of assistant-only LoRA training on Modal, starting from Qwen3.5-4B. I generated synthetic documents and calculated the targets in Python. I kept the [practice documents](https://huggingface.co/datasets/interfaze-ai/system-one-extraction) and their answers out of training and used no SOB training records.

| Stage | GPU | Examples | Steps | Learning rate | Training loop |
|---|---|---:|---:|---:|---:|
| Broad extraction | H200 | 1,024 | 128 | 2.5e-5 | 265.4 s |
| Targeted contrasts and review | H100 | 432 | 54 | 1.2e-5 | 100.5 s |

The first stage covered invoices, statements, orders, payslips, calls and meetings. For the second stage I combined 256 paired examples, 128 independent examples and 48 meeting examples. One important contrast was a buyer cancelling an item on an active order versus replacing the entire order. Another was the line with the highest unit price versus the line with the highest taxable amount.

I used rank 16, alpha 32, zero dropout, AdamW, batch size eight after accumulation, seed 42 and cross-entropy on the JSON completion and end token. The two loops took **6 minutes 6 seconds** in total, excluding setup, merging, evaluation and export. I merged the adapters before converting 200 text projection matrices to 128 × 128 block FP8 with dynamic activations. Other model weights remain in BF16. No adapter needs to be loaded separately.

## Using the checkpoint

Supply English text, OCR output or a speaker-labelled transcript. Start [vLLM](https://docs.vllm.ai/en/v0.29.0/cli/serve/) on an FP8-capable GPU host.

```bash
vllm serve suraj-ranganath/sys1-extract-4b-v3 \
  --revision 56daf22d7a791abea802fb4c0a678464b680cc19 \
  --host 127.0.0.1 --dtype bfloat16 --language-model-only \
  --max-model-len 49152 --max-num-seqs 1
```

Use the [complete Python example](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix#run-the-example) with `model = "suraj-ranganath/sys1-extract-4b-v3"`. I used temperature zero, thinking disabled and schema-constrained output capped at 2,048 tokens. The chat template defaults to non-thinking generation.

Review money, revisions, names and dates against the source. A syntactically valid response can contain incorrect calculations or omit an implied date. Raw images, raw audio and the full 262,144-token native context were outside my evaluation.

Released by [Suraj Ranganath](https://huggingface.co/suraj-ranganath) under [Apache 2.0](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3/blob/main/LICENSE).
