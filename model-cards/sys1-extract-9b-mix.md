---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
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

# System One 9B · Extracting structured data from messy documents

I fine-tuned [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) to answer a question about a document and return a single JSON object that follows a supplied schema. This was my highest-scoring entry in the [Interfaze System One Extraction Challenge](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026).

**74.82 event points · 75.63% benchmark quality · 65.0% value accuracy** on the hidden challenge evaluation.

I measured **1.90 seconds per request** on 98 development documents. My [4B checkpoint](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3) averaged **1.24 seconds** on those same requests. The 9B scored 4.2 percentage points higher on hidden value accuracy and earned 0.52 more event points.

[Source code](https://github.com/suraj-ranganath/sys-1-extraction) · [Inference latency](#inference-latency) · [Run the example](#run-the-example) · [Training recipe](#training-the-released-checkpoint) · [Challenge leaderboard](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026#leaderboard) · [Structured Output Benchmark](https://interfaze.ai/leaderboards/structured-output-benchmark) · [Scoring code](https://github.com/InterfazeAI/sob/tree/276353b15b2a8641cfd3829beb758897b7c2489f) · [Practice data](https://huggingface.co/datasets/interfaze-ai/system-one-extraction) · [Submitted weights](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix/tree/6905fbae058ae0b70169989fdf9bbd882610a052)

## What the model has to figure out

Suppose a buyer writes “Cancel the stapler on PO-82. Change the folder order from 12 boxes to 10.” The order is still active. A field asking for a cancelled **order** should be `null`, a count of cancelled **lines** should be `1`, and the final quantity of folders should be `10`. All three answers depend on interpreting the same sentence.

On the practice set, **about 69% of the field accuracy gain over my previous 9B entry came from getting missing values right**. The [field analysis](#what-improved-on-practice) shows how I measured that.

The model takes **text**. Pass the original email thread, OCR text from a document, or a speaker-labelled transcript. The challenge groups invoices, bank statements and payslips under *image*, and calls and meetings under *audio*. My extraction pipeline consumes the text representations of those sources.

## The challenge and the four submissions

I entered individually at Lossfunk in Bengaluru on **13 December 2026**. The event ran from 11:00 to 19:00 IST, with at most four submissions by 18:00. The task was to post-train a model in the 9B size class or smaller for long-context extraction through a chat completions API. The organizers ran the submitted weights with vLLM on an NVIDIA RTX PRO 6000.

Interfaze used a private variant of the [Structured Output Benchmark (SOB)](https://github.com/InterfazeAI/sob). The public evaluator measures exact field values, token overlap, schema validity, path recall, structural coverage, type correctness and perfect responses. A schema violation can wipe out credit for otherwise correct values. The event combined overall benchmark quality with average end-to-end latency.

```text
event points = 0.90 × quality_percent + 10 × max(0, 1 − mean_seconds / 30)
```

Below 30 seconds, saving 2.7 seconds offsets one percentage point of benchmark quality. I used that trade-off to decide when a smaller model was worth a submission.

| Submitted (IST) | Model and change | Quality | Value accuracy | Event points |
|---|---|---:|---:|---:|
| 13:01 | 4B · initial arithmetic training | 72.30% | 55.4% | 72.04 |
| 14:05 | 9B · broader synthetic mix, FP8 | 75.20% | 63.2% | 74.49 |
| 14:45 | [4B · targeted second stage, FP8](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3) | 73.99% | 60.8% | 74.30 |
| 15:28 | **9B · mixed final stage, FP8** | **75.63%** | **65.0%** | **74.82** |

| Hidden-set value accuracy | Email | OCR documents | Transcripts |
|---|---:|---:|---:|
| First 4B | 74.3% | 57.0% | 31.4% |
| First 9B | 81.4% | 66.0% | 35.1% |
| Faster 4B | 81.7% | 63.1% | 32.2% |
| **This 9B** | **85.9%** | **67.5%** | **35.3%** |

I submitted this checkpoint **4 hours 28 minutes after the start**. The organizer's dashboard reported 540 documents and showed 8th place at 15:38 IST. After submissions closed, my rank was **24th** when I checked on 14 December. The two challenge tables use the organizer’s rounded figures. The public SOB leaderboard runs a different evaluation.

## Inference latency

I timed all four entries on the same **98 development documents**. These are my own measurements. The event scores above retain the organizer’s original scoring and timing protocol.

| Development run | Mean | Median | p95 | Schema valid |
|---|---:|---:|---:|---:|
| First 4B | 1.75 s | 1.35 s | 4.01 s | 98/98 |
| First 9B | 1.95 s | 1.53 s | 4.27 s | 98/98 |
| [Faster 4B](https://huggingface.co/suraj-ranganath/sys1-extract-4b-v3) | **1.24 s** | **0.99 s** | **2.68 s** | 98/98 |
| **This 9B** | **1.90 s** | **1.51 s** | **4.27 s** | 98/98 |

My [Modal worker](https://github.com/suraj-ranganath/sys-1-extraction/blob/main/modal_eval.py) used an RTX PRO 6000 with vLLM 0.29.0, one request at a time. After a warm-up, I timed chat formatting through generation with schema constraints, temperature zero, thinking and prefix caching off, and a 2,048-token output limit. The timer excludes model loading and network travel. No response reached the output limit. See [aggregate timings](https://github.com/suraj-ranganath/sys-1-extraction/blob/main/experiments/latency.json) and [reproduction instructions](https://github.com/suraj-ranganath/sys-1-extraction/blob/main/docs/strategy.md).

## How I chose the training data

**Start with the question behind each key.** I audited the [130-record practice snapshot](https://huggingface.co/datasets/interfaze-ai/system-one-extraction/tree/e0a065716e0a3d053f20a59854eaf7f7fbe8499e). Of 1,703 answer fields, I classified 843 as calculations based on their schema paths. They used 441 paths but only 42 distinct descriptions. Across held-out OCR layouts, all 559 computed fields had a description seen on another layout. Only 352 had a matching path. I varied the field names and nesting while keeping the underlying operations well defined.

**Generate the facts before the prose.** I built synthetic ledgers, invoices, orders and transcripts in Python. For financial examples I used integer paise to calculate targets, then rendered the same kinds of facts in different layouts with Indian digit grouping, line breaks, damaged columns and corrections. This let me distinguish the highest unit price from the largest taxable line, or a revised date from an entirely new order. The submitted model produces the answer in one generation. There is no external calculator or second model at inference.

**Teach the difference between missing and zero.** A missing advance percentage can be `null`. A sum over an empty set can be `0` when the schema says so. I generated documents with plausible distractors, such as a billing address but no separate shipping address, and changed facts that should affect only a subset of the answers.

**Protect the evaluation.** I used a 32-document screen within a 98-document development set. I reserved 32 more records for comparing the shortlisted models, including unseen invoice and statement layouts. I held prompts, decoding, hardware and scoring fixed for paired comparisons. I used the public SOB evaluator and trained on synthetic documents and labels. I excluded [SOB records](https://huggingface.co/datasets/interfaze-ai/sob), practice source documents and practice reference answers from training.

There is intentional overlap in **task wording**. In the final 384 training examples, 118 reused 61 distinct public development question-and-schema pairs with newly generated documents and targets. None matched the reserved question-and-schema pairs. The practice results informed model selection and should be read as diagnostics.

## Training the released checkpoint

I ran 26 completed training trials on Modal across the project. This model descends from **three sequential LoRA fits**, each on a single NVIDIA H200. I merged each adapter into BF16 weights before the next stage. The first stage also supplied the weights for my earlier 9B submission.

| Stage | Examples | Steps | Learning rate | Field loss share | Training loop |
|---|---:|---:|---:|---:|---:|
| 1 · General extraction and arithmetic | 1,024 | 128 | 2.5e-5 | 0% | 337.1 s |
| 2 · Corrections, dates and amounts | 640 | 80 | 1.7e-5 | 35% | 174.4 s |
| 3 · Combined training mix | 384 | 48 | 1.4e-5 | 18% | 150.2 s |

The three loops took **11 minutes 2 seconds** in total, excluding setup, merging, conversion, evaluation and the other trials. They processed 4,038,013 tokens, including 371,228 supervised tokens. The 2,048 training examples contained 2,024 distinct prompts.

- **Stage 1** covered 320 invoices, 192 orders, 192 statements, 128 payslips, 128 meetings and 64 calls. This gave the model practice with long ledgers and conversations alongside shorter records.
- **Stage 2** emphasized revised prices and quantities, pre-rounding tax, payroll, balance summaries and relative dates. I kept meetings and calls in the mix to preserve transcript extraction.
- **Stage 3** drew 168 examples from a pool mixing public task specifications with fresh synthetic tasks, 72 payslips, 30 invoices, 48 bank statements, 48 examples from the missing-value curriculum and 18 meetings.

I supervised the assistant's JSON completion and end token, with thinking disabled. The field loss share distributes that fraction of the loss equally across scalar values and divides each value's share among its tokens. The rest covers all completion tokens. This gives short fields like counts more influence while retaining supervision on keys and syntax.

I used rank 16, alpha 32 and zero dropout on language-model attention and MLP projections, AdamW with weight decay 0.01, gradient clipping at 1.0, seed 42 and an effective batch of eight (two examples × four accumulation steps). Sequence limits were 6,144, 6,144 and 7,168 tokens. Training used PyTorch 2.13.0, Transformers 5.27.1 and PEFT 0.22.0.

For the release I converted 200 text projection matrices to 128 × 128 block FP8 with dynamic activations, retaining BF16 for the other model weights. The four weight shards total about **11.91 GB**. This is a merged checkpoint, so no separate adapter is required.

## Which experiments changed the decision

| Comparison | What I observed | Decision |
|---|---|---|
| Matched pairs vs independent examples | I changed one schema description on the same document, for example from summing debits to summing credits. With equal training token counts, the paired and independent 4B runs scored 72.523 and 72.520 on development. Both truncated three meetings. | Keep targeted contrasts in a broader mix. Pairing alone showed no clear benefit. |
| More steps on the same generator | Another 144 steps from the first 9B model reduced the development estimate by 0.32 points. | Spend the last training budget on different examples. |
| Payslip specialist | It got 15 of 48 separate synthetic payslips fully correct, up from six. It also lost two perfect development records. | Keep payslips in the mix without relying on their unknown share of the hidden set. |
| Missing-value specialist vs this model | The specialist had better practice field accuracy, 64.17% vs 63.34%. This model completed two additional documents perfectly and scored slightly higher overall. | Choose the mixed model. The estimated gap of 0.08 points was too small to establish a clear winner. |

I also used Gemini 4 Neon to vary the wording of eight email templates for a separate 48-order test. Python supplied the facts and labels. Those templates stayed out of training.

### What improved on practice

For this separate quality analysis I combined the 98 development documents with the 32 reserved documents. Both 9B submissions produced valid responses on all 130 records. The practice score estimates use the full panel and its measured durations.

| All 130 practice records | First 9B | This 9B |
|---|---:|---:|
| Exact field accuracy | 61.15% | 63.34% |
| Weighted perfect response rate, text and OCR | 5.02% | 7.17% |
| Benchmark quality estimate | 74.65% | 75.51% |
| Event score estimate | 76.54 | 77.33 |

Outside meetings, correct explicit nulls rose from **68 to 88 of 98**. Present values incorrectly marked null rose from one to two. I split each record's awarded field score among its matching values, retaining the evaluator's weights and gates. Correct nulls contributed 1.50 of the 2.19 percentage points gained. This describes where the gain appeared. Several training choices changed together.

Both newly perfect records had **two** earlier errors. One invoice needed a threshold count and total GST before rounding. An email needed an absent advance and the number of surviving items that changed. Looking only at records one field away from perfect would have missed both.

The practice score gain was **+0.79** points (paired 95% bootstrap interval +0.28 to +1.37, resampling within document families). The official gain over my first 9B submission was **+0.33**.

## Run the example

On an FP8-capable GPU host with [vLLM 0.29.0](https://docs.vllm.ai/en/v0.29.0/cli/serve/), start a text-only chat completions server. The revision pins the exact competition weights.

```bash
vllm serve suraj-ranganath/sys1-extract-9b-mix \
  --revision 6905fbae058ae0b70169989fdf9bbd882610a052 \
  --host 127.0.0.1 --dtype bfloat16 --language-model-only \
  --max-model-len 49152 --max-num-seqs 1
```

Send the question and schema together. I pass the schema a second time to the [structured decoder](https://docs.vllm.ai/en/latest/features/structured_outputs/) so it can enforce the output shape.

```python
import json
import httpx

model = "suraj-ranganath/sys1-extract-9b-mix"
context = (
    "PO-82: 12 boxes of folders and one stapler.\n"
    "Buyer update: Cancel the stapler only. Change folders to 10 boxes."
)
fields = {
    "active_po": {"type": "string", "description": "Order still in force."},
    "cancelled_po": {
        "type": ["string", "null"],
        "description": "ID of a whole order cancelled, or null if none.",
    },
    "cancelled_lines": {"type": "integer", "description": "Count of removed lines."},
    "folder_boxes": {"type": "integer", "description": "Final box count."},
}
schema = {
    "type": "object",
    "properties": fields,
    "required": list(fields),
    "additionalProperties": False,
}
prompt = (
    f"Context:\n{context}\n\nQuestion: What is the final order state?\n\n"
    f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
    "Return ONLY the JSON object."
)
response = httpx.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": model,
        "messages": [
            {"role": "system", "content": "Use only the context. Return JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "order", "schema": schema},
        },
    },
    timeout=120,
)
response.raise_for_status()
print(json.loads(response.json()["choices"][0]["message"]["content"]))
```

Expected JSON for this illustrative order

```json
{"active_po": "PO-82", "cancelled_po": null, "cancelled_lines": 1, "folder_boxes": 10}
```

## Limits and intended use

- Use this model for draft extraction from English documents and transcripts. Give each field a description, specify units and rounding, and allow `null` where information may be absent.
- **Check financial arithmetic independently.** On practice, neither 9B submission got any of the 31 final-order amounts identified by my field-description filter exactly right. Schema constraints can still produce plausible but incorrect numbers.
- Audio was the weakest official category at 35.3% value accuracy. Speaker attribution and revisions deserve review. I did not evaluate raw image or audio ingestion.
- The base configuration allows 262,144 tokens. I capped the evaluation worker at 49,152 tokens and did not validate the full native window. Latency depends on input length, generation length, hardware and concurrency.

Released by [Suraj Ranganath](https://huggingface.co/suraj-ranganath) under [Apache 2.0](https://huggingface.co/suraj-ranganath/sys1-extract-9b-mix/blob/main/LICENSE).
