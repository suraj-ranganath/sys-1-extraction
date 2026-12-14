# Evaluation and experiment design

[Overview](../README.md) · [Training](training.md) · [Aggregate timings](../experiments/latency.json) · [Finalist results](../experiments/finalists.json)

## Measure inference

Run the [CPU setup](../README.md#reproduce-the-data-and-checks) through `sys1.practice` first. Evaluating the released models does not require generating the training inputs. The two Modal commands use paid GPU time. The remaining commands score the saved predictions on CPU.

```sh
uv run --group cloud modal run modal_eval.py \
  --run release4 --panel dev --decoding schema \
  --model suraj-ranganath/sys1-extract-4b-v3 \
  --revision 56daf22d7a791abea802fb4c0a678464b680cc19

uv run --group cloud modal run modal_eval.py \
  --run release9 --panel dev --decoding schema \
  --model suraj-ranganath/sys1-extract-9b-mix \
  --revision 6905fbae058ae0b70169989fdf9bbd882610a052

uv run --group cloud python -m sys1.latency runs/release4-schema runs/release9-schema
uv run --group cloud python -m sys1.report --diagnose runs/release4-schema runs/release9-schema
```

Each revision pins the weights and tokenizer. The original measurements used these checkpoints on the Modal volume before publication. A repeat with the same run name resumes missing requests. For a new timing sample, use new names.

### What the timer includes

The [worker](../modal_eval.py) runs vLLM 0.29.0 on one NVIDIA RTX PRO 6000 Blackwell Server Edition. It loads the model, warms up with a prompt capped at four generated tokens, then handles one request at a time. The clock starts before applying the chat template and stops when generation returns. It covers formatting, schema setup, prefill and decoding. It excludes model loading, queue time, network travel, parsing and scoring. First-use compilation may still contribute.

The serving limit is 49,152 tokens with at most 2,048 output tokens. Generation uses temperature zero, thinking disabled, JSON Schema constraints and no prefix caching. The worker receives prompts, IDs and schemas. Reference answers stay with the CPU scorer.

[Latency reporting](../sys1/latency.py) verifies the ordered request digest, evaluator hash, dataset revision, worker hardware and vLLM version. It rejects partial runs, duplicate IDs and mismatched settings. The mean is the arithmetic average of all 98 durations. Median and p95 use linear interpolation over individual requests. There was one observation per document per model. These numbers describe this serial workload, so they may differ from a batched service or an end-to-end API call.

| Document type | Count | 4B mean | 9B mean |
|---|---:|---:|---:|
| Phone calls | 13 | 0.58 s | 0.93 s |
| Email threads | 26 | 0.86 s | 1.32 s |
| GST invoices | 25 | 1.02 s | 1.55 s |
| Bank statements | 20 | 1.46 s | 2.22 s |
| Meetings | 14 | 2.65 s | 4.06 s |
| **All requests** | **98** | **1.24 s** | **1.90 s** |

The [chart generator](../research/latency_chart.py) reads only the [published aggregates](../experiments/latency.json). Run `uv run --group cloud python -m research.latency_chart` to rebuild the README figure.

## What the panels measure

The [pinned snapshot](https://huggingface.co/datasets/interfaze-ai/system-one-extraction/tree/e0a065716e0a3d053f20a59854eaf7f7fbe8499e) includes 130 records. [Panel construction](../sys1/practice.py) sorts IDs within layouts and applies fixed quotas.

| Panel | Documents | Purpose |
|---|---:|---|
| `smoke` | 7 | Request and schema checks |
| `screen` | 32 | Quick comparisons |
| `dev` | 98 | Screen plus 66 additional documents for selection and error analysis |
| `holdout` | 32 | Finalist comparison, including every modern invoice and debit/credit column statement |
| `all` | 130 | Retrospective analysis across both panels |

The reserved set informed the final selection. Treat the practice results as diagnostics. The organizer evaluated independently on a hidden workload. I retained the organizer’s event points without substituting the worker timings into them.

## Scoring and selection

The [public SOB code](../sys1/vendor/README.md) grades each response. The [panel scorer](../sys1/score.py) combines exact field values, token overlap, schema validity, path recall, structural coverage, type precision and perfect responses. Difficulty weights affect the aggregates. Only the perfect-response component excludes audio. Schema errors can erase value credit. A final corrected field can unlock a perfect response.

For model selection I used the practice estimate `0.9 × quality_percent + 10 × max(0, 1 − mean_seconds / 30)`. The [audit](../experiments/audit.json) also fits modality weights to reference results. Those fitted weights serve only as a sensitivity check. The primary practice estimate uses the panel’s own difficulty distribution.

The report resamples paired records within document families 3,000 times. Intervals describe uncertainty from the panel composition. They do not capture training seed variation or a different mix of hidden documents. The optional repair analysis replaces errors with reference values on copies **after inference** to estimate where further work could help.

## Where the 9B improved

My [audit](../sys1/audit.py) classified 843 of 1,703 answer fields as calculations by their paths. When each OCR layout was held out in turn, **559 of 559** computed fields had a previously seen description, compared with **352 of 559** for exact JSON paths. I varied the names and layouts while keeping the requested operations explicit.

On the 130 records, the first 9B and the final mixed 9B scored **61.15% and 63.34%** in exact field accuracy. Outside meetings, the number of correctly returned nulls rose from 68 to 88 out of 98. The number of present values incorrectly answered with null rose from one to two.

[Field attribution](../sys1/finalists.py) splits each record’s awarded exact-value points across correct leaves, retaining the evaluator’s gates and difficulty weights. Correct nulls gained 1.50 points, other non-meeting values gained 0.62 and meetings gained 0.06. The components round independently. This decomposition describes where the improvement occurred. It cannot isolate the effect of one training change.

| Experiment | Evidence | Decision |
|---|---|---|
| Paired schema changes vs independent examples | With matched token counts, the two 4B practice estimates differed by 0.003 points. Both truncated three meetings. | Keep contrasts inside a larger mixture. |
| Longer training on the same generator | Another 144 steps from the first 9B reduced the development estimate by 0.32 points. | Change the examples before extending training. |
| Payslip specialization | Exact synthetic payslips rose from 6 to 15 of 48. The model lost two perfect development records. | Include payslips alongside invoices and orders. |
| Missing values vs final mix | The specialist led on field accuracy. The mixed run completed two more full records and led the 130-document estimate by 0.08 points. | Submit the mixed model, with a small and uncertain margin. |

## Reading the artifacts

The [trial ledger](../experiments/results.tsv) uses original run names and short commit IDs from the competition workspace. The commit IDs are historical metadata. The public repository starts with the cleaned release. The four entries in submission order are `arith-v2-iid`, `e2-scale9`, `e2-l4-wide` and `e2-sprint9`. Only the last two have published weights.

The [research utilities](../research/) include optional analyses for earlier runs. Some depend on saved model outputs, a pinned pairs archive or separate email templates. These inputs are outside the public release. Neither the released training recipe nor the latency comparison requires them. The [accounting probe](../sys1/reconcile.py) runs offline. The submitted models answer directly.
