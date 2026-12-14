# Rebuilding the two checkpoints

[Overview](../README.md) · [Run the released weights](strategy.md#measure-inference) · [9B model card](../model-cards/sys1-extract-9b-mix.md) · [4B model card](../model-cards/sys1-extract-4b-v3.md)

Both models start with the same 1,024 synthetic examples. Each subsequent stage starts from the previous **merged BF16** checkpoint with a fresh LoRA adapter. FP8 conversion happens after the last merge. No adapter or external calculator is needed to serve either release.

## Generate the inputs

Run from the repository root with the locked Python 3.12 environment.

```sh
uv sync --locked --group cloud
uv run --group cloud python -m sys1.practice
uv run --group cloud python -m sys1.prepare
```

The first module downloads and verifies the public practice files. The second rebuilds the [eight JSONL files](../experiments/training-files.json) on CPU and checks their SHA-256 hashes and row counts. It skips matching files and stops if a file has changed. Move a conflicting file aside before retrying.

| Training file in `data/` | Rows | How it was made |
|---|---:|---|
| `e3-real.jsonl` | 1,024 | [General generator](../sys1/documents.py) with 320 invoices, 192 orders, 192 statements, 128 payslips, 128 meetings and 64 calls |
| `e4-stage-wide.jsonl` | 432 | [Paired contrasts](../sys1/contrast_pairs.py) mixed with 128 independent examples and 48 meetings by [contrast_mix](../sys1/contrast_mix.py) |
| `e3-correct.jsonl` | 640 | [Corrections](../sys1/corrections.py) covering revised prices, relative dates, tax, balances and payroll |
| `sprint9.jsonl` | 384 | [Final 9B mix](../sys1/sprint.py) from the four pools below plus 18 meetings from the first stage |

The last stage sampled 168 examples from [task specifications and synthetic replay](../sys1/contracts.py), 72 payslips and 30 invoices from the [OCR generator](../sys1/ocr.py), 48 [bank statements](../sys1/bank.py) and 48 [missing-value examples](../sys1/missing_values.py). These four input pools are intermediate files. Concatenating the pools would produce a different training set.

**Data boundaries.** Python generates facts and answers. The task specification generator reads questions and schemas from development examples, then makes new source material. The final 384 rows contain 118 instances of 61 distinct development question/schema pairs. None match the reserved pairs. The trainer checks each input against the practice contexts. Practice answers and SOB records stay out of training.

## Training settings

The [Modal trainer](../modal_train.py) supervises only the assistant’s JSON and end token. The [value loss](../value_loss.py) spreads a specified fraction of the loss equally across scalar fields, then equally across the tokens in each field. The remaining fraction trains all completion tokens, including keys and punctuation.

Each fit uses seed 42, rank 16, alpha 32, zero dropout, a constant learning rate, AdamW with weight decay 0.01 and gradient clipping at 1.0. Two examples per microbatch and four accumulation steps give eight examples per update. The image pins PyTorch 2.13.0, Transformers 5.27.1 and PEFT 0.22.0.

| Model | Stage | GPU | Updates | Learning rate | Value loss | Token limit | Loop time |
|---|---|---|---:|---:|---:|---:|---:|
| 4B | General | H200 | 128 | 2.5e-5 | 0% | 6,144 | 265.4 s |
| 4B | Contrasts | H100 | 54 | 1.2e-5 | 0% | 4,096 | 100.5 s |
| 9B | General | H200 | 128 | 2.5e-5 | 0% | 6,144 | 337.1 s |
| 9B | Corrections | H200 | 80 | 1.7e-5 | 35% | 6,144 | 174.4 s |
| 9B | Final mix | H200 | 48 | 1.4e-5 | 18% | 7,168 | 150.2 s |

Loop time excludes queuing, setup, merging, export and evaluation. The input files reproduce byte for byte. GPU training can vary across runs.

## Train on Modal

The following commands consume GPU credits. Authenticate with Modal and use a fresh workspace volume or unique run names. Each stage writes to `runs/<run>/` locally and `/cache/checkpoints/<run>/` on the `sys1-weights-v1` volume. If you rename a stage, update both the next model path and revision. Run the stages for your chosen size in order.

### 4B

```sh
SYS1_TRAIN_GPU=H200 uv run --group cloud modal run modal_train.py \
  --run larger4 --dataset data/e3-real.jsonl --steps 128 \
  --rank 16 --lr 2.5e-5 --max-len 6144 \
  --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a

SYS1_TRAIN_GPU=H100 uv run --group cloud modal run modal_train.py \
  --run e4-l4-wide --dataset data/e4-stage-wide.jsonl --steps 54 \
  --rank 16 --lr 1.2e-5 --max-len 4096 \
  --model /cache/checkpoints/larger4/merged --revision larger4

uv run --group cloud modal run modal_quantize.py \
  --source e4-l4-wide --run e2-l4-wide --method block
```

### 9B

```sh
SYS1_TRAIN_GPU=H200 uv run --group cloud modal run modal_train.py \
  --run scale9 --dataset data/e3-real.jsonl --steps 128 \
  --rank 16 --lr 2.5e-5 --max-len 6144 \
  --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a

SYS1_TRAIN_GPU=H200 uv run --group cloud modal run modal_train.py \
  --run e3-correct --dataset data/e3-correct.jsonl --steps 80 \
  --rank 16 --lr 1.7e-5 --value-share 0.35 --max-len 6144 \
  --model /cache/checkpoints/scale9/merged --revision scale9

SYS1_TRAIN_GPU=H200 uv run --group cloud modal run modal_train.py \
  --run sprint9 --dataset data/sprint9.jsonl --steps 48 \
  --rank 16 --lr 1.4e-5 --value-share 0.18 --max-len 7168 \
  --model /cache/checkpoints/e3-correct/merged --revision e3-correct

uv run --group cloud modal run modal_quantize.py \
  --source sprint9 --run e2-sprint9 --method block
```

The [exporter](../modal_quantize.py) converts 200 text projection matrices to 128 × 128 block FP8 and configures dynamic activation scaling. Other weights remain in BF16. The original submissions used the same FP8 format.

## Evaluate a new export

```sh
uv run --group cloud modal run modal_eval.py \
  --run my9b --panel dev --decoding schema \
  --model /cache/checkpoints/e2-sprint9/merged --revision e2-sprint9
uv run --group cloud python -m sys1.report --diagnose runs/my9b-schema
uv run --group cloud python -m sys1.latency runs/my9b-schema
```

For the 4B model, use `e2-l4-wide` as the checkpoint name in both arguments and choose a fresh run name. Training, export and evaluation leave the weights on the Modal volume. The [private staging utility](../modal_stage.py) is a separate action.
