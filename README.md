# post-training-lab

**Question.** Does a supervised (SFT) stage before reinforcement learning (GRPO) help a 0.5B model solve maths word
problems, and how much of any gain is maths rather than learning the answer format?

**Status: in progress.** The code is tested and the validation check below has passed. The full study has started on a
free Colab T4 and is paused at the GPU usage limit, so there are no test results yet.

## Method

- **Model:** Qwen2.5-0.5B-Instruct (Apache-2.0), pinned revision.
- **Task:** GSM8K (MIT), pinned revision. 300 training questions, picked by hash, are held out for validation. The test
  set is GSM8K's own 1,319 questions.
- **Overlap check:** `data.py` removes any training question that matches a validation or test question exactly, matches
  after masking its numbers, or shares at least 60% of its 5-word sequences. Counts and removed questions go to
  `data/overlap.json`. This cannot show whether Qwen saw GSM8K in its own pretraining.
- **SFT:** LoRA (rank 16), one pass over GSM8K's worked solutions.
- **GRPO:** a new LoRA, 100 steps of 4 questions with 8 samples each. Samples are drawn 128 at a
  time and used over 4 steps, so they can be up to 3 updates old. Reward is 1 if
  the answer has exactly one `\boxed{}`, it holds a plain number, and the number is right. Otherwise it is 0.
- **Ablation:** GRPO with and without the SFT stage, seeds 0, 1 and 2.
- **Metrics:** strict accuracy uses the reward's rule. Lenient accuracy also accepts several boxes, units inside the
  box, or no box, and takes the last number. If strict rises and lenient does not, the model learned the format, not
  the maths. All evaluation is greedy decoding.
- **Test size:** all 1,319 questions if one evaluation is projected to take 10 minutes or less on the GPU used,
  otherwise the first 500. This rule was fixed on timing alone, before any test question was run. The projection was
  6 minutes on a Colab T4, so all 1,319 are used.

## Changes made before any test question was run

- **Answer format.** The first version asked for a last line of `#### <number>`. On 64 validation questions the
  untouched model never wrote it (strict 0%, lenient 56%), and 55 of its answers used `\boxed{}` instead. In a 5-step
  GRPO trial 1 of 160 sampled answers earned a reward, so GRPO without SFT had almost nothing to learn from. Every arm
  now uses `\boxed{}`. These figures were read off the Colab screen; that session's logs were not kept.
- **Length.** That version projected 18.1 hours on a Colab T4. GRPO went from 200 steps to 100, with larger generation
  and evaluation batches.
- **GRPO learning rate.** Raised from 2e-5 to 1e-4 by judgement, because 100 steps is short. It is checked on validation
  questions with the seed 0 GRPO-only run before the rest of the study, so that arm had a small tuning advantage.

  Rule, written before that run finished: 1e-4 is **rejected** if any of these holds, and kept otherwise.
  - Validation strict accuracy is 6 or more points below the untouched model. That is about 2 standard errors of the
    difference on the same 300 questions, assuming a quarter of the answers change between right and wrong.
  - The share of answers in the right format falls by more than 5 points.
  - The share of answers cut off at the length limit rises by more than 5 points.
  - Mean training reward in the last quarter is more than 0.10 below the first quarter. Each quarter covers only 100
    questions, so smaller moves are noise.

  A gain is not required and is not a result: one seed on 300 questions cannot show one. If 1e-4 is rejected, 2e-5 is
  tried once under the same rule. If that fails too, the design is reconsidered before any test question is run.

  Outcome: 1e-4 was kept. On the 300 validation questions, untouched model against seed 0 GRPO-only: strict 60.0% and
  60.3%, right format 89.7% and 94.0%, cut off 11.3% and 5.0%, mean length 294 and 243 tokens. Mean training reward by
  quarter was 0.451, 0.464, 0.552 and 0.493. That is no evidence of an accuracy gain. These figures were read off the
  Colab screen; the logs will be added with the full results.

## Results

<!-- results -->
No test results yet. The full study is in progress.
<!-- /results -->

`report.py` writes this table from `runs/*/test.json`. Every completion is kept in `runs/*/test_samples.jsonl`.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). Downloads about 1 GB from Hugging Face.

```bash
uv sync
uv run pytest
./run_all.sh
```

`run_all.sh` skips finished steps, so it can be stopped and restarted.

On Colab: build the upload with the command below, open `colab.ipynb` in Colab with a GPU, and run the cells in order.

```bash
git archive -o post-training-lab-v2.zip HEAD
```
