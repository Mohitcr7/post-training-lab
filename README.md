# post-training-lab

**Question.** Does a supervised (SFT) stage before reinforcement learning (GRPO) help a 0.5B model solve maths word
problems, and how much of any gain is maths rather than learning the answer format?

**Status.** The code is tested. The full study has not been run yet, so there are no results.

## Method

- **Model:** Qwen2.5-0.5B-Instruct (Apache-2.0), pinned revision.
- **Task:** GSM8K (MIT), pinned revision. 300 training questions, picked by hash, are held out for validation. The test
  set is GSM8K's own 1,319 questions.
- **Overlap check:** `data.py` removes any training question that matches a validation or test question exactly, matches
  after masking its numbers, or shares at least 60% of its 5-word sequences. Counts and removed questions go to
  `data/overlap.json`. This cannot show whether Qwen saw GSM8K in its own pretraining.
- **SFT:** LoRA (rank 16), one pass over GSM8K's worked solutions.
- **GRPO:** a new LoRA, 100 steps of 4 questions with 8 samples each. Samples are drawn 128 at a
  time and used over 4 steps, so they can be up to 3 updates old. Reward is 1 if the last line is `#### <number>`,
  the number is right, and `####` appears once. Otherwise it is 0.
- **Ablation:** GRPO with and without the SFT stage, seeds 0, 1 and 2.
- **Metrics:** strict accuracy uses the reward's rule. Lenient accuracy takes the last number anywhere. If strict rises
  and lenient does not, the model learned the format, not the maths. All evaluation is greedy decoding.
- **Test size:** all 1,319 questions if one evaluation is projected to take 10 minutes or less on the GPU used,
  otherwise the first 500. This rule was fixed on timing alone, before any test question was run.

## Results

<!-- results -->
Not run yet.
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
git archive -o post-training-lab.zip HEAD
```
