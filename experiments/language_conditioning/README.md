# Language Conditioning Tests

This directory contains offline tests for checking whether a FastWAM checkpoint
uses language context semantically or only as a narrow task identifier.

## Offline sensitivity

Run from the repository root:

```bash
python experiments/language_conditioning/test_language_conditioning.py \
  task=libero_policy_forward_idm_2cam224_1e-4 \
  +ckpt=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt \
  output_dir=runs/language_conditioning/step_021700 \
  +language_test.num_batches=10 \
  +language_test.batch_size=2
```

For a lighter smoke run, disable the probe and use one batch:

```bash
python experiments/language_conditioning/test_language_conditioning.py \
  task=libero_policy_forward_idm_2cam224_1e-4 \
  +ckpt=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt \
  output_dir=runs/language_conditioning/smoke_step_021700 \
  +language_test.num_batches=1 \
  +language_test.batch_size=1 \
  +language_test.run_linear_probe=false
```

The script evaluates these context variants:

- `clean`: original cached T5 context.
- `shuffle`: context shuffled inside the batch.
- `cross_task_shuffle`: context shuffled across different prompts when possible.
- `zero_keep_mask`: zero context with the original mask.
- `zero_full_mask`: zero context with a full-visible mask.
- `random_normal`: random context matched to the batch context mean/std.
- `random_dataset`: context sampled from another dataloader batch.

By default, the dataloader is shuffled for this diagnostic so each batch is
more likely to contain different prompts. Disable with
`+language_test.shuffle_dataset=false` if you need deterministic dataset order.

For `FastWAMPolicyForwardIDM`, the script explicitly computes:

- `forward_video`
- `idm_action`
- `policy_action`

It does not call `training_loss()`, because that method samples one branch at
random.

## Linear probe

The same run also writes a linear-probe report. With the default
`+language_test.fast_linear_probe=true`, it reads the cached T5 contexts for
all configured LIBERO tasks and repeats each fixed prompt embedding according
to the episode counts in `meta/episodes.jsonl`. The probe uses masked-mean
pooled T5 contexts to predict prompt IDs.

You can run only this fast probe without loading the video model:

```bash
python experiments/language_conditioning/test_language_conditioning.py \
  task=libero_policy_forward_idm_2cam224_1e-4 \
  +ckpt=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt \
  output_dir=runs/language_conditioning/step_021700_probe_fast \
  +language_test.num_batches=0 \
  +language_test.run_linear_probe=true \
  +language_test.fast_linear_probe=true
```

High probe accuracy means the prompt embeddings are easy to use as task IDs.
It does not by itself prove semantic language use; compare it with the context
sensitivity results.

Set `+language_test.fast_linear_probe=false` to instead collect embeddings from
sampled dataloader batches. That mode can be useful for checking the exact
batch pipeline, but deterministic cached prompts still do not test paraphrase
or compositional generalization.

## Outputs

- `offline_losses.csv`: per-batch losses for every perturbation.
- `offline_summary.json`: mean/std plus delta and ratio versus `clean`.
- `metadata.json`: prompt diversity and mask diagnostics.
- `sampled_prompts.json`: prompts seen in this run, useful for writing a variants file.
- `linear_probe_summary.json`: prompt-ID probe metrics when enabled.
- `linear_probe_prompts.json`: prompt-to-class mapping when the probe runs.
- `prompt_variant_losses.csv`: optional paraphrase/antonym losses.
- `prompt_variant_summary.json`: optional paraphrase/antonym deltas versus the source prompt.

## Paraphrase / Antonym Variants

Pass `+language_test.prompt_variants_path=/path/to/variants.json` to run
prompt variant tests. The script loads Wan's T5 encoder only for these variants,
encodes them to T5 contexts, releases the encoder, then runs the checkpoint.

Example JSON:

```json
[
  {
    "source": "put the black bowl on the plate",
    "variants": [
      {"type": "paraphrase", "name": "para_0", "text": "place the black bowl onto the plate"},
      {"type": "antonym", "name": "anti_0", "text": "move the black bowl away from the plate"}
    ]
  }
]
```

`source` and variant `text` are treated as raw task instructions and wrapped
with FastWAM's default robot-video prompt. If you provide the full prompt
yourself, set `"wrap_source": false` or `"wrap": false`.

Run:

```bash
python experiments/language_conditioning/test_language_conditioning.py \
  task=libero_policy_forward_idm_2cam224_1e-4 \
  +ckpt=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt \
  output_dir=runs/language_conditioning/variants_step_021700 \
  +language_test.num_batches=10 \
  +language_test.batch_size=2 \
  +language_test.prompt_variants_path=/path/to/variants.json
```

## Online LIBERO Text Tests

For simulator success-rate tests that perturb only the text condition, use the
standalone scripts in this directory instead of the normal LIBERO evaluator.
They keep the environment task unchanged and change only what is passed to
`model.infer_action()`.

Supported modes:

- `clean`: normal T5 prompt for the LIBERO task.
- `wrong_prompt`: use another LIBERO task prompt while executing the original environment task.
- `zero_context`: encode the correct T5 prompt, then pass an all-zero context tensor.
- `random_context`: encode the correct T5 prompt, then replace it with random context matched to mean/std.
- `custom_prompt`: pass a custom task description or full prompt.
- `prompt_map`: load per-task prompt replacements from JSON.
- `empty_prompt`: pass an empty prompt string.

Single-task smoke test:

```bash
python experiments/language_conditioning/eval_libero_text_conditioning_single.py \
  task=libero_policy_forward_idm_2cam224_1e-4 \
  ckpt=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt \
  EVALUATION.dataset_stats_path=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/dataset_stats.json \
  EVALUATION.task_suite_name=libero_object \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=2 \
  EVALUATION.output_dir=runs/language_conditioning/online_smoke_clean \
  EVALUATION.save_rollout_video=false \
  EVALUATION.visualize_future_video=false \
  +LANGUAGE_TEST.mode=clean
```

Multi-GPU suite run:

```bash
python experiments/language_conditioning/run_libero_text_conditioning_manager.py \
  task=libero_policy_forward_idm_2cam224_1e-4 \
  ckpt=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt \
  EVALUATION.dataset_stats_path=/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/libero_policy_forward_idm_2cam224_1e-4/policy_forward_idm_8gpu_workers0/dataset_stats.json \
  EVALUATION.output_dir=runs/language_conditioning/online_libero_object_wrong_prompt \
  'MULTIRUN.task_suite_names=[libero_object]' \
  MULTIRUN.num_gpus=8 \
  MULTIRUN.max_tasks_per_gpu=1 \
  EVALUATION.num_trials=50 \
  EVALUATION.save_rollout_video=false \
  EVALUATION.visualize_future_video=false \
  +LANGUAGE_TEST.mode=wrong_prompt
```

Run the same command with `+LANGUAGE_TEST.mode=clean`, `zero_context`, and
`random_context`, then compare `summary.json` and `task_success_rates.csv`.
