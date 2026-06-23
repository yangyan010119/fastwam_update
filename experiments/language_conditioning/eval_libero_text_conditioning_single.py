import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBERO_EXP_DIR = PROJECT_ROOT / "experiments" / "libero"
for path in (PROJECT_ROOT, LIBERO_EXP_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.libero.eval_libero_single import (  # noqa: E402
    NumpyEncoder,
    _denormalize_action,
    _get_max_steps,
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
    _resolve_dataset_stats_path,
    _resolve_eval_device,
)
from experiments.libero.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    save_rollout_video,
)
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor  # noqa: E402
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from fastwam.utils.pytorch_utils import set_global_seed  # noqa: E402
from libero.libero import benchmark  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("max", lambda x: max(x), replace=True)
OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)], replace=True)

LOGGER = logging.getLogger(__name__)


@dataclass
class ModelCondition:
    prompt: str | None
    context: torch.Tensor | None
    context_mask: torch.Tensor | None
    effective_prompt: str
    effective_task_description: str


def _language_cfg(cfg: DictConfig) -> DictConfig:
    return cfg.get("LANGUAGE_TEST", OmegaConf.create({}))


def _full_prompt(task_description: str) -> str:
    return DEFAULT_PROMPT.format(task=str(task_description))


def _read_prompt_map(path: str | os.PathLike | None) -> Any:
    if path is None or str(path).strip() == "":
        return None
    prompt_map_path = Path(os.path.expanduser(os.path.expandvars(str(path))))
    if not prompt_map_path.exists():
        raise FileNotFoundError(f"LANGUAGE_TEST.prompt_map_path does not exist: {prompt_map_path}")
    return json.loads(prompt_map_path.read_text(encoding="utf-8"))


def _lookup_prompt_map(
    payload: Any,
    *,
    suite_name: str,
    task_id: int,
    task_description: str,
) -> tuple[str, str]:
    source_full_prompt = _full_prompt(task_description)
    if isinstance(payload, dict):
        if "items" in payload:
            payload = payload["items"]
        else:
            value = (
                payload.get(f"{suite_name}:{task_id}")
                or payload.get(str(task_id))
                or payload.get(task_description)
                or payload.get(source_full_prompt)
            )
            if value is None:
                raise KeyError(
                    "No prompt_map entry for "
                    f"suite={suite_name!r} task_id={task_id} task_description={task_description!r}"
                )
            if isinstance(value, dict):
                text = value.get("full_prompt") or value.get("prompt") or value.get("task_description")
                wrap = bool(value.get("wrap", "full_prompt" not in value and "prompt" not in value))
            else:
                text = str(value)
                wrap = True
            effective_task = text if wrap else task_description
            return str(text), _full_prompt(str(text)) if wrap else str(text)

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            suite_ok = item.get("suite", item.get("task_suite_name", suite_name)) == suite_name
            task_ok = int(item.get("task_id", task_id)) == task_id
            source = item.get("source", item.get("source_task_description", task_description))
            source_ok = source in {task_description, source_full_prompt}
            if suite_ok and task_ok and source_ok:
                if "full_prompt" in item:
                    return str(item.get("task_description", task_description)), str(item["full_prompt"])
                text = str(item.get("prompt", item.get("task_description", item.get("text"))))
                return text, _full_prompt(text)
    raise KeyError(f"No prompt_map entry for suite={suite_name!r} task_id={task_id}")


def _resolve_wrong_task_description(cfg: DictConfig, task_description: str) -> str:
    lang_cfg = _language_cfg(cfg)
    suite_name = str(lang_cfg.get("wrong_task_suite_name") or cfg.EVALUATION.task_suite_name)
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite_name]()
    if lang_cfg.get("wrong_task_id") is None:
        offset = int(lang_cfg.get("task_id_offset", 1))
        wrong_task_id = (int(cfg.EVALUATION.task_id) + offset) % int(task_suite.n_tasks)
    else:
        wrong_task_id = int(lang_cfg.wrong_task_id)
    wrong_task = task_suite.get_task(wrong_task_id)
    wrong_description = str(wrong_task.language)
    if wrong_description == task_description and int(task_suite.n_tasks) > 1:
        wrong_description = str(task_suite.get_task((wrong_task_id + 1) % int(task_suite.n_tasks)).language)
    return wrong_description


class LanguageConditioner:
    def __init__(self, cfg: DictConfig, task_description: str):
        self.cfg = cfg
        self.lang_cfg = _language_cfg(cfg)
        self.mode = str(self.lang_cfg.get("mode", "clean")).strip().lower()
        self.source_task_description = str(task_description)
        self.source_prompt = _full_prompt(task_description)
        self.prompt_map_payload = _read_prompt_map(self.lang_cfg.get("prompt_map_path"))
        self._encoded_context_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._random_context_cache: dict[tuple[str, int], torch.Tensor] = {}

    def _effective_prompt(self) -> tuple[str, str]:
        if self.mode in {"clean", "zero_context", "random_context"}:
            return self.source_task_description, self.source_prompt
        if self.mode == "empty_prompt":
            return "", ""
        if self.mode == "wrong_prompt":
            task_description = _resolve_wrong_task_description(self.cfg, self.source_task_description)
            return task_description, _full_prompt(task_description)
        if self.mode == "custom_prompt":
            if self.lang_cfg.get("custom_full_prompt") is not None:
                return self.source_task_description, str(self.lang_cfg.custom_full_prompt)
            if self.lang_cfg.get("custom_task_description") is None:
                raise ValueError(
                    "LANGUAGE_TEST.mode=custom_prompt requires "
                    "LANGUAGE_TEST.custom_task_description or LANGUAGE_TEST.custom_full_prompt."
                )
            task_description = str(self.lang_cfg.custom_task_description)
            return task_description, _full_prompt(task_description)
        if self.mode == "prompt_map":
            if self.prompt_map_payload is None:
                raise ValueError("LANGUAGE_TEST.mode=prompt_map requires LANGUAGE_TEST.prompt_map_path.")
            return _lookup_prompt_map(
                self.prompt_map_payload,
                suite_name=str(self.cfg.EVALUATION.task_suite_name),
                task_id=int(self.cfg.EVALUATION.task_id),
                task_description=self.source_task_description,
            )
        raise ValueError(
            f"Unsupported LANGUAGE_TEST.mode={self.mode!r}. "
            "Expected one of clean, wrong_prompt, zero_context, random_context, "
            "custom_prompt, prompt_map, empty_prompt."
        )

    def _encode_prompt_cached(self, model: torch.nn.Module, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self._encoded_context_cache:
            context, context_mask = model.encode_prompt(prompt)
            self._encoded_context_cache[prompt] = (context.detach(), context_mask.detach())
        context, context_mask = self._encoded_context_cache[prompt]
        return context.clone(), context_mask.clone()

    def build(self, model: torch.nn.Module, episode_idx: int) -> ModelCondition:
        effective_task_description, effective_prompt = self._effective_prompt()
        if self.mode not in {"zero_context", "random_context"}:
            return ModelCondition(
                prompt=effective_prompt,
                context=None,
                context_mask=None,
                effective_prompt=effective_prompt,
                effective_task_description=effective_task_description,
            )

        context, context_mask = self._encode_prompt_cached(model, self.source_prompt)
        if self.mode == "zero_context":
            context = torch.zeros_like(context)
        else:
            scope = str(self.lang_cfg.get("random_context_scope", "task")).strip().lower()
            seed_base = int(self.lang_cfg.get("context_seed", 0))
            cache_key = (scope, int(episode_idx if scope == "episode" else 0))
            if cache_key not in self._random_context_cache:
                generator = torch.Generator(device=context.device).manual_seed(seed_base + cache_key[1])
                mean = context.float().mean()
                std = context.float().std().clamp(min=1e-6)
                random_context = torch.randn(
                    context.shape,
                    generator=generator,
                    device=context.device,
                    dtype=torch.float32,
                )
                random_context = (random_context * std + mean).to(dtype=context.dtype)
                self._random_context_cache[cache_key] = random_context.detach()
            context = self._random_context_cache[cache_key].clone()

        return ModelCondition(
            prompt=None,
            context=context,
            context_mask=context_mask,
            effective_prompt=f"{self.mode}:{self.source_prompt}",
            effective_task_description=effective_task_description,
        )

    def report(self) -> dict[str, Any]:
        effective_task_description, effective_prompt = self._effective_prompt()
        report = {
            "mode": self.mode,
            "source_task_description": self.source_task_description,
            "source_prompt": self.source_prompt,
            "effective_task_description": effective_task_description,
            "effective_prompt": effective_prompt,
        }
        for key in [
            "wrong_task_suite_name",
            "wrong_task_id",
            "task_id_offset",
            "custom_task_description",
            "custom_full_prompt",
            "prompt_map_path",
            "context_seed",
            "random_context_scope",
        ]:
            if self.lang_cfg.get(key) is not None:
                report[key] = self.lang_cfg.get(key)
        return report


def _predict_action_chunk(
    obs: dict,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    conditioner: LanguageConditioner,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> tuple[np.ndarray, dict]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)

    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
    )
    condition = conditioner.build(model, episode_idx=episode_idx)
    infer_kwargs = {
        "prompt": condition.prompt,
        "context": condition.context,
        "context_mask": condition.context_mask,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    with torch.no_grad():
        pred = model.infer_action(**infer_kwargs)
    action = _denormalize_action(pred["action"], processor)[0]
    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    return action, imgs


def run_single_episode(
    env,
    initial_state,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    conditioner: LanguageConditioner,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> tuple[bool, list]:
    max_steps = _get_max_steps(str(cfg.EVALUATION.task_suite_name))
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    if bool(cfg.EVALUATION.get("use_action_ensembler", False)):
        raise ValueError("This diagnostic script currently expects EVALUATION.use_action_ensembler=false.")
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        raise ValueError("This diagnostic script currently expects EVALUATION.visualize_future_video=false.")

    env.reset()
    obs = env.set_init_state(initial_state)
    replay_images = []
    pending_actions: list[list[float]] = []
    done = False
    t = 0
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            action_chunk, imgs = _predict_action_chunk(
                obs=obs,
                model=model,
                processor=processor,
                cfg=cfg,
                conditioner=conditioner,
                episode_idx=episode_idx,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
            )
            pending_actions = action_chunk[:replan_steps].tolist()
            replay_images.append(imgs.copy())
        else:
            replay_images.append(get_libero_image(obs).copy())

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if done:
            break
        t += 1
    pbar.close()
    return bool(done), replay_images


def run_single_task(
    task,
    initial_states,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> dict[str, Any]:
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.get("seed"))
    conditioner = LanguageConditioner(cfg, task_description=task_description)
    results: dict[str, Any] = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
        "language_test": conditioner.report(),
    }
    try:
        for trial_idx in range(int(cfg.EVALUATION.num_trials)):
            success, replay_images = run_single_episode(
                env=env,
                initial_state=initial_states[trial_idx],
                model=model,
                processor=processor,
                cfg=cfg,
                conditioner=conditioner,
                episode_idx=trial_idx,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
            )
            if success:
                results["successes"] += 1
                results["success_episodes"].append(trial_idx)
            else:
                results["failure_episodes"].append(trial_idx)
            if bool(cfg.EVALUATION.get("save_rollout_video", True)):
                save_rollout_video(
                    video_dir,
                    replay_images,
                    f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    success=success,
                    task_description=f"{task_description} | {results['language_test']['mode']}",
                )
    finally:
        if hasattr(env, "close"):
            env.close()
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    start_time = time.time()
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    LOGGER.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = int(cfg.data.train.num_frames) - 1 if action_horizon_cfg is None else int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    input_h = int(video_size[0])
    input_w = int(video_size[1])

    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.EVALUATION.task_suite_name]()
    task = task_suite.get_task(int(cfg.EVALUATION.task_id))
    initial_states = task_suite.get_task_init_states(int(cfg.EVALUATION.task_id))
    while len(initial_states) < int(cfg.EVALUATION.num_trials):
        initial_states.extend(initial_states[: (int(cfg.EVALUATION.num_trials) - len(initial_states))])

    results: dict[str, Any] = {
        "task_suite": cfg.EVALUATION.task_suite_name,
        "task_id": int(cfg.EVALUATION.task_id),
        "task_description": None,
        "successes": 0,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": int(cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }
    task_results = run_single_task(
        task=task,
        initial_states=initial_states,
        model=model,
        processor=processor,
        cfg=cfg,
        video_dir=video_dir,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
    )
    results.update(task_results)
    results["duration"] = time.time() - start_time

    output_dir = Path(cfg.EVALUATION.output_dir) / cfg.EVALUATION.task_suite_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}_results.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder, ensure_ascii=False)

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes "
        f"mode={results['language_test']['mode']}"
    )
    print(f"Result: {output_file}")
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results


if __name__ == "__main__":
    main()
