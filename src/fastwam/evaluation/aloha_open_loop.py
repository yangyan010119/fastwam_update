from __future__ import annotations

import argparse
import inspect
import csv
import json
import logging
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw

from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.runtime import _mixed_precision_to_model_dtype, _normalize_mixed_precision
from fastwam.utils.fs import ensure_dir
from fastwam.utils.logging_config import setup_logging
from fastwam.utils.video_io import Mp4Writer, save_mp4
from fastwam.utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = logging.getLogger(__name__)


class JsonEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return super().default(obj)


def _default_project_root() -> Path:
    path = Path(__file__).resolve()
    for parent in path.parents:
        if (parent / "configs").is_dir() and (parent / "src").is_dir():
            return parent
    return Path.cwd()


def _ensure_writable_hf_cache() -> Path:
    cache_root = Path(os.environ.get("FASTWAM_HF_CACHE", "/tmp/fastwam_hf_cache"))
    ensure_dir(str(cache_root))
    ensure_dir(str(cache_root / "datasets"))
    ensure_dir(str(cache_root / "hub"))
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "datasets"))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root / "hub"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_root / "hub"))
    return cache_root


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _resolve_path(value: Any, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(value))))
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _step_from_checkpoint(path: Path) -> int:
    match = re.search(r"step[_-](\d+)", path.stem)
    return int(match.group(1)) if match else -1


def resolve_checkpoint(run_dir: Path, checkpoint: str | Path | None) -> Path:
    if _is_none_like(checkpoint) or str(checkpoint).strip().lower() == "latest":
        weights = sorted(
            (run_dir / "checkpoints" / "weights").glob("step_*.pt"),
            key=_step_from_checkpoint,
        )
        if not weights:
            raise FileNotFoundError(f"No checkpoints found under {run_dir / 'checkpoints' / 'weights'}")
        return weights[-1].resolve()

    checkpoint_str = str(checkpoint)
    if re.fullmatch(r"\d+", checkpoint_str):
        candidate = run_dir / "checkpoints" / "weights" / f"step_{int(checkpoint_str):06d}.pt"
        if candidate.exists():
            return candidate.resolve()

    candidate = _resolve_path(checkpoint_str, base=run_dir)
    if candidate.exists():
        return candidate

    named = run_dir / "checkpoints" / "weights" / checkpoint_str
    if named.suffix != ".pt":
        named = named.with_suffix(".pt")
    if named.exists():
        return named.resolve()

    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")


def resolve_dataset_stats(run_dir: Path, dataset_stats: str | Path | None) -> Path:
    if not _is_none_like(dataset_stats):
        path = _resolve_path(dataset_stats, base=run_dir)
        if path.exists():
            return path
        raise FileNotFoundError(f"dataset_stats not found: {path}")

    path = run_dir / "dataset_stats.json"
    if path.exists():
        return path.resolve()
    raise FileNotFoundError(f"dataset_stats.json not found in run dir: {run_dir}")


def _resolve_optional_path_field(cfg: DictConfig, key: str, *, base: Path) -> None:
    value = cfg.get(key)
    if _is_none_like(value):
        return
    cfg[key] = str(_resolve_path(value, base=base))


def _prepare_dataset_cfg(
    cfg: DictConfig,
    *,
    split: str,
    dataset_stats_path: Path,
    project_root: Path,
) -> DictConfig:
    data_cfg = cfg.data
    if split in data_cfg and data_cfg.get(split) is not None:
        dataset_cfg = deepcopy(data_cfg.get(split))
    elif split == "test" and "val" in data_cfg and data_cfg.get("val") is not None:
        logger.warning("cfg.data.test is missing; using cfg.data.val for split=test.")
        dataset_cfg = deepcopy(data_cfg.val)
    else:
        logger.warning("cfg.data.%s is missing; deriving an eval dataset from cfg.data.train.", split)
        dataset_cfg = deepcopy(data_cfg.train)
        dataset_cfg.is_training_set = False

    dataset_cfg.pretrained_norm_stats = str(dataset_stats_path)
    dataset_cfg.is_training_set = bool(split == "train")

    if dataset_cfg.get("processor") is None and data_cfg.train.get("processor") is not None:
        dataset_cfg.processor = deepcopy(data_cfg.train.processor)

    if "text_embedding_cache_dir" in dataset_cfg:
        _resolve_optional_path_field(dataset_cfg, "text_embedding_cache_dir", base=project_root)

    if "dataset_dirs" in dataset_cfg and dataset_cfg.dataset_dirs is not None:
        dataset_cfg.dataset_dirs = [
            str(_resolve_path(path, base=project_root)) for path in dataset_cfg.dataset_dirs
        ]

    return dataset_cfg


def _copy_model_cfg_for_eval(model_cfg: DictConfig, *, load_text_encoder: bool) -> DictConfig:
    copied = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
    copied.skip_dit_load_from_pretrain = True
    copied.action_dit_pretrained_path = None
    copied.load_text_encoder = bool(load_text_encoder)
    return copied


def _tensor_video_to_pil(video: torch.Tensor) -> list[Image.Image]:
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(f"Expected video [3,T,H,W], got {tuple(video.shape)}")
    video_01 = ((video.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()
    frames: list[Image.Image] = []
    for t in range(video_01.shape[1]):
        arr = (video_01[:, t].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        frames.append(Image.fromarray(arr))
    return frames


def _tensor_video_to_01(video: torch.Tensor) -> torch.Tensor:
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(f"Expected video [3,T,H,W], got {tuple(video.shape)}")
    return ((video.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()


def _pil_frame_to_input_image(frame: Image.Image, model: torch.nn.Module) -> torch.Tensor:
    arr = np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    tensor = tensor * 2.0 - 1.0
    return tensor.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)


def _label_frame(frame: Image.Image, label: str) -> Image.Image:
    out = frame.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width = max(72, 12 + 7 * len(label))
    draw.rectangle((0, 0, width, 24), fill=(0, 0, 0))
    draw.text((8, 6), label, fill=(255, 255, 255))
    return out


def _build_pred_gt_stitched_frames(
    *,
    pred_frames: list[Image.Image],
    gt_frames: list[Image.Image],
) -> list[Image.Image]:
    if len(pred_frames) != len(gt_frames):
        raise ValueError(f"Pred/GT frame count mismatch: {len(pred_frames)} vs {len(gt_frames)}")

    stitched: list[Image.Image] = []
    for pred, gt in zip(pred_frames, gt_frames):
        gt_img = _label_frame(gt, "gt")
        pred_img = _label_frame(pred, "pred")
        if pred_img.size != gt_img.size:
            pred_img = pred_img.resize(gt_img.size, resample=Image.BILINEAR)
        gt_arr = np.array(gt_img)
        pred_arr = np.array(pred_img)
        stitched.append(Image.fromarray(np.concatenate([gt_arr, pred_arr], axis=1)))
    return stitched


def save_pred_gt_video(
    *,
    pred_frames: list[Image.Image],
    gt_frames: list[Image.Image],
    output_path: Path,
    fps: int,
) -> None:
    stitched = _build_pred_gt_stitched_frames(pred_frames=pred_frames, gt_frames=gt_frames)
    save_mp4(stitched, str(output_path), fps=fps)


def _sample_to_inputs(sample: dict[str, Any], model: torch.nn.Module) -> dict[str, Any]:
    video = sample["video"]
    action = sample["action"]
    proprio = sample.get("proprio")
    context = sample.get("context")
    context_mask = sample.get("context_mask")

    if video.ndim != 4:
        raise ValueError(f"Expected sample video [3,T,H,W], got {tuple(video.shape)}")
    if action.ndim != 2:
        raise ValueError(f"Expected sample action [T,D], got {tuple(action.shape)}")
    if proprio is not None and proprio.ndim != 2:
        raise ValueError(f"Expected sample proprio [T,D], got {tuple(proprio.shape)}")

    return {
        "video": video,
        "input_image": video[:, 0].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype),
        "gt_action": action.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype),
        "gt_action_cpu": action.detach().to(device="cpu", dtype=torch.float32),
        "proprio": None if proprio is None else proprio[0].to(device=model.device, dtype=model.torch_dtype),
        "prompt": sample.get("prompt"),
        "context": None if context is None else context.to(device=model.device, dtype=model.torch_dtype),
        "context_mask": None if context_mask is None else context_mask.to(device=model.device, dtype=torch.bool),
        "action_horizon": int(action.shape[0]),
        "num_video_frames": int(video.shape[1]),
        "source_idx": int(sample.get("idx", -1)),
    }


def _build_common_infer_kwargs(
    inputs: dict[str, Any],
    *,
    proprio: torch.Tensor | None,
    num_inference_steps: int,
    sigma_shift: float | None,
    seed: int | None,
    rand_device: str,
    tiled: bool,
) -> dict[str, Any]:
    infer_kwargs = {
        "prompt": inputs["prompt"],
        "input_image": inputs["input_image"],
        "num_video_frames": inputs["num_video_frames"],
        "action_horizon": inputs["action_horizon"],
        "proprio": proprio,
        "negative_prompt": "",
        "text_cfg_scale": 1.0,
        "num_inference_steps": int(num_inference_steps),
        "sigma_shift": sigma_shift,
        "seed": seed,
        "rand_device": rand_device,
        "tiled": bool(tiled),
    }
    if inputs["context"] is not None:
        infer_kwargs["prompt"] = None
        infer_kwargs["context"] = inputs["context"]
        infer_kwargs["context_mask"] = inputs["context_mask"]
    return infer_kwargs


def _resolve_proprio_condition(
    inputs: dict[str, Any],
    *,
    model: torch.nn.Module,
    proprio_source: str,
) -> torch.Tensor | None:
    if proprio_source == "gt_then_pred_action":
        proprio_source = "gt"
    if proprio_source == "gt":
        proprio = inputs["proprio"]
        if proprio is None and getattr(model, "proprio_dim", None) is not None:
            raise ValueError("`proprio_source=gt` requires dataset proprio, but the sample has none.")
        return proprio
    if proprio_source == "action":
        gt_action = inputs["gt_action"]
        if gt_action.ndim != 3 or gt_action.shape[0] != 1:
            raise ValueError(f"Expected `gt_action` [1,T,D], got {tuple(gt_action.shape)}")
        # Use the first action in the clip as a state proxy. This is a dataset-side ablation,
        # not a feedback loop.
        proprio = gt_action[0, 0]
        proprio_dim = getattr(model, "proprio_dim", None)
        if proprio_dim is not None and int(proprio.shape[-1]) != int(proprio_dim):
            raise ValueError(
                "`proprio_source=action` requires the clip action dim to match the model proprio dim; "
                f"got action_dim={int(proprio.shape[-1])} and proprio_dim={int(proprio_dim)}."
            )
        return proprio
    if proprio_source == "none":
        return None
    raise ValueError(f"Unsupported proprio_source: {proprio_source}")


def _default_output_dir(
    run_dir: Path,
    *,
    split: str,
    eval_mode: str,
    action_source: str,
    proprio_source: str,
    checkpoint_name: str,
) -> Path:
    return (
        run_dir
        / "open_loop_eval"
        / split
        / eval_mode
        / f"action_{action_source}"
        / f"proprio_{proprio_source}"
        / checkpoint_name
    )


def _call_with_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> Any:
    signature = inspect.signature(fn)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return fn(**kwargs)
    supported = {name: value for name, value in kwargs.items() if name in signature.parameters}
    return fn(**supported)


def _ensure_btd_action(action: torch.Tensor) -> torch.Tensor:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3 or action.shape[0] != 1:
        raise ValueError(f"Expected action [T,D] or [1,T,D], got {tuple(action.shape)}")
    return action.detach().to(device="cpu", dtype=torch.float32)


def denormalize_merged_action(processor: Any, action: torch.Tensor) -> torch.Tensor:
    action_btd = _ensure_btd_action(action)
    action_meta = processor.shape_meta["action"]
    action_dim = sum(int(meta["shape"]) for meta in action_meta)
    action_btd = action_btd[:, :, :action_dim]

    action_dict: dict[str, torch.Tensor] = {}
    offset = 0
    for meta in action_meta:
        key = meta["key"]
        dim = int(meta["shape"])
        action_dict[key] = action_btd[:, :, offset : offset + dim]
        offset += dim

    for key, normalizer in processor.normalizer.normalizers["action"].items():
        action_dict[key] = normalizer.backward(action_dict[key])

    return torch.cat([action_dict[meta["key"]] for meta in action_meta], dim=-1)


def _action_metrics(
    *,
    processor: Any,
    pred_action: torch.Tensor,
    gt_action: torch.Tensor,
) -> dict[str, float | None]:
    pred_norm = _ensure_btd_action(pred_action)
    gt_norm = _ensure_btd_action(gt_action)
    if pred_norm.shape != gt_norm.shape:
        logger.warning("Pred/GT action shape mismatch: pred=%s gt=%s", tuple(pred_norm.shape), tuple(gt_norm.shape))
        return {
            "action_l1": None,
            "action_l2": None,
            "action_l1_norm": None,
            "action_l2_norm": None,
        }

    diff_norm = pred_norm - gt_norm
    pred_denorm = denormalize_merged_action(processor, pred_norm)
    gt_denorm = denormalize_merged_action(processor, gt_norm)
    diff = pred_denorm - gt_denorm
    return {
        "action_l1": float(diff.abs().mean().item()),
        "action_l2": float(diff.pow(2).mean().item()),
        "action_l1_norm": float(diff_norm.abs().mean().item()),
        "action_l2_norm": float(diff_norm.pow(2).mean().item()),
    }


def _pred_action_step_to_proprio(
    *,
    processor: Any,
    pred_action_step: torch.Tensor,
    model: torch.nn.Module,
) -> torch.Tensor | None:
    if getattr(model, "proprio_dim", None) is None:
        return None
    if getattr(processor, "action_state_transforms", None) is not None:
        raise ValueError(
            "Autoregressive ALOHA eval requires action_state_transforms=null to feed predicted action as proprio."
        )

    action_meta = processor.shape_meta["action"]
    state_meta = processor.shape_meta["state"]
    if len(action_meta) != 1 or len(state_meta) != 1:
        raise ValueError("Autoregressive ALOHA eval expects one action key and one state key.")

    action_dim = int(action_meta[0]["shape"])
    state_dim = int(state_meta[0]["shape"])
    if action_dim != state_dim:
        raise ValueError(
            "Autoregressive ALOHA eval can only feed predicted action as proprio when "
            f"action_dim == state_dim, got {action_dim} and {state_dim}."
        )

    pred_action_step = pred_action_step.detach().to(device="cpu", dtype=torch.float32).flatten()
    if int(pred_action_step.numel()) != action_dim:
        raise ValueError(f"Expected predicted action dim {action_dim}, got {pred_action_step.numel()}.")

    raw_action = denormalize_merged_action(processor, pred_action_step.view(1, 1, -1))[0, 0]
    state_key = state_meta[0]["key"]
    proprio = processor.normalizer.normalizers["state"][state_key].forward(raw_action.unsqueeze(0))[0]
    return proprio.to(device=model.device, dtype=model.torch_dtype)


def _resolve_feedback_indices(
    *,
    action_horizon: int,
    num_video_frames: int,
    replan_steps: int,
) -> tuple[int, int, int, int]:
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}.")
    if num_video_frames <= 1:
        raise ValueError(f"`num_video_frames` must be > 1, got {num_video_frames}.")
    if replan_steps <= 0:
        raise ValueError(f"`replan_steps` must be positive, got {replan_steps}.")

    video_transitions = int(num_video_frames) - 1
    if int(action_horizon) % video_transitions != 0:
        raise ValueError(
            "`action_horizon` must be divisible by video transitions for autoregressive feedback, "
            f"got action_horizon={action_horizon} and num_video_frames={num_video_frames}."
        )

    steps_per_video_frame = int(action_horizon) // video_transitions
    advance_steps = min(int(replan_steps), int(action_horizon))
    if advance_steps % steps_per_video_frame != 0:
        raise ValueError(
            "`replan_steps` must align with predicted video frames. "
            f"got replan_steps={replan_steps}, steps_per_video_frame={steps_per_video_frame}."
        )

    feedback_frame_index = advance_steps // steps_per_video_frame
    feedback_action_index = advance_steps - 1
    if feedback_frame_index >= int(num_video_frames):
        raise ValueError(
            f"Feedback frame index {feedback_frame_index} out of bounds for {num_video_frames} frames."
        )
    return advance_steps, feedback_frame_index, feedback_action_index, steps_per_video_frame


def _video_metrics_from_frames(
    *,
    pred_frames: list[Image.Image],
    gt_frames: list[Image.Image],
) -> dict[str, float | None]:
    if len(pred_frames) == 0 or len(gt_frames) == 0:
        return {"psnr": None, "ssim": None}
    pred_tensor = pil_frames_to_video_tensor(pred_frames)
    gt_tensor = pil_frames_to_video_tensor(gt_frames)
    if pred_tensor.shape != gt_tensor.shape:
        raise ValueError(
            "Pred/GT video shape mismatch: "
            f"pred={tuple(pred_tensor.shape)} gt={tuple(gt_tensor.shape)}"
        )
    return {
        "psnr": float(video_psnr(pred_tensor, gt_tensor)),
        "ssim": float(video_ssim(pred_tensor, gt_tensor)),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return None if not values else float(np.mean(values))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _episode_indices_from_spec(spec: str | None) -> list[int] | None:
    if _is_none_like(spec):
        return None
    parts = [part.strip() for part in str(spec).split(",")]
    indices = [int(part) for part in parts if part]
    return indices or None


def _resolve_episode_ranges(dataset: Any) -> list[dict[str, int]]:
    episode_data_index = dataset.lerobot_dataset.episode_data_index
    starts = episode_data_index["from"].tolist()
    ends = episode_data_index["to"].tolist()
    ranges: list[dict[str, int]] = []
    multi_dataset = dataset.lerobot_dataset.multi_dataset
    global_episode_index = 0
    for ds in multi_dataset._datasets:
        selected_episodes = ds.episodes if ds.episodes is not None else list(range(ds.meta.total_episodes))
        for source_episode_index in selected_episodes:
            frame_start = int(starts[global_episode_index])
            frame_end = int(ends[global_episode_index])
            ranges.append(
                {
                    "episode_index": global_episode_index,
                    "source_episode_index": int(source_episode_index),
                    "source_dataset_dir": str(ds.root),
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "frame_count": frame_end - frame_start,
                }
            )
            global_episode_index += 1
    return ranges


def _select_episode_ranges(
    episode_ranges: list[dict[str, int]],
    *,
    episode_indices: list[int] | None,
    episode_start: int,
    max_episodes: int | None,
) -> list[dict[str, int]]:
    if episode_indices is not None:
        selected = []
        for episode_index in episode_indices:
            if episode_index < 0 or episode_index >= len(episode_ranges):
                raise IndexError(f"Episode index {episode_index} out of bounds [0, {len(episode_ranges)})")
            selected.append(episode_ranges[episode_index])
        return selected

    episode_start = max(0, int(episode_start))
    selected = episode_ranges[episode_start:]
    if max_episodes is not None:
        selected = selected[: max(0, int(max_episodes))]
    return selected


def _build_sample_jobs(
    *,
    dataset_size: int,
    start_index: int,
    sample_stride: int,
    max_samples: int | None,
) -> list[dict[str, int | None]]:
    stride = max(1, int(sample_stride))
    start = max(0, int(start_index))
    selected_indices = list(range(start, dataset_size, stride))
    if max_samples is not None:
        selected_indices = selected_indices[: max(0, int(max_samples))]
    return [
        {
            "sample_index": sample_index,
            "dataset_index": dataset_index,
            "episode_index": None,
            "source_episode_index": None,
            "source_dataset_dir": None,
            "episode_offset": None,
            "episode_frame_count": None,
        }
        for sample_index, dataset_index in enumerate(selected_indices)
    ]


def _build_episode_jobs(
    *,
    dataset: Any,
    raw_num_frames: int,
    episode_indices: list[int] | None,
    episode_start: int,
    max_episodes: int | None,
    sample_stride: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episode_ranges = _resolve_episode_ranges(dataset)
    selected_episodes = _select_episode_ranges(
        episode_ranges,
        episode_indices=episode_indices,
        episode_start=episode_start,
        max_episodes=max_episodes,
    )

    jobs: list[dict[str, Any]] = []
    usable_episodes: list[dict[str, Any]] = []
    stride = max(1, int(sample_stride))
    sample_index = 0
    for episode in selected_episodes:
        frame_start = episode["frame_start"]
        frame_end = episode["frame_end"]
        last_valid_start = frame_end - int(raw_num_frames)
        if last_valid_start < frame_start:
            logger.warning(
                "Skipping episode %d: frame_count=%d is shorter than required raw_num_frames=%d",
                episode["episode_index"],
                episode["frame_count"],
                raw_num_frames,
            )
            continue
        usable_episodes.append(episode)

        for dataset_index in range(frame_start, last_valid_start + 1, stride):
            jobs.append(
                {
                    "sample_index": sample_index,
                    "dataset_index": dataset_index,
                    "episode_index": episode["episode_index"],
                    "source_episode_index": episode["source_episode_index"],
                    "source_dataset_dir": episode["source_dataset_dir"],
                    "episode_offset": dataset_index - frame_start,
                    "episode_frame_count": episode["frame_count"],
                }
            )
            sample_index += 1

    return jobs, usable_episodes


def _episode_means(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        episode_index = row.get("episode_index")
        if episode_index is None:
            continue
        grouped.setdefault(int(episode_index), []).append(row)

    summaries: list[dict[str, Any]] = []
    for episode_index in sorted(grouped):
        episode_rows = grouped[episode_index]
        summaries.append(
            {
                "episode_index": episode_index,
                "source_episode_index": int(episode_rows[0]["source_episode_index"]),
                "source_dataset_dir": str(episode_rows[0]["source_dataset_dir"]),
                "num_clips": len(episode_rows),
                "episode_frame_count": int(episode_rows[0]["episode_frame_count"]),
                "psnr_mean": _mean(episode_rows, "psnr"),
                "ssim_mean": _mean(episode_rows, "ssim"),
                "action_l1_mean": _mean(episode_rows, "action_l1"),
                "action_l2_mean": _mean(episode_rows, "action_l2"),
                "action_l1_norm_mean": _mean(episode_rows, "action_l1_norm"),
                "action_l2_norm_mean": _mean(episode_rows, "action_l2_norm"),
            }
        )
    return summaries


def _run_autoregressive_episode_eval(
    *,
    dataset: Any,
    model: torch.nn.Module,
    processor: Any,
    selected_episodes: list[dict[str, Any]],
    video_dir: Path,
    save_videos: bool,
    fps: int,
    num_inference_steps: int,
    seed: int | None,
    sigma_shift: float | None,
    rand_device: str,
    tiled: bool,
    replan_steps: int,
    compute_action_error: bool,
    proprio_source: str,
    device: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []
    raw_num_frames = int(dataset.num_frames)

    for episode in selected_episodes:
        frame_start = int(episode["frame_start"])
        frame_end = int(episode["frame_end"])
        last_valid_start = frame_end - raw_num_frames
        if last_valid_start < frame_start:
            logger.warning(
                "Skipping autoregressive episode %d: frame_count=%d is shorter than raw_num_frames=%d",
                int(episode["episode_index"]),
                int(episode["frame_count"]),
                raw_num_frames,
            )
            continue

        episode_index = int(episode["episode_index"])
        source_episode_index = int(episode["source_episode_index"])
        source_dataset_dir = str(episode["source_dataset_dir"])
        video_path = video_dir / f"episode_{episode_index:06d}--autoregressive.mp4" if save_videos else None

        current_input_image: torch.Tensor | None = None
        current_proprio: torch.Tensor | None = None
        episode_pred_frames: list[Image.Image] = []
        episode_gt_frames: list[Image.Image] = []

        dataset_index = frame_start
        segment_index = 0
        while dataset_index <= last_valid_start:
            sample = dataset[dataset_index]
            inputs = _sample_to_inputs(sample, model)

            if segment_index == 0:
                current_input_image = inputs["input_image"]
                current_proprio = _resolve_proprio_condition(
                    inputs,
                    model=model,
                    proprio_source=proprio_source,
                )

            if current_input_image is None:
                raise RuntimeError("Autoregressive input image was not initialized.")

            sample_seed = None if seed is None else int(seed) + len(rows)
            common_kwargs = _build_common_infer_kwargs(
                inputs,
                proprio=current_proprio,
                num_inference_steps=int(num_inference_steps),
                sigma_shift=sigma_shift,
                seed=sample_seed,
                rand_device=str(rand_device),
                tiled=bool(tiled),
            )
            common_kwargs["input_image"] = current_input_image

            with torch.no_grad():
                joint_kwargs = dict(common_kwargs)
                joint_kwargs["action"] = None
                joint_kwargs["test_action_with_infer_action"] = False
                if hasattr(model, "infer_joint"):
                    pred = _call_with_supported_kwargs(model.infer_joint, joint_kwargs)
                elif hasattr(model, "infer_action") and hasattr(model, "infer_forward_video"):
                    pred_action_only = _call_with_supported_kwargs(model.infer_action, common_kwargs).get("action")
                    video_kwargs = dict(common_kwargs)
                    video_kwargs["action"] = pred_action_only
                    pred = _call_with_supported_kwargs(model.infer_forward_video, video_kwargs)
                    pred["action"] = pred_action_only
                else:
                    raise AttributeError("Model does not expose infer_joint or infer_action/infer_forward_video.")

            pred_action = pred.get("action")
            if pred_action is None:
                raise ValueError("Autoregressive eval requires the model to return predicted action.")
            pred_action_btd = _ensure_btd_action(pred_action)

            pred_frames = pred["video"]
            gt_frames = _tensor_video_to_pil(inputs["video"])
            (
                advance_steps,
                feedback_frame_index,
                feedback_action_index,
                steps_per_video_frame,
            ) = _resolve_feedback_indices(
                action_horizon=int(inputs["action_horizon"]),
                num_video_frames=int(inputs["num_video_frames"]),
                replan_steps=int(replan_steps),
            )
            if feedback_frame_index >= len(pred_frames):
                raise ValueError(
                    f"Predicted video has {len(pred_frames)} frames, cannot use index {feedback_frame_index}."
                )
            if feedback_action_index >= pred_action_btd.shape[1]:
                raise ValueError(
                    "Predicted action horizon is shorter than feedback index: "
                    f"horizon={pred_action_btd.shape[1]}, feedback_action_index={feedback_action_index}."
                )

            append_start = 0 if segment_index == 0 else 1
            append_end = feedback_frame_index + 1
            pred_append = list(pred_frames[append_start:append_end])
            gt_append = list(gt_frames[append_start:append_end])
            episode_pred_frames.extend(pred_append)
            episode_gt_frames.extend(gt_append)

            metric_pred = list(pred_frames[1:append_end])
            metric_gt = list(gt_frames[1:append_end])
            metric_row = _video_metrics_from_frames(pred_frames=metric_pred, gt_frames=metric_gt)

            action_row = {
                "action_l1": None,
                "action_l2": None,
                "action_l1_norm": None,
                "action_l2_norm": None,
            }
            if compute_action_error:
                action_row = _action_metrics(
                    processor=processor,
                    pred_action=pred_action_btd,
                    gt_action=inputs["gt_action_cpu"],
                )

            row = {
                "sample_index": len(rows),
                "dataset_index": dataset_index,
                "episode_index": episode_index,
                "source_episode_index": source_episode_index,
                "source_dataset_dir": source_dataset_dir,
                "episode_offset": dataset_index - frame_start,
                "episode_frame_count": int(episode["frame_count"]),
                "source_idx": inputs["source_idx"],
                "proprio_source": "gt_then_pred_action" if current_proprio is not None else "none",
                "video_path": None if video_path is None else str(video_path),
                "psnr": metric_row["psnr"],
                "ssim": metric_row["ssim"],
                "segment_index": segment_index,
                "advance_steps": advance_steps,
                "replan_steps": int(replan_steps),
                "feedback_frame_index": feedback_frame_index,
                "feedback_action_index": feedback_action_index,
                "steps_per_video_frame": steps_per_video_frame,
                **action_row,
            }
            rows.append(row)
            logger.info(
                "ar_episode=%d segment=%d dataset_idx=%d advance=%d psnr=%s ssim=%s action_l1=%s",
                episode_index,
                segment_index,
                dataset_index,
                advance_steps,
                "N/A" if row["psnr"] is None else f"{row['psnr']:.4f}",
                "N/A" if row["ssim"] is None else f"{row['ssim']:.4f}",
                "N/A" if row["action_l1"] is None else f"{row['action_l1']:.6f}",
            )

            current_input_image = _pil_frame_to_input_image(pred_frames[feedback_frame_index], model)
            if current_proprio is not None:
                current_proprio = _pred_action_step_to_proprio(
                    processor=processor,
                    pred_action_step=pred_action_btd[0, feedback_action_index],
                    model=model,
                )

            dataset_index += advance_steps
            segment_index += 1
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        rollout_metrics = _video_metrics_from_frames(
            pred_frames=episode_pred_frames,
            gt_frames=episode_gt_frames,
        )
        if save_videos and episode_pred_frames:
            assert video_path is not None
            save_pred_gt_video(
                pred_frames=episode_pred_frames,
                gt_frames=episode_gt_frames,
                output_path=video_path,
                fps=int(fps),
            )

        episode_summaries.append(
            {
                "episode_index": episode_index,
                "source_episode_index": source_episode_index,
                "source_dataset_dir": source_dataset_dir,
                "num_segments": segment_index,
                "episode_frame_count": int(episode["frame_count"]),
                "rollout_video_frames": len(episode_pred_frames),
                "video_path": None if video_path is None else str(video_path),
                "psnr_mean": _mean([row for row in rows if row.get("episode_index") == episode_index], "psnr"),
                "ssim_mean": _mean([row for row in rows if row.get("episode_index") == episode_index], "ssim"),
                "rollout_psnr": rollout_metrics["psnr"],
                "rollout_ssim": rollout_metrics["ssim"],
                "action_l1_mean": _mean(
                    [row for row in rows if row.get("episode_index") == episode_index],
                    "action_l1",
                ),
                "action_l2_mean": _mean(
                    [row for row in rows if row.get("episode_index") == episode_index],
                    "action_l2",
                ),
                "action_l1_norm_mean": _mean(
                    [row for row in rows if row.get("episode_index") == episode_index],
                    "action_l1_norm",
                ),
                "action_l2_norm_mean": _mean(
                    [row for row in rows if row.get("episode_index") == episode_index],
                    "action_l2_norm",
                ),
            }
        )

    return rows, episode_summaries


def run_open_loop_eval(
    *,
    run_dir: str | Path,
    checkpoint: str | Path | None = "latest",
    config_path: str | Path | None = None,
    dataset_stats: str | Path | None = None,
    split: str = "val",
    eval_mode: str = "sample",
    action_source: str = "gt",
    output_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    max_samples: int | None = 16,
    max_episodes: int | None = None,
    sample_stride: int = 1,
    start_index: int = 0,
    episode_start: int = 0,
    episode_indices: list[int] | None = None,
    num_inference_steps: int | None = None,
    seed: int | None = 42,
    sigma_shift: float | None = None,
    device: str = "cuda",
    rand_device: str = "cpu",
    mixed_precision: str | None = None,
    fps: int = 8,
    tiled: bool = False,
    save_videos: bool = True,
    compute_action_error: bool = True,
    load_text_encoder: bool = False,
    proprio_source: str = "gt",
    replan_steps: int = 8,
) -> dict[str, Any]:
    run_dir = _resolve_path(run_dir, base=Path.cwd())
    project_root_path = _resolve_path(project_root, base=Path.cwd()) if project_root is not None else _default_project_root()
    cfg_path = _resolve_path(config_path, base=run_dir) if config_path is not None else run_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found: {cfg_path}")

    _ensure_writable_hf_cache()
    cfg = OmegaConf.load(cfg_path)
    ckpt_path = resolve_checkpoint(run_dir, checkpoint)
    dataset_stats_path = resolve_dataset_stats(run_dir, dataset_stats)

    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; falling back to CPU.")
        device = "cpu"
    precision = str(mixed_precision or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(_normalize_mixed_precision(precision))

    model_cfg = _copy_model_cfg_for_eval(cfg.model, load_text_encoder=load_text_encoder)
    logger.info("Loading model on %s with dtype=%s", device, model_dtype)
    model = instantiate(model_cfg, model_dtype=model_dtype, device=device)
    model.load_checkpoint(str(ckpt_path))
    model = model.to(device).eval()

    dataset_cfg = _prepare_dataset_cfg(
        cfg,
        split=split,
        dataset_stats_path=dataset_stats_path,
        project_root=project_root_path,
    )
    dataset = instantiate(dataset_cfg)
    processor = dataset.lerobot_dataset.processor
    if processor is None:
        raise ValueError("Eval dataset did not attach a processor.")
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(dataset_stats_path)))
    if getattr(processor, "action_state_transforms", None) is not None:
        logger.warning(
            "action_state_transforms is not None; action error is reported after normalizer inverse "
            "but before inverse action_state_transforms."
        )

    if num_inference_steps is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))

    eval_mode = str(eval_mode).strip().lower()
    if eval_mode not in {"sample", "episode", "autoregressive"}:
        raise ValueError(f"Unsupported eval_mode: {eval_mode}")
    action_source = str(action_source).strip().lower()
    if action_source not in {"gt", "pred"}:
        raise ValueError(f"Unsupported action_source: {action_source}")
    if eval_mode == "autoregressive" and action_source != "pred":
        logger.warning("Autoregressive eval requires predicted actions; overriding action_source=%s to pred.", action_source)
        action_source = "pred"
    proprio_source = str(proprio_source).strip().lower()
    if eval_mode == "autoregressive" and proprio_source == "gt":
        proprio_source = "gt_then_pred_action"
    if proprio_source not in {"gt", "gt_then_pred_action", "action", "none"}:
        raise ValueError(f"Unsupported proprio_source: {proprio_source}")

    selected_episodes: list[dict[str, int]] = []
    if eval_mode == "sample":
        jobs = _build_sample_jobs(
            dataset_size=len(dataset),
            start_index=start_index,
            sample_stride=sample_stride,
            max_samples=max_samples,
        )
    elif eval_mode == "episode":
        jobs, selected_episodes = _build_episode_jobs(
            dataset=dataset,
            raw_num_frames=int(dataset.num_frames),
            episode_indices=episode_indices,
            episode_start=episode_start,
            max_episodes=max_episodes,
            sample_stride=sample_stride,
        )
        raw_clip_span = int(dataset.num_frames) - 1
        if sample_stride < raw_clip_span:
            logger.warning(
                "Episode mode sample_stride=%d creates overlapping clips; for a less repetitive stitched "
                "video use --sample-stride %d.",
                sample_stride,
                raw_clip_span,
            )
    else:
        episode_ranges = _resolve_episode_ranges(dataset)
        selected_episodes = _select_episode_ranges(
            episode_ranges,
            episode_indices=episode_indices,
            episode_start=episode_start,
            max_episodes=max_episodes,
        )
        jobs = []

    if output_dir is None:
        output_dir_path = _default_output_dir(
            run_dir,
            split=split,
            eval_mode=eval_mode,
            action_source=action_source,
            proprio_source=proprio_source,
            checkpoint_name=ckpt_path.stem,
        )
    else:
        output_dir_path = _resolve_path(output_dir, base=run_dir)
    video_dir = output_dir_path / "videos"
    if save_videos:
        video_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    started_at = time.time()
    logger.info(
        "Running ALOHA open-loop eval | mode=%s | split=%s | action_source=%s | proprio_source=%s | jobs=%d | episodes=%d | ckpt=%s",
        eval_mode,
        split,
        action_source,
        proprio_source,
        len(jobs),
        len(selected_episodes),
        ckpt_path,
    )
    active_episode_index: int | None = None
    active_episode_video_path: Path | None = None
    active_episode_writer: Mp4Writer | None = None
    autoregressive_episode_summaries: list[dict[str, Any]] | None = None

    if eval_mode == "autoregressive":
        rows, autoregressive_episode_summaries = _run_autoregressive_episode_eval(
            dataset=dataset,
            model=model,
            processor=processor,
            selected_episodes=selected_episodes,
            video_dir=video_dir,
            save_videos=save_videos,
            fps=int(fps),
            num_inference_steps=int(num_inference_steps),
            seed=seed,
            sigma_shift=sigma_shift,
            rand_device=str(rand_device),
            tiled=bool(tiled),
            replan_steps=int(replan_steps),
            compute_action_error=compute_action_error,
            proprio_source=proprio_source,
            device=device,
        )
    else:
        try:
            for job in jobs:
                sample_index = int(job["sample_index"])
                dataset_index = int(job["dataset_index"])
                sample = dataset[dataset_index]
                inputs = _sample_to_inputs(sample, model)
                sample_seed = None if seed is None else int(seed) + sample_index
                proprio_condition = _resolve_proprio_condition(
                    inputs,
                    model=model,
                    proprio_source=proprio_source,
                )

                common_kwargs = _build_common_infer_kwargs(
                    inputs,
                    proprio=proprio_condition,
                    num_inference_steps=int(num_inference_steps),
                    sigma_shift=sigma_shift,
                    seed=sample_seed,
                    rand_device=str(rand_device),
                    tiled=bool(tiled),
                )
                pred_action_for_metrics = None

                with torch.no_grad():
                    if action_source == "pred":
                        joint_kwargs = dict(common_kwargs)
                        joint_kwargs["action"] = None
                        joint_kwargs["test_action_with_infer_action"] = False
                        if hasattr(model, "infer_joint"):
                            pred = _call_with_supported_kwargs(model.infer_joint, joint_kwargs)
                        elif hasattr(model, "infer_action") and hasattr(model, "infer_forward_video"):
                            pred_action_only = _call_with_supported_kwargs(model.infer_action, common_kwargs).get("action")
                            video_kwargs = dict(common_kwargs)
                            video_kwargs["action"] = pred_action_only
                            pred = _call_with_supported_kwargs(model.infer_forward_video, video_kwargs)
                            pred["action"] = pred_action_only
                        else:
                            raise AttributeError(
                                "Model does not expose infer_joint or the infer_action/infer_forward_video pair."
                            )
                    else:
                        video_kwargs = dict(common_kwargs)
                        video_kwargs["action"] = inputs["gt_action"]
                        if hasattr(model, "infer_forward_video"):
                            pred = _call_with_supported_kwargs(model.infer_forward_video, video_kwargs)
                        else:
                            video_kwargs["test_action_with_infer_action"] = False
                            pred = _call_with_supported_kwargs(model.infer_joint, video_kwargs)

                    if compute_action_error:
                        pred_action_for_metrics = pred.get("action")
                        if pred_action_for_metrics is None and hasattr(model, "infer_action"):
                            pred_action_for_metrics = _call_with_supported_kwargs(model.infer_action, common_kwargs).get("action")

                pred_frames = pred["video"]
                pred_tensor = pil_frames_to_video_tensor(pred_frames)
                gt_tensor = _tensor_video_to_01(inputs["video"])
                if pred_tensor.shape != gt_tensor.shape:
                    raise ValueError(
                        "Pred/GT video shape mismatch: "
                        f"pred={tuple(pred_tensor.shape)} gt={tuple(gt_tensor.shape)}"
                    )

                psnr = video_psnr(pred_tensor, gt_tensor)
                ssim = video_ssim(pred_tensor, gt_tensor)

                action_row = {
                    "action_l1": None,
                    "action_l2": None,
                    "action_l1_norm": None,
                    "action_l2_norm": None,
                }
                if pred_action_for_metrics is not None:
                    action_row = _action_metrics(
                        processor=processor,
                        pred_action=pred_action_for_metrics,
                        gt_action=inputs["gt_action_cpu"],
                    )

                video_path = None
                if save_videos:
                    stitched_frames = _build_pred_gt_stitched_frames(
                        pred_frames=pred_frames,
                        gt_frames=_tensor_video_to_pil(inputs["video"]),
                    )
                    if eval_mode == "episode":
                        episode_index = int(job["episode_index"])
                        if active_episode_index != episode_index:
                            if active_episode_writer is not None:
                                active_episode_writer.close()
                            active_episode_index = episode_index
                            active_episode_video_path = video_dir / f"episode_{episode_index:06d}.mp4"
                            active_episode_writer = Mp4Writer(str(active_episode_video_path), fps=int(fps))
                        assert active_episode_writer is not None
                        active_episode_writer.append_frames(stitched_frames)
                        video_path = active_episode_video_path
                    else:
                        video_path = video_dir / f"sample_{sample_index:04d}--dataset_idx={dataset_index:06d}--pred_gt.mp4"
                        save_mp4(stitched_frames, str(video_path), fps=int(fps))

                row = {
                    "sample_index": sample_index,
                    "dataset_index": dataset_index,
                    "episode_index": job["episode_index"],
                    "source_episode_index": job["source_episode_index"],
                    "source_dataset_dir": job["source_dataset_dir"],
                    "episode_offset": job["episode_offset"],
                    "episode_frame_count": job["episode_frame_count"],
                    "source_idx": inputs["source_idx"],
                    "proprio_source": proprio_source,
                    "video_path": None if video_path is None else str(video_path),
                    "psnr": float(psnr),
                    "ssim": float(ssim),
                    **action_row,
                }
                rows.append(row)
                logger.info(
                    "sample=%d dataset_idx=%d psnr=%.4f ssim=%.4f action_l1=%s action_l2=%s",
                    sample_index,
                    dataset_index,
                    psnr,
                    ssim,
                    "N/A" if row["action_l1"] is None else f"{row['action_l1']:.6f}",
                    "N/A" if row["action_l2"] is None else f"{row['action_l2']:.6f}",
                )

                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
        finally:
            if active_episode_writer is not None:
                active_episode_writer.close()

    summary = {
        "run_dir": str(run_dir),
        "config_path": str(cfg_path),
        "ckpt": str(ckpt_path),
        "dataset_stats_path": str(dataset_stats_path),
        "split": split,
        "eval_mode": eval_mode,
        "action_source": action_source,
        "proprio_source": proprio_source,
        "output_dir": str(output_dir_path),
        "num_samples": len(rows),
        "dataset_size": len(dataset),
        "num_episodes": len(selected_episodes) if eval_mode in {"episode", "autoregressive"} else None,
        "sample_stride": int(sample_stride),
        "start_index": int(start_index),
        "episode_start": int(episode_start),
        "episode_indices": episode_indices,
        "replan_steps": int(replan_steps) if eval_mode == "autoregressive" else None,
        "num_inference_steps": int(num_inference_steps),
        "seed": seed,
        "sigma_shift": sigma_shift,
        "video_condition_action": action_source,
        "action_metric": f"{action_source}_action_vs_gt" if action_source == "pred" else "infer_action_vs_gt",
        "duration_sec": time.time() - started_at,
        "psnr_mean": _mean(rows, "psnr"),
        "ssim_mean": _mean(rows, "ssim"),
        "action_l1_mean": _mean(rows, "action_l1"),
        "action_l2_mean": _mean(rows, "action_l2"),
        "action_l1_norm_mean": _mean(rows, "action_l1_norm"),
        "action_l2_norm_mean": _mean(rows, "action_l2_norm"),
        "samples": rows,
    }
    if eval_mode == "episode":
        summary["episodes"] = _episode_means(rows)
    elif eval_mode == "autoregressive":
        summary["episodes"] = autoregressive_episode_summaries or []

    metrics_path = output_dir_path / "metrics.json"
    csv_path = output_dir_path / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, cls=JsonEncoder)
    _write_csv(rows, csv_path)
    if eval_mode in {"episode", "autoregressive"}:
        _write_csv(summary["episodes"], output_dir_path / "episode_metrics.csv")
    logger.info("Saved metrics to %s and %s", metrics_path, csv_path)
    return summary


def _optional_int(value: str | None) -> int | None:
    if _is_none_like(value):
        return None
    return int(value)


def _optional_float(value: str | None) -> float | None:
    if _is_none_like(value):
        return None
    return float(value)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline ALOHA open-loop evaluator.")
    parser.add_argument("--run-dir", required=True, help="Training run directory containing config.yaml and checkpoints.")
    parser.add_argument("--checkpoint", default="latest", help="'latest', step number, step name, or checkpoint path.")
    parser.add_argument("--config", default=None, help="Optional config path. Defaults to RUN_DIR/config.yaml.")
    parser.add_argument("--dataset-stats", default=None, help="Optional dataset_stats.json path. Defaults to RUN_DIR/dataset_stats.json.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--eval-mode", default="sample", choices=("sample", "episode", "autoregressive"))
    parser.add_argument("--action-source", default="gt", choices=("gt", "pred"), help="Use GT action or predicted action as the forward-video condition.")
    parser.add_argument(
        "--proprio-source",
        default="gt",
        choices=("gt", "gt_then_pred_action", "action", "none"),
        help=(
            "Use GT proprio, GT first action as a proprio proxy, or no proprio conditioning. "
            "Autoregressive mode maps gt to gt_then_pred_action."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to RUN_DIR/open_loop_eval/SPLIT/EVAL_MODE/ACTION_SOURCE/PROPRIO_SOURCE/CKPT.",
    )
    parser.add_argument("--project-root", default=None, help="Base path for relative dataset/text-cache paths.")
    parser.add_argument("--max-samples", default="16", help="Number of samples, or none for the full split.")
    parser.add_argument("--max-episodes", default=None, help="Number of episodes in episode/autoregressive mode, or none.")
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="Raw-frame step between evaluated windows. Larger values reduce overlap; for ALOHA 33-frame windows, 32 is near non-overlapping.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-indices", default=None, help="Comma-separated episode indices for episode/autoregressive mode.")
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=8,
        help=(
            "Autoregressive mode only: execute this many action steps before feeding predicted "
            "video/action back as the next observation."
        ),
    )
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--seed", default="42", help="Base seed, or none.")
    parser.add_argument("--sigma-shift", default=None, help="Optional sigma shift, or none.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rand-device", default="cpu")
    parser.add_argument("--mixed-precision", default=None, choices=(None, "no", "fp16", "bf16"))
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--no-save-videos", action="store_true")
    parser.add_argument("--no-action-error", action="store_true")
    parser.add_argument("--load-text-encoder", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    setup_logging(logging.INFO)
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_open_loop_eval(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        config_path=args.config,
        dataset_stats=args.dataset_stats,
        split=args.split,
        eval_mode=args.eval_mode,
        action_source=args.action_source,
        proprio_source=args.proprio_source,
        output_dir=args.output_dir,
        project_root=args.project_root,
        max_samples=_optional_int(args.max_samples),
        max_episodes=_optional_int(args.max_episodes),
        sample_stride=args.sample_stride,
        start_index=args.start_index,
        episode_start=args.episode_start,
        episode_indices=_episode_indices_from_spec(args.episode_indices),
        num_inference_steps=args.num_inference_steps,
        seed=_optional_int(args.seed),
        sigma_shift=_optional_float(args.sigma_shift),
        device=args.device,
        rand_device=args.rand_device,
        mixed_precision=args.mixed_precision,
        fps=args.fps,
        tiled=args.tiled,
        save_videos=not args.no_save_videos,
        compute_action_error=not args.no_action_error,
        load_text_encoder=args.load_text_encoder,
        replan_steps=args.replan_steps,
    )


if __name__ == "__main__":
    main()
