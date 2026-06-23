import copy
import csv
import hashlib
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import hydra
    from hydra.utils import instantiate
    from omegaconf import DictConfig, OmegaConf, open_dict
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing Hydra/OmegaConf dependencies. Run this script inside the FastWAM "
        "project environment, or install the project dependencies from pyproject.toml."
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastwam.runtime import _mixed_precision_to_model_dtype
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging
from fastwam.utils.pytorch_utils import set_global_seed

register_default_resolvers()

LOGGER = logging.getLogger(__name__)


DEFAULT_CKPT = (
    "/mnt/data/cpfs/mnt/data/yanis/FastWAM/runs/"
    "libero_policy_forward_idm_2cam224_1e-4/"
    "policy_forward_idm_8gpu_workers0/checkpoints/weights/step_021700.pt"
)


def _default_language_test_cfg() -> dict[str, Any]:
    return {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "num_batches": 10,
        "batch_size": None,
        "num_workers": 0,
        "shuffle_dataset": True,
        "random_context_pool_batches": 16,
        "seed": 42,
        "tiled": False,
        "perturbations": [
            "clean",
            "shuffle",
            "cross_task_shuffle",
            "zero_keep_mask",
            "zero_full_mask",
            "random_normal",
            "random_dataset",
        ],
        "run_linear_probe": True,
        "fast_linear_probe": True,
        "linear_probe_epochs": 200,
        "linear_probe_lr": 0.1,
        "max_probe_samples": 4096,
        "prompt_variants_path": None,
        "variant_encode_batch_size": 16,
        "variant_max_per_source": None,
    }


def _merge_language_test_cfg(cfg: DictConfig) -> DictConfig:
    base = OmegaConf.create(_default_language_test_cfg())
    user = cfg.get("language_test")
    if user is not None:
        base = OmegaConf.merge(base, user)
    return base


def _resolve_checkpoint_output_dir(ckpt: str) -> Path | None:
    path = Path(os.path.expanduser(os.path.expandvars(str(ckpt))))
    if not path.exists():
        return None
    for parent in path.parents:
        if (parent / "dataset_stats.json").exists() or (parent / "config.yaml").exists():
            return parent
    return None


def _prepare_cfg(cfg: DictConfig, test_cfg: DictConfig) -> None:
    with open_dict(cfg):
        if cfg.get("ckpt") is None:
            cfg.ckpt = DEFAULT_CKPT
        if cfg.get("output_dir") is None:
            cfg.output_dir = "runs/language_conditioning/default"

    ckpt_run_dir = _resolve_checkpoint_output_dir(str(cfg.ckpt))
    if ckpt_run_dir is not None:
        stats_path = ckpt_run_dir / "dataset_stats.json"
        if stats_path.exists():
            with open_dict(cfg.data.train):
                cfg.data.train.pretrained_norm_stats = str(stats_path)

    with open_dict(cfg):
        cfg.data.train.is_training_set = True
        if test_cfg.batch_size is not None:
            cfg.batch_size = int(test_cfg.batch_size)
        cfg.num_workers = int(test_cfg.num_workers)
        cfg.model.load_text_encoder = False
        cfg.model.mot_checkpoint_mixed_attn = False
        cfg.model.video_dit_config.use_gradient_checkpointing = False
        cfg.model.action_dit_config.use_gradient_checkpointing = False


def _build_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def _load_model(cfg: DictConfig, device: str):
    model_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
    payload = model.load_checkpoint(str(cfg.ckpt))
    step = payload.get("step") if isinstance(payload, dict) else None
    LOGGER.info("Loaded checkpoint: %s step=%s", cfg.ckpt, step)
    model.eval()
    model.requires_grad_(False)
    return model


def _clone_sample(sample: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            out[key] = value.clone()
        else:
            out[key] = copy.deepcopy(value)
    return out


def _prompt_list(prompt_value: Any) -> list[str]:
    if isinstance(prompt_value, str):
        return [prompt_value]
    if isinstance(prompt_value, (list, tuple)):
        return [str(x) for x in prompt_value]
    return [str(x) for x in list(prompt_value)]


def _cross_task_permutation(prompts: list[str], device: torch.device) -> torch.Tensor:
    n = len(prompts)
    if n <= 1:
        return torch.arange(n, device=device)
    perm = torch.randperm(n, device=device)
    if len(set(prompts)) <= 1:
        return perm
    for _ in range(20):
        if all(prompts[i] != prompts[int(perm[i].item())] for i in range(n)):
            return perm
        perm = torch.randperm(n, device=device)
    reversed_perm = torch.arange(n - 1, -1, -1, device=device)
    return reversed_perm


def _apply_context_perturbation(
    sample: dict[str, Any],
    perturbation: str,
    random_context_pool: list[torch.Tensor],
) -> dict[str, Any]:
    out = _clone_sample(sample)
    context = out["context"]
    context_mask = out["context_mask"]
    device = context.device
    batch = context.shape[0]

    if perturbation == "clean":
        return out

    if perturbation == "shuffle":
        out["context"] = context[torch.randperm(batch, device=device)]
        return out

    if perturbation == "cross_task_shuffle":
        prompts = _prompt_list(out.get("prompt", [""] * batch))
        out["context"] = context[_cross_task_permutation(prompts, device=device)]
        return out

    if perturbation == "zero_keep_mask":
        out["context"] = torch.zeros_like(context)
        return out

    if perturbation == "zero_full_mask":
        out["context"] = torch.zeros_like(context)
        out["context_mask"] = torch.ones_like(context_mask, dtype=torch.bool)
        return out

    if perturbation == "random_normal":
        mean = context.float().mean()
        std = context.float().std().clamp(min=1e-6)
        out["context"] = (torch.randn_like(context.float()) * std + mean).to(dtype=context.dtype)
        return out

    if perturbation == "random_dataset":
        if not random_context_pool:
            raise ValueError("random_dataset perturbation requires a non-empty context pool.")
        pooled = torch.cat(random_context_pool, dim=0).to(device=device, dtype=context.dtype)
        indices = torch.randint(0, pooled.shape[0], (batch,), device=device)
        out["context"] = pooled[indices].clone()
        return out

    raise ValueError(f"Unknown perturbation: {perturbation}")


def _build_model_inputs(model, sample: dict[str, Any], tiled: bool) -> dict[str, Any]:
    with torch.no_grad():
        return model.build_inputs(sample, tiled=tiled)


def _compute_branch_losses(model, inputs: dict[str, Any]) -> dict[str, float]:
    losses = {}
    with torch.no_grad():
        if hasattr(model, "_compute_forward_video_loss"):
            losses["forward_video"] = float(model._compute_forward_video_loss(inputs).detach().float().item())
        if hasattr(model, "_compute_idm_action_loss"):
            losses["idm_action"] = float(model._compute_idm_action_loss(inputs).detach().float().item())
        if hasattr(model, "_compute_policy_action_loss"):
            losses["policy_action"] = float(model._compute_policy_action_loss(inputs).detach().float().item())
        if not losses:
            loss, loss_dict = model.training_loss(inputs)
            losses["training_loss"] = float(loss.detach().float().item())
            for key, value in loss_dict.items():
                losses[key] = float(value)
    return losses


def _collect_random_context_pool(loader: DataLoader, max_batches: int = 4) -> list[torch.Tensor]:
    pool = []
    for idx, batch in enumerate(loader):
        if idx >= max_batches:
            break
        if "context" in batch:
            pool.append(batch["context"].detach().cpu())
    return pool


def _normalize_prompt_text(text: str, wrap_default_prompt: bool) -> str:
    value = str(text)
    if wrap_default_prompt and "robot's point of view executing the following instruction" not in value:
        return DEFAULT_PROMPT.format(task=value)
    return value


def _load_prompt_variants(path: str | os.PathLike | None) -> dict[str, list[dict[str, str]]]:
    if path is None or str(path).strip() == "":
        return {}
    variant_path = Path(os.path.expanduser(os.path.expandvars(str(path))))
    if not variant_path.exists():
        raise FileNotFoundError(f"prompt_variants_path does not exist: {variant_path}")

    records = []
    if variant_path.suffix.lower() == ".jsonl":
        with variant_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        payload = json.loads(variant_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            records = payload.get("items", payload.get("variants", []))
            if not records and all(isinstance(v, list) for v in payload.values()):
                records = [
                    {"source": source, "variants": variants}
                    for source, variants in payload.items()
                ]
        elif isinstance(payload, list):
            records = payload
        else:
            raise ValueError(f"Unsupported prompt variants JSON payload type: {type(payload)}")

    variants_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Each prompt variant record must be a dict, got {type(record)}")
        source = record.get("source", record.get("prompt", record.get("instruction")))
        if source is None:
            raise ValueError(f"Prompt variant record missing source/prompt/instruction: {record}")
        wrap_source = bool(record.get("wrap_source", True))
        source_prompt = _normalize_prompt_text(str(source), wrap_default_prompt=wrap_source)

        raw_variants = record.get("variants")
        if raw_variants is None:
            variant_text = record.get("variant", record.get("text"))
            if variant_text is None:
                raise ValueError(f"Prompt variant record missing variants/variant/text: {record}")
            raw_variants = [
                {
                    "text": variant_text,
                    "type": record.get("type", "variant"),
                    "name": record.get("name", ""),
                }
            ]
        if not isinstance(raw_variants, list):
            raise ValueError(f"`variants` must be a list for source={source!r}")
        for idx, item in enumerate(raw_variants):
            if isinstance(item, str):
                variant = {"text": item, "type": record.get("type", "variant"), "name": f"variant_{idx}"}
            elif isinstance(item, dict):
                if "text" not in item and "prompt" not in item and "instruction" not in item:
                    raise ValueError(f"Variant item missing text/prompt/instruction: {item}")
                text = item.get("text", item.get("prompt", item.get("instruction")))
                variant = {
                    "text": str(text),
                    "type": str(item.get("type", record.get("type", "variant"))),
                    "name": str(item.get("name", f"variant_{idx}")),
                    "wrap": bool(item.get("wrap", record.get("wrap_variants", True))),
                }
            else:
                raise ValueError(f"Unsupported variant item type: {type(item)}")
            full_prompt = _normalize_prompt_text(variant["text"], wrap_default_prompt=bool(variant.get("wrap", True)))
            variants_by_source[source_prompt].append(
                {
                    "prompt": full_prompt,
                    "type": str(variant.get("type", "variant")),
                    "name": str(variant.get("name", "")),
                }
            )
    return dict(variants_by_source)


def _load_text_encoder_for_variants(cfg: DictConfig, device: str):
    from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    model_id = str(cfg.model.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"))
    tokenizer_model_id = str(cfg.model.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"))
    redirect_common_files = bool(cfg.model.get("redirect_common_files", True))
    context_len = int(cfg.data.train.get("context_len", cfg.model.get("tokenizer_max_len", 128)))
    torch_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))

    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    text_encoder = _load_registered_model(
        text_config.path,
        "wan_video_text_encoder",
        torch_dtype=torch_dtype,
        device=device,
    ).eval()
    text_encoder.requires_grad_(False)
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path,
        seq_len=context_len,
        clean="whitespace",
    )
    return tokenizer, text_encoder


def _encode_prompts(
    prompts: list[str],
    tokenizer,
    text_encoder,
    device: str,
    batch_size: int,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    encoded = {}
    for start in tqdm(range(0, len(prompts), batch_size), desc="encode prompt variants"):
        chunk = prompts[start:start + batch_size]
        ids, mask = tokenizer(chunk, return_mask=True, add_special_tokens=True)
        ids = ids.to(device)
        mask = mask.to(device, dtype=torch.bool)
        with torch.no_grad():
            context = text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for row, seq_len in enumerate(seq_lens):
            context[row, seq_len:] = 0
        # Match RobotVideoDataset behavior for Wan2.2 compatibility.
        mask = torch.ones_like(mask, dtype=torch.bool)
        for prompt, ctx, m in zip(chunk, context, mask):
            encoded[prompt] = (ctx.detach().cpu(), m.detach().cpu())
    return encoded


def _run_prompt_variant_tests(
    model,
    loader: DataLoader,
    variants_by_source: dict[str, list[dict[str, str]]],
    encoded_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    output_dir: Path,
    num_batches: int,
    seed: int,
    tiled: bool,
    max_per_source: int | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    matched_sources = set()
    iterator = iter(loader)
    for batch_idx in tqdm(range(num_batches), desc="prompt variant tests"):
        try:
            batch = next(iterator)
        except StopIteration:
            break
        prompts = _prompt_list(batch.get("prompt", []))
        for sample_idx, source_prompt in enumerate(prompts):
            variants = variants_by_source.get(source_prompt)
            if not variants:
                continue
            matched_sources.add(source_prompt)
            if max_per_source is not None:
                variants = variants[:max_per_source]

            base_sample = {}
            for key, value in batch.items():
                if torch.is_tensor(value):
                    base_sample[key] = value[sample_idx:sample_idx + 1].clone()
                elif isinstance(value, (list, tuple)):
                    base_sample[key] = [value[sample_idx]]
                else:
                    base_sample[key] = copy.deepcopy(value)

            torch.manual_seed(seed + batch_idx * 1000 + sample_idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + batch_idx * 1000 + sample_idx)
            clean_inputs = _build_model_inputs(model, base_sample, tiled=tiled)
            clean_losses = _compute_branch_losses(model, clean_inputs)
            clean_row = {
                "batch_index": batch_idx,
                "sample_index": sample_idx,
                "source_prompt": source_prompt,
                "variant_name": "source_clean",
                "variant_type": "clean",
                "variant_prompt": source_prompt,
            }
            clean_row.update(clean_losses)
            rows.append(clean_row)

            for variant in variants:
                prompt = variant["prompt"]
                if prompt not in encoded_prompts:
                    raise KeyError(f"Missing encoded prompt variant: {prompt}")
                context, context_mask = encoded_prompts[prompt]
                variant_sample = _clone_sample(base_sample)
                variant_sample["context"] = context.unsqueeze(0).to(dtype=base_sample["context"].dtype)
                variant_sample["context_mask"] = context_mask.unsqueeze(0)
                variant_sample["prompt"] = [prompt]

                torch.manual_seed(seed + batch_idx * 1000 + sample_idx)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + batch_idx * 1000 + sample_idx)
                inputs = _build_model_inputs(model, variant_sample, tiled=tiled)
                losses = _compute_branch_losses(model, inputs)
                row = {
                    "batch_index": batch_idx,
                    "sample_index": sample_idx,
                    "source_prompt": source_prompt,
                    "variant_name": variant.get("name", ""),
                    "variant_type": variant.get("type", "variant"),
                    "variant_prompt": prompt,
                }
                row.update(losses)
                rows.append(row)

    _write_rows_csv(rows, output_dir / "prompt_variant_losses.csv")
    metric_deltas: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    grouped_clean: dict[tuple[int, int, str], dict[str, float]] = {}
    for row in rows:
        if row["variant_type"] != "clean":
            continue
        key = (int(row["batch_index"]), int(row["sample_index"]), str(row["source_prompt"]))
        grouped_clean[key] = {
            metric: float(value)
            for metric, value in row.items()
            if metric not in {
                "batch_index",
                "sample_index",
                "source_prompt",
                "variant_name",
                "variant_type",
                "variant_prompt",
            }
        }
    for row in rows:
        if row["variant_type"] == "clean":
            continue
        key = (int(row["batch_index"]), int(row["sample_index"]), str(row["source_prompt"]))
        clean = grouped_clean.get(key, {})
        for metric, clean_value in clean.items():
            if metric in row:
                metric_deltas[str(row["variant_type"])][metric].append(float(row[metric]) - clean_value)

    summary = {
        "num_variant_rows": len(rows),
        "num_sources_with_variants": len(variants_by_source),
        "num_matched_sources": len(matched_sources),
        "matched_sources": sorted(matched_sources),
        "delta_vs_source_clean": {},
        "notes": [],
    }
    if not matched_sources:
        summary["notes"].append(
            "No variant source prompts matched sampled dataset prompts. "
            "Increase num_batches or check whether source strings match task instructions."
        )
    for variant_type, metrics in metric_deltas.items():
        summary["delta_vs_source_clean"][variant_type] = {}
        for metric, values in metrics.items():
            tensor = torch.tensor(values, dtype=torch.float64)
            summary["delta_vs_source_clean"][variant_type][metric] = {
                "mean": float(tensor.mean().item()),
                "std": float(tensor.std(unbiased=False).item()) if tensor.numel() > 1 else 0.0,
                "num": int(tensor.numel()),
            }
    with (output_dir / "prompt_variant_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def _masked_mean_context(context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(device=context.device, dtype=context.dtype).unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (context * mask_f).sum(dim=1) / denom


def _collect_probe_data(loader: DataLoader, max_samples: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    xs = []
    labels = []
    prompt_to_id: dict[str, int] = {}
    count = 0
    for batch in loader:
        context = batch["context"].float()
        mask = batch["context_mask"].bool()
        pooled = _masked_mean_context(context, mask)
        prompts = _prompt_list(batch.get("prompt", [""] * pooled.shape[0]))
        for idx, prompt in enumerate(prompts):
            if prompt not in prompt_to_id:
                prompt_to_id[prompt] = len(prompt_to_id)
            xs.append(pooled[idx].detach().cpu())
            labels.append(prompt_to_id[prompt])
            count += 1
            if count >= max_samples:
                return torch.stack(xs), torch.tensor(labels, dtype=torch.long), prompt_to_id
    if not xs:
        return torch.empty(0), torch.empty(0, dtype=torch.long), prompt_to_id
    return torch.stack(xs), torch.tensor(labels, dtype=torch.long), prompt_to_id


def _run_linear_probe(
    loader: DataLoader,
    output_dir: Path,
    max_samples: int,
    epochs: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    x, y, prompt_to_id = _collect_probe_data(loader, max_samples=max_samples)
    report: dict[str, Any] = {
        "num_samples": int(y.numel()),
        "num_classes": int(len(prompt_to_id)),
    }
    if y.numel() < 4 or len(prompt_to_id) < 2:
        report["skipped"] = "Need at least 4 samples and 2 prompt classes."
        return report

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(y.numel(), generator=generator)
    split = max(1, int(0.8 * y.numel()))
    split = min(split, y.numel() - 1)
    train_idx = perm[:split]
    test_idx = perm[split:]

    mean = x[train_idx].mean(dim=0, keepdim=True)
    std = x[train_idx].std(dim=0, keepdim=True).clamp(min=1e-6)
    x_norm = (x - mean) / std

    classifier = torch.nn.Linear(x.shape[1], len(prompt_to_id))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(int(epochs)):
        logits = classifier(x_norm[train_idx])
        loss = F.cross_entropy(logits, y[train_idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_pred = classifier(x_norm[train_idx]).argmax(dim=1)
        test_pred = classifier(x_norm[test_idx]).argmax(dim=1)
        train_acc = (train_pred == y[train_idx]).float().mean().item()
        test_acc = (test_pred == y[test_idx]).float().mean().item()

    report.update(
        {
            "train_samples": int(train_idx.numel()),
            "test_samples": int(test_idx.numel()),
            "train_accuracy": float(train_acc),
            "test_accuracy": float(test_acc),
        }
    )
    with (output_dir / "linear_probe_prompts.json").open("w", encoding="utf-8") as f:
        json.dump(prompt_to_id, f, indent=2, ensure_ascii=False)
    return report


def _iter_dataset_prompt_records_from_cfg(cfg: DictConfig) -> list[dict[str, Any]]:
    records_by_prompt: dict[str, dict[str, Any]] = {}
    for dataset_dir in cfg.data.train.dataset_dirs:
        dataset_path = Path(str(dataset_dir))
        tasks_path = dataset_path / "meta" / "tasks.jsonl"
        if not tasks_path.exists():
            raise FileNotFoundError(f"Missing tasks file for fast probe: {tasks_path}")
        with tasks_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                task = str(record["task"])
                prompt = DEFAULT_PROMPT.format(task=task)
                item = records_by_prompt.setdefault(
                    prompt,
                    {
                        "task": task,
                        "prompt": prompt,
                        "dataset_dirs": [],
                        "episode_count": 0,
                    },
                )
                item["dataset_dirs"].append(str(dataset_path))

        episodes_path = dataset_path / "meta" / "episodes.jsonl"
        if not episodes_path.exists():
            continue
        with episodes_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for task in record.get("tasks", []):
                    prompt = DEFAULT_PROMPT.format(task=str(task))
                    item = records_by_prompt.setdefault(
                        prompt,
                        {
                            "task": str(task),
                            "prompt": prompt,
                            "dataset_dirs": [str(dataset_path)],
                            "episode_count": 0,
                        },
                    )
                    item["episode_count"] += 1
    return list(records_by_prompt.values())


def _load_cached_context_for_prompt(cache_dir: str | os.PathLike, context_len: int, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = Path(str(cache_dir)) / f"{hashed}.t5_len{context_len}.wan22ti2v5b.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached context for fast probe: {path}")
    payload = torch.load(path, map_location="cpu")
    return payload["context"].float(), payload["mask"].bool()


def _run_linear_probe_from_cache(
    cfg: DictConfig,
    output_dir: Path,
    max_samples: int,
    epochs: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    cache_dir = cfg.data.train.get("text_embedding_cache_dir")
    if cache_dir is None:
        raise ValueError("cfg.data.train.text_embedding_cache_dir is required for fast linear probe.")
    context_len = int(cfg.data.train.get("context_len", 128))
    prompt_records = _iter_dataset_prompt_records_from_cfg(cfg)
    if len(prompt_records) < 2:
        return {
            "mode": "cache_episode_repeated",
            "num_samples": len(prompt_records),
            "num_classes": len(prompt_records),
            "skipped": "Need at least 2 cached prompts.",
        }

    per_class_cap = None
    if max_samples > 0:
        per_class_cap = max(2, max_samples // len(prompt_records))

    class_vectors = []
    xs = []
    labels = []
    prompt_to_id = {}
    task_by_prompt = {}
    class_episode_counts = {}
    used_samples_by_prompt = {}
    for class_id, record in enumerate(prompt_records):
        task = str(record["task"])
        prompt = str(record["prompt"])
        context, mask = _load_cached_context_for_prompt(cache_dir, context_len, prompt)
        pooled = _masked_mean_context(context.unsqueeze(0), torch.ones_like(mask).unsqueeze(0))[0]
        class_vectors.append(pooled)
        prompt_to_id[prompt] = class_id
        task_by_prompt[prompt] = task
        episode_count = int(record.get("episode_count", 0))
        repeats = max(1, episode_count)
        if per_class_cap is not None:
            repeats = min(repeats, per_class_cap)
        class_episode_counts[prompt] = episode_count
        used_samples_by_prompt[prompt] = repeats
        xs.extend([pooled] * repeats)
        labels.extend([class_id] * repeats)

    x = torch.stack(xs)
    y = torch.tensor(labels, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    train_parts = []
    test_parts = []
    for class_id in range(len(prompt_records)):
        class_idx = torch.nonzero(y == class_id, as_tuple=False).flatten()
        class_idx = class_idx[torch.randperm(class_idx.numel(), generator=generator)]
        if class_idx.numel() >= 2:
            num_test = max(1, int(round(0.2 * class_idx.numel())))
            num_test = min(num_test, class_idx.numel() - 1)
            test_parts.append(class_idx[:num_test])
            train_parts.append(class_idx[num_test:])
        else:
            train_parts.append(class_idx)
    train_idx = torch.cat(train_parts)
    test_idx = torch.cat(test_parts) if test_parts else torch.empty(0, dtype=torch.long)

    mean = x[train_idx].mean(dim=0, keepdim=True)
    std = x[train_idx].std(dim=0, keepdim=True).clamp(min=1e-6)
    x_norm = (x - mean) / std

    classifier = torch.nn.Linear(x.shape[1], len(prompt_records))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(int(epochs)):
        logits = classifier(x_norm[train_idx])
        loss = F.cross_entropy(logits, y[train_idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_pred = classifier(x_norm[train_idx]).argmax(dim=1)
        full_pred = classifier(x_norm).argmax(dim=1)
        train_acc = (train_pred == y[train_idx]).float().mean().item()
        if test_idx.numel() > 0:
            test_pred = classifier(x_norm[test_idx]).argmax(dim=1)
            test_acc = (test_pred == y[test_idx]).float().mean().item()
        else:
            test_acc = None
        full_acc = (full_pred == y).float().mean().item()

    report = {
        "mode": "cache_episode_repeated",
        "num_samples": int(y.numel()),
        "num_unique_cached_prompts": int(len(prompt_records)),
        "num_classes": int(len(prompt_records)),
        "train_samples": int(train_idx.numel()),
        "test_samples": int(test_idx.numel()),
        "train_accuracy": float(train_acc),
        "test_accuracy": None if test_acc is None else float(test_acc),
        "full_accuracy": float(full_acc),
        "max_samples": int(max_samples),
        "per_class_cap": per_class_cap,
        "pooling": "masked_mean_with_full_visible_mask_to_match_RobotVideoDataset",
        "interpretation": (
            "Fast probe repeats each cached prompt embedding according to episode counts and "
            "uses a stratified split. High accuracy means the fixed T5 context is easily "
            "recoverable as a task ID for seen command strings; it does not measure paraphrase "
            "or compositional language generalization."
        ),
    }
    with (output_dir / "linear_probe_prompts.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "prompt_to_id": prompt_to_id,
                "task_by_prompt": task_by_prompt,
                "episode_count_by_prompt": class_episode_counts,
                "used_samples_by_prompt": used_samples_by_prompt,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return report


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        perturbation = str(row["perturbation"])
        for key, value in row.items():
            if key in {"batch_index", "perturbation"}:
                continue
            grouped[perturbation][key].append(float(value))

    summary = {}
    clean = grouped.get("clean", {})
    for perturbation, metric_values in grouped.items():
        summary[perturbation] = {}
        for metric, values in metric_values.items():
            tensor = torch.tensor(values, dtype=torch.float64)
            mean = float(tensor.mean().item())
            std = float(tensor.std(unbiased=False).item()) if tensor.numel() > 1 else 0.0
            item = {"mean": mean, "std": std, "num_batches": int(tensor.numel())}
            if perturbation != "clean" and metric in clean and clean[metric]:
                clean_mean = float(torch.tensor(clean[metric], dtype=torch.float64).mean().item())
                item["delta_vs_clean"] = mean - clean_mean
                item["ratio_vs_clean"] = mean / clean_mean if abs(clean_mean) > 1e-12 else None
            summary[perturbation][metric] = item
    return summary


def _write_rows_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _update_metadata_from_batch(metadata: dict[str, Any], batch: dict[str, Any]) -> None:
    prompts = _prompt_list(batch.get("prompt", []))
    metadata["num_samples_seen"] += len(prompts)
    metadata["unique_prompts"].update(prompts)
    if "context_mask" in batch:
        mask = batch["context_mask"].float()
        metadata["context_mask_visible_fraction"].append(float(mask.mean().item()))


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging(log_level=logging.INFO)
    test_cfg = _merge_language_test_cfg(cfg)
    _prepare_cfg(cfg, test_cfg)
    set_global_seed(int(test_cfg.seed), get_worker_init_fn=False)

    output_dir = Path(str(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(cfg.output_dir)

    LOGGER.info("Output dir: %s", output_dir)
    LOGGER.info("Checkpoint: %s", cfg.ckpt)
    LOGGER.info("Language test config:\n%s", OmegaConf.to_yaml(test_cfg))

    variants_by_source = _load_prompt_variants(test_cfg.prompt_variants_path)
    encoded_prompts = {}
    if variants_by_source:
        all_variant_prompts = sorted(
            {variant["prompt"] for variants in variants_by_source.values() for variant in variants}
        )
        tokenizer, text_encoder = _load_text_encoder_for_variants(cfg, device=str(test_cfg.device))
        encoded_prompts = _encode_prompts(
            all_variant_prompts,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            device=str(test_cfg.device),
            batch_size=int(test_cfg.variant_encode_batch_size),
        )
        del tokenizer, text_encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    need_offline_losses = int(test_cfg.num_batches) > 0
    need_model = need_offline_losses or bool(variants_by_source)
    dataset = None
    loader = None
    random_context_pool = []
    model = None
    if need_model:
        dataset = instantiate(cfg.data.train)
        loader = _build_loader(
            dataset,
            batch_size=int(cfg.batch_size),
            num_workers=int(cfg.num_workers),
            shuffle=bool(test_cfg.shuffle_dataset),
            seed=int(test_cfg.seed) + 17,
        )
        random_context_pool = _collect_random_context_pool(
            loader,
            max_batches=int(test_cfg.random_context_pool_batches),
        )
        loader = _build_loader(
            dataset,
            batch_size=int(cfg.batch_size),
            num_workers=int(cfg.num_workers),
            shuffle=bool(test_cfg.shuffle_dataset),
            seed=int(test_cfg.seed),
        )
        model = _load_model(cfg, device=str(test_cfg.device))

    perturbations = [str(x) for x in test_cfg.perturbations]
    rows: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "ckpt": str(cfg.ckpt),
        "batch_size": int(cfg.batch_size),
        "num_requested_batches": int(test_cfg.num_batches),
        "perturbations": perturbations,
        "shuffle_dataset": bool(test_cfg.shuffle_dataset),
        "random_context_pool_batches": int(test_cfg.random_context_pool_batches),
        "num_samples_seen": 0,
        "unique_prompts": set(),
        "context_mask_visible_fraction": [],
    }
    if need_offline_losses:
        assert loader is not None and model is not None
        iterator = iter(loader)
        for batch_idx in tqdm(range(int(test_cfg.num_batches)), desc="offline language tests"):
            try:
                batch = next(iterator)
            except StopIteration:
                break
            _update_metadata_from_batch(metadata, batch)
            for perturbation in perturbations:
                torch.manual_seed(int(test_cfg.seed) + batch_idx)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(test_cfg.seed) + batch_idx)
                perturbed = _apply_context_perturbation(batch, perturbation, random_context_pool)
                try:
                    # Branch losses sample diffusion noise/timesteps internally. Reset
                    # the seed so all perturbations for this batch use identical draws.
                    torch.manual_seed(int(test_cfg.seed) + batch_idx)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(test_cfg.seed) + batch_idx)
                    inputs = _build_model_inputs(model, perturbed, tiled=bool(test_cfg.tiled))
                    losses = _compute_branch_losses(model, inputs)
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed perturbation={perturbation} batch_index={batch_idx}. "
                        "Check dataset context shape and model branch support."
                    ) from exc
                row = {"batch_index": batch_idx, "perturbation": perturbation}
                row.update(losses)
                rows.append(row)

    summary = _aggregate_rows(rows)
    _write_rows_csv(rows, output_dir / "offline_losses.csv")
    with (output_dir / "offline_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    serializable_metadata = dict(metadata)
    unique_prompts = sorted(serializable_metadata.pop("unique_prompts"))
    mask_fracs = serializable_metadata.pop("context_mask_visible_fraction")
    serializable_metadata["num_unique_prompts_seen"] = len(unique_prompts)
    serializable_metadata["unique_prompts_seen"] = unique_prompts
    serializable_metadata["context_mask_visible_fraction_mean"] = (
        float(sum(mask_fracs) / len(mask_fracs)) if mask_fracs else None
    )
    serializable_metadata["context_mask_visible_fraction_values"] = mask_fracs
    serializable_metadata["notes"] = []
    if int(cfg.batch_size) <= 1:
        serializable_metadata["notes"].append(
            "batch_size <= 1 makes shuffle and cross_task_shuffle ineffective."
        )
    if need_offline_losses and len(unique_prompts) <= 1:
        serializable_metadata["notes"].append(
            "Only one unique prompt was observed; cross-task language tests need more prompt diversity."
        )
    if mask_fracs and min(mask_fracs) >= 0.999:
        serializable_metadata["notes"].append(
            "context_mask is effectively all-visible; zero_keep_mask and zero_full_mask should match."
        )
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(serializable_metadata, f, indent=2, ensure_ascii=False)
    with (output_dir / "sampled_prompts.json").open("w", encoding="utf-8") as f:
        json.dump(unique_prompts, f, indent=2, ensure_ascii=False)

    probe_report = None
    if bool(test_cfg.run_linear_probe):
        if bool(test_cfg.fast_linear_probe):
            probe_report = _run_linear_probe_from_cache(
                cfg,
                output_dir=output_dir,
                max_samples=int(test_cfg.max_probe_samples),
                epochs=int(test_cfg.linear_probe_epochs),
                lr=float(test_cfg.linear_probe_lr),
                seed=int(test_cfg.seed),
            )
        else:
            if dataset is None:
                dataset = instantiate(cfg.data.train)
            probe_loader = _build_loader(
                dataset,
                batch_size=int(cfg.batch_size),
                num_workers=int(cfg.num_workers),
                shuffle=bool(test_cfg.shuffle_dataset),
                seed=int(test_cfg.seed) + 101,
            )
            probe_report = _run_linear_probe(
                probe_loader,
                output_dir=output_dir,
                max_samples=int(test_cfg.max_probe_samples),
                epochs=int(test_cfg.linear_probe_epochs),
                lr=float(test_cfg.linear_probe_lr),
                seed=int(test_cfg.seed),
            )
        with (output_dir / "linear_probe_summary.json").open("w", encoding="utf-8") as f:
            json.dump(probe_report, f, indent=2, ensure_ascii=False)

    variant_report = None
    if variants_by_source:
        assert model is not None
        if dataset is None:
            dataset = instantiate(cfg.data.train)
        variant_loader = _build_loader(
            dataset,
            batch_size=int(cfg.batch_size),
            num_workers=int(cfg.num_workers),
            shuffle=bool(test_cfg.shuffle_dataset),
            seed=int(test_cfg.seed) + 202,
        )
        max_per_source = (
            None
            if test_cfg.variant_max_per_source is None
            else int(test_cfg.variant_max_per_source)
        )
        variant_report = _run_prompt_variant_tests(
            model=model,
            loader=variant_loader,
            variants_by_source=variants_by_source,
            encoded_prompts=encoded_prompts,
            output_dir=output_dir,
            num_batches=int(test_cfg.num_batches),
            seed=int(test_cfg.seed),
            tiled=bool(test_cfg.tiled),
            max_per_source=max_per_source,
        )

    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        OmegaConf.save(cfg, f)

    print(json.dumps(
        {
            "metadata": serializable_metadata,
            "offline_summary": summary,
            "linear_probe": probe_report,
            "prompt_variants": variant_report,
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
