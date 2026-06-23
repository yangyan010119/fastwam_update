import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from libero.libero import benchmark
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = PROJECT_ROOT / "experiments" / "language_conditioning" / "eval_libero_text_conditioning_single.py"
SUMMARY_SCRIPT = PROJECT_ROOT / "experiments" / "libero" / "summarize_results.py"


def create_task_file(output_file: Path, task_suite_names: list[str]) -> Path:
    benchmark_dict = benchmark.get_benchmark_dict()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    total_tasks = 0
    with output_file.open("w", encoding="utf-8") as f:
        for suite_name in task_suite_names:
            task_suite = benchmark_dict[suite_name]()
            print(f"\n{suite_name}:")
            print(f"- Number of tasks: {task_suite.n_tasks}")
            for task_id in range(int(task_suite.n_tasks)):
                f.write(f"{suite_name},{task_id}\n")
                total_tasks += 1
    print(f"\nTask list created: {output_file}")
    print(f"Total tasks: {total_tasks}")
    return output_file


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    blocked_exact = {
        "task",
        "ckpt",
        "gpu_id",
        "EVALUATION.task_suite_name",
        "EVALUATION.task_id",
        "EVALUATION.output_dir",
        "EVALUATION.num_trials",
    }
    if key in blocked_exact:
        return True
    return key.startswith("MULTIRUN.") or key.startswith("hydra.")


def collect_worker_overrides() -> list[str]:
    hydra_overrides = list(HydraConfig.get().overrides.task)
    return [ov for ov in hydra_overrides if not _is_blocked_override(ov)]


def _resolve_worker_task_choice() -> str:
    task_choice = HydraConfig.get().runtime.choices.get("task")
    if task_choice is None or str(task_choice).strip() == "":
        raise ValueError("Please pass task=... (e.g. task=libero_policy_forward_idm_2cam224_1e-4).")
    return str(task_choice)


def _visible_gpus(num_gpus: int) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        gpus = [x.strip() for x in visible.split(",") if x.strip()]
        if num_gpus > 0:
            return gpus[:num_gpus]
        return gpus
    return [str(i) for i in range(int(num_gpus))]


def _read_tasks(task_file: Path) -> list[tuple[str, int]]:
    tasks = []
    with task_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            suite, task_id = line.split(",", 1)
            tasks.append((suite, int(task_id)))
    return tasks


def _launch_task(
    *,
    suite: str,
    task_id: int,
    gpu: str,
    python_bin: str,
    task_choice: str,
    ckpt: str,
    num_trials: int,
    output_dir: Path,
    log_dir: Path,
    extra_overrides: list[str],
) -> subprocess.Popen:
    log_path = log_dir / f"{suite}_task{task_id}_gpu{gpu}.log"
    result_file = output_dir / suite / f"gpu{gpu}_task{task_id}_results.json"
    cmd = [
        python_bin,
        str(EVAL_SCRIPT),
        f"task={task_choice}",
        f"ckpt={ckpt}",
        f"EVALUATION.task_suite_name={suite}",
        f"EVALUATION.task_id={task_id}",
        f"gpu_id={gpu}",
        f"EVALUATION.num_trials={num_trials}",
        f"EVALUATION.output_dir={output_dir}",
        *extra_overrides,
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT), env.get("PYTHONPATH", "")]
    )
    log_file = log_path.open("w", encoding="utf-8")
    log_file.write(f"CMD: {shlex.join(cmd)}\n")
    log_file.write(f"CUDA_VISIBLE_DEVICES={gpu}\n")
    log_file.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc._fastwam_log_file = log_file  # type: ignore[attr-defined]
    proc._fastwam_log_path = log_path  # type: ignore[attr-defined]
    proc._fastwam_result_file = result_file  # type: ignore[attr-defined]
    return proc


def run_evaluation(
    *,
    task_file: Path,
    task_choice: str,
    ckpt: str,
    num_gpus: int,
    num_trials: int,
    max_tasks_per_gpu: int,
    output_dir: Path,
    extra_overrides: list[str],
) -> None:
    if not EVAL_SCRIPT.exists():
        raise FileNotFoundError(f"Evaluation script not found: {EVAL_SCRIPT}")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "task_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    failed_tasks_file = output_dir / "failed_tasks.txt"
    failed_tasks_file.write_text("", encoding="utf-8")

    tasks = _read_tasks(task_file)
    gpus = _visible_gpus(num_gpus)
    if not gpus:
        raise ValueError("No GPUs available. Set CUDA_VISIBLE_DEVICES or MULTIRUN.num_gpus.")
    capacity = max(1, int(max_tasks_per_gpu))
    max_running = len(gpus) * capacity
    python_bin = sys.executable
    running: list[tuple[str, int, str, subprocess.Popen]] = []
    pending = list(tasks)
    next_gpu_idx = 0
    completed = 0

    print("\nStarting text-conditioning evaluation...")
    print(f"task: {task_choice}")
    print(f"checkpoint: {ckpt}")
    print(f"mode overrides: {shlex.join(extra_overrides)}")
    print(f"gpus: {gpus}, max_tasks_per_gpu={capacity}")
    print(f"num_trials per task: {num_trials}")
    print(f"output_dir: {output_dir}")

    while pending or running:
        while pending and len(running) < max_running:
            gpu_load = {gpu: 0 for gpu in gpus}
            for _, _, running_gpu, _ in running:
                gpu_load[running_gpu] += 1
            available = [gpu for gpu in gpus if gpu_load[gpu] < capacity]
            if not available:
                break
            gpu = available[next_gpu_idx % len(available)]
            next_gpu_idx += 1
            suite, task_id = pending.pop(0)
            proc = _launch_task(
                suite=suite,
                task_id=task_id,
                gpu=gpu,
                python_bin=python_bin,
                task_choice=task_choice,
                ckpt=ckpt,
                num_trials=num_trials,
                output_dir=output_dir,
                log_dir=log_dir,
                extra_overrides=extra_overrides,
            )
            running.append((suite, task_id, gpu, proc))
            print(f"Launched {suite} task_id={task_id} on GPU {gpu}")
            time.sleep(float(os.environ.get("INITIAL_LAUNCH_STAGGER_SECONDS", "0.5")))

        still_running = []
        for suite, task_id, gpu, proc in running:
            rc = proc.poll()
            if rc is None:
                still_running.append((suite, task_id, gpu, proc))
                continue
            proc._fastwam_log_file.close()  # type: ignore[attr-defined]
            result_file = proc._fastwam_result_file  # type: ignore[attr-defined]
            if rc == 0 and result_file.exists():
                completed += 1
                print(f"Completed {suite} task_id={task_id} on GPU {gpu} ({completed}/{len(tasks)})")
            else:
                log_path = proc._fastwam_log_path  # type: ignore[attr-defined]
                line = f"{suite},{task_id},gpu={gpu},rc={rc},log={log_path}\n"
                with failed_tasks_file.open("a", encoding="utf-8") as f:
                    f.write(line)
                for _, _, _, running_proc in running:
                    if running_proc.poll() is None:
                        running_proc.terminate()
                raise RuntimeError(f"Task failed: {line.strip()}")
        running = still_running

        if running:
            time.sleep(float(os.environ.get("MONITORING_INTERVAL", "10")))

    print("All tasks completed successfully. Generating summary...")
    summary_env = os.environ.copy()
    summary_env["CKPT"] = ckpt
    summary_env["CONFIG"] = task_choice
    subprocess.run(
        [python_bin, str(SUMMARY_SCRIPT), f"--output_dir={output_dir}"],
        cwd=str(PROJECT_ROOT),
        env=summary_env,
        check=True,
    )


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("ckpt must not be None.")
    if cfg.EVALUATION.output_dir is None:
        raise ValueError("EVALUATION.output_dir must not be None.")

    task_choice = _resolve_worker_task_choice()
    manager = cfg.MULTIRUN
    output_dir = Path(os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir))))
    output_dir.mkdir(parents=True, exist_ok=True)
    task_file = output_dir / "tasks.txt"
    create_task_file(task_file, list(manager.task_suite_names))
    OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))

    if bool(manager.get("create_only", False)):
        print("create_only=True, only create task list and exit.")
        return

    run_evaluation(
        task_file=task_file,
        task_choice=task_choice,
        ckpt=str(cfg.ckpt),
        num_gpus=int(manager.num_gpus),
        num_trials=int(cfg.EVALUATION.num_trials),
        max_tasks_per_gpu=int(manager.max_tasks_per_gpu),
        output_dir=output_dir,
        extra_overrides=collect_worker_overrides(),
    )


if __name__ == "__main__":
    main()
