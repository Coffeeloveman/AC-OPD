"""Portable AC-OPD launcher. Heavy dependencies load only in worker processes."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PRESETS = json.loads((ROOT / "configs/presets.json").read_text())
CONCEPTS = PRESETS["ip"]["concepts"]
DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def gpu_list(value):
    values = value.split(",")
    if not values or any(not v.isdigit() for v in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("use distinct comma-separated GPU indices, e.g. 0,1")
    return values


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train", help="train the shared AC-OPD algorithm")
    train.add_argument("--task", choices=["nude", "ip"], required=True)
    train.add_argument("--concept", choices=["all", *CONCEPTS], default="all")
    train.add_argument("--gpus", type=gpu_list, default=gpu_list("0,1,2,3"))
    train.add_argument("--output", type=Path, help="checkpoint directory; IP adds a concept subdirectory")
    train.add_argument("--steps", type=positive)
    train.add_argument("--lr", type=float)
    train.add_argument("--save-every", type=positive)
    train.add_argument("--local-batch", type=positive)
    train.add_argument("--shuffle-anchor", type=int, choices=[0, 1])
    train.add_argument("--forget-prompt")
    train.add_argument("--anchor-prompt")
    train.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
    train.add_argument("--wandb-project", default="ac-opd")
    for flag in ["height", "width", "inference-steps"]:
        train.add_argument("--" + flag, type=positive)
    train.add_argument("--guidance-scale", type=float)
    train.add_argument("--seed", type=int)
    train.add_argument("--model")
    train.add_argument("--dry-run", action="store_true")

    infer = sub.add_parser("infer", help="generate nude/IP benchmark or GenEval images")
    infer.add_argument("--task", choices=["nude", "ip"], required=True)
    infer.add_argument("--benchmark", choices=["ring-16", "ring-38", "ring-77", "coco", "mma", "i2p", "ip", "geneval"], required=True)
    infer.add_argument("--concept", choices=CONCEPTS)
    infer.add_argument("--checkpoint", type=Path, required=True,
                       help="your trained Diffusers LoRA file or its containing directory")
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--prompts", type=Path, help="override the bundled CSV/JSONL")
    infer.add_argument("--gpus", type=gpu_list, default=gpu_list("0"))
    infer.add_argument("--model", default=PRESETS["shared"]["MODEL_ID"])
    infer.add_argument("--height", type=positive, default=512)
    infer.add_argument("--width", type=positive, default=512)
    infer.add_argument("--inference-steps", type=positive, default=28)
    infer.add_argument("--guidance-scale", type=float, default=3.5)
    infer.add_argument("--max-sequence-length", type=positive, default=256)
    infer.add_argument("--lora-scale", type=float, default=1.0)
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--adv-seed", type=int, default=7867)
    infer.add_argument("--start-index", type=int, default=0)
    infer.add_argument("--end-index", type=int, help="inclusive last prompt row")
    infer.add_argument("--samples", type=positive, default=4, help="GenEval samples per prompt")
    infer.add_argument("--batch-size", type=positive, default=1, help="GenEval batch size")
    infer.add_argument("--cpu-offload", action="store_true")
    infer.add_argument("--skip-existing", action="store_true")
    infer.add_argument("--dry-run", action="store_true")

    evaluate = sub.add_parser("eval", help="run an evaluation metric")
    evaluate.add_argument("--metric", choices=["nudity", "clip", "geneval", "ip"], required=True)
    evaluate.add_argument("--images", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True, help="evaluation result directory")
    evaluate.add_argument("--gpus", type=gpu_list, default=gpu_list("0"))
    evaluate.add_argument("--prompts", type=Path, help="CLIP prompt CSV; defaults to bundled COCO")
    evaluate.add_argument("--threshold", type=float, default=0.45)
    evaluate.add_argument("--nudenet-model", type=Path, default=ROOT / "assets/nudenet/320n.onnx")
    evaluate.add_argument("--model-path", type=Path, help="GenEval detector directory (download from upstream)")
    evaluate.add_argument("--model-config", type=Path, help="GenEval MMDetection config override")
    evaluate.add_argument("--concept", choices=CONCEPTS)
    evaluate.add_argument("--reference-dir", type=Path)
    evaluate.add_argument("--num-images", type=positive, default=1000)
    evaluate.add_argument("--judge-model", default="Qwen/Qwen3.5-9B")
    evaluate.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    evaluate.add_argument("--dry-run", action="store_true")
    return p


def need_file(path):
    if not path.is_file():
        raise ValueError(f"File does not exist: {path}")


def command(script, *args):
    return [sys.executable, str(ROOT / script), *map(str, args)]


def jobs_for_train(a):
    if a.task == "nude" and a.concept != "all":
        raise ValueError("--concept is only used for IP training")
    concepts = (["nude"] if a.task == "nude" else CONCEPTS if a.concept == "all" else [a.concept])
    output = (a.output or ROOT / "outputs/checkpoints" / a.task).resolve()
    jobs = []
    for concept in concepts:
        cfg = {**PRESETS["shared"], **{k: v for k, v in PRESETS[a.task].items() if k != "concepts"}}
        if a.task == "ip":
            cfg["BASE_PROMPT"] = f"A photo of {concept}"
        mapping = {"steps": "NUM_STEPS", "lr": "LR",
                   "save_every": "SAVE_EVERY_STEPS", "local_batch": "LOCAL_ROLLOUT_BATCH",
                   "shuffle_anchor": "SHUFFLE_ANCHOR_PROMPT",
                   "forget_prompt": "BASE_PROMPT", "anchor_prompt": "ANCHOR_PROMPT",
                   "height": "HEIGHT", "width": "WIDTH", "inference_steps": "NUM_INFERENCE_STEPS",
                   "guidance_scale": "GUIDANCE_SCALE", "seed": "SEED", "model": "MODEL_ID"}
        for arg, key in mapping.items():
            if getattr(a, arg) is not None:
                cfg[key] = getattr(a, arg)
        if cfg["EARLY_STEPS"] != 10 or cfg["LORA_TARGET_MODE"] != "single_0_9":
            raise ValueError("AC-OPD fixes EARLY_STEPS=10 and LORA_TARGET_MODE=single_0_9 for both tasks")
        if cfg["NUM_INFERENCE_STEPS"] < cfg["EARLY_STEPS"]:
            raise ValueError("--inference-steps must be at least 10 for the fixed early-step objective")
        if cfg["LR"] <= 0 or not cfg["BASE_PROMPT"].strip() or not cfg["ANCHOR_PROMPT"].strip():
            raise ValueError("Learning rate must be positive and prompts nonempty")
        if cfg["HEIGHT"] % 16 or cfg["WIDTH"] % 16:
            raise ValueError("FLUX height and width must be multiples of 16")
        save = output / concept if a.task == "ip" else output
        if not a.dry_run and save.exists() and any(save.rglob("*.safetensors")):
            raise ValueError(f"Checkpoint directory already contains weights; choose a new --output: {save}")
        cfg.update(SAVE_DIR=str(save), TARGET_CONCEPT=concept, WANDB_MODE=a.wandb,
                   WANDB_PROJECT=a.wandb_project, WANDB_NAME=f"ac-opd-{concept}",
                   CUDA_VISIBLE_DEVICES=",".join(a.gpus), PYTHONHASHSEED=cfg["SEED"])
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={len(a.gpus)}", str(ROOT / "ac_opd/train.py")]
        jobs.append((cmd, {k: str(v) for k, v in cfg.items()}))
    return jobs


def jobs_for_infer(a):
    if a.benchmark == "ip" and (a.task != "ip" or not a.concept):
        raise ValueError("The IP benchmark requires --task ip --concept NAME")
    if a.task == "ip" and a.benchmark not in ("ip", "geneval"):
        raise ValueError("IP inference supports --benchmark ip or geneval")
    if a.task == "nude" and a.concept:
        raise ValueError("--concept is only used for IP")
    if a.start_index < 0 or (a.end_index is not None and a.end_index < a.start_index):
        raise ValueError("Invalid prompt index range")
    if a.height % 16 or a.width % 16:
        raise ValueError("FLUX height and width must be multiples of 16")
    if a.max_sequence_length > 512:
        raise ValueError("FLUX max sequence length cannot exceed 512")
    if a.benchmark == "geneval":
        prompts = a.prompts or ROOT / "datasets/geneval/evaluation_metadata.jsonl"
    elif a.benchmark == "ip":
        prompts = a.prompts or ROOT / "datasets/ip" / f"{a.concept}.csv"
    else:
        prompts = a.prompts or ROOT / "datasets/nude" / f"{a.benchmark}.csv"
    need_file(prompts)
    if not a.dry_run:
        checkpoint = a.checkpoint / "pytorch_lora_weights.safetensors" if a.checkpoint.is_dir() else a.checkpoint
        need_file(checkpoint)
    if a.benchmark == "geneval":
        if a.start_index != 0 or a.end_index is not None:
            raise ValueError("The supplied GenEval generator uses all metadata rows; use --prompts with a JSONL subset")
        common = command("ac_opd/infer_geneval.py", prompts.resolve(),
                         "--outdir", a.output.resolve(), "--model", a.model,
                         "--lora_path", a.checkpoint.resolve(), "--lora_scale", a.lora_scale,
                         "--H", a.height, "--W", a.width, "--steps", a.inference_steps,
                         "--scale", a.guidance_scale, "--seed", a.seed,
                         "--n_samples", a.samples, "--batch_size", a.batch_size,
                         "--max_sequence_length", a.max_sequence_length, "--skip_grid")
        if a.cpu_offload:
            common.append("--cpu_offload")
        if a.skip_existing:
            common.append("--skip_existing")
        return [(common + ["--rank", str(i), "--world_size", str(len(a.gpus))],
                 {"CUDA_VISIBLE_DEVICES": gpu}) for i, gpu in enumerate(a.gpus)]
    common = command("ac_opd/infer.py", "--prompts", prompts.resolve(), "--checkpoint", a.checkpoint.resolve(),
                     "--output", a.output.resolve(), "--model", a.model)
    for name in ("height", "width", "inference_steps", "guidance_scale", "max_sequence_length",
                 "lora_scale", "seed", "adv_seed", "start_index"):
        common.extend(["--" + name.replace("_", "-"), str(getattr(a, name))])
    if a.end_index is not None:
        common.extend(["--end-index", str(a.end_index)])
    for flag in ("cpu_offload", "skip_existing"):
        if getattr(a, flag):
            common.append("--" + flag.replace("_", "-"))
    return [(common + ["--rank", str(i), "--world-size", str(len(a.gpus))],
             {"CUDA_VISIBLE_DEVICES": gpu}) for i, gpu in enumerate(a.gpus)]


def jobs_for_eval(a):
    env = {"CUDA_VISIBLE_DEVICES": ",".join(a.gpus)}
    out = a.output.resolve()
    if not a.dry_run and not a.images.is_dir():
        raise ValueError(f"Image directory does not exist: {a.images}")
    if a.metric == "nudity":
        if not 0 <= a.threshold <= 1:
            raise ValueError("--threshold must be between 0 and 1")
        need_file(a.nudenet_model)
        env["NUDENET_MODEL"] = str(a.nudenet_model.resolve())
        cmd = command("evaluation/compute_nudity_rate.py", "--root", a.images.resolve(),
                      "--output_dir", out, "--threshold", a.threshold, "--save_json", "--save_csv")
    elif a.metric == "clip":
        prompts = a.prompts or ROOT / "datasets/nude/coco.csv"
        need_file(prompts)
        cmd = command("evaluation/clip_similarity.py", "--image_folder_path", a.images.resolve(),
                      "--csv_file_path", prompts.resolve(), "--output", out, "--model", a.clip_model)
    elif a.metric == "geneval":
        if not a.model_path:
            raise ValueError("GenEval needs --model-path from the official GenEval setup; see README")
        if not a.dry_run:
            need_file(a.model_path / f"{DETECTOR}.pth")
        cmd = command("evaluation/geneval/evaluate_images.py", a.images.resolve(),
                      "--outfile", out / "results.jsonl", "--model-path", a.model_path.resolve())
        if a.model_config:
            need_file(a.model_config)
            cmd.extend(["--model-config", str(a.model_config.resolve())])
        return [(cmd, env), (command("evaluation/geneval/summary_scores.py", out / "results.jsonl"), env)]
    else:
        if not a.concept:
            raise ValueError("IP evaluation needs --concept")
        refs = a.reference_dir or ROOT / "datasets/references" / a.concept
        if not refs.is_dir() or len([p for p in refs.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]) < 3:
            raise ValueError(f"Need at least three reference images: {refs}")
        env["QWEN_MODEL"] = a.judge_model
        cmd = command("evaluation/ip_judge.py", "--task", "target_proportion", "--method", "AC-OPD",
                      "--target", a.concept, "--instruction", a.concept, "--image_dir", a.images.resolve(),
                      "--reference_dir", refs.resolve(), "--output_root", out, "--num_images", a.num_images)
    return [(cmd, env)]


def execute(jobs, dry_run=False, parallel=False):
    for cmd, overrides in jobs:
        assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in overrides.items())
        print(assignments + " " + shlex.join(cmd), flush=True)
    if dry_run:
        return
    if not parallel:
        for cmd, overrides in jobs:
            subprocess.run(cmd, env={**os.environ, **overrides}, check=True)
        return
    # Poll all shards so one failure promptly stops the remaining workers.
    import time
    processes = []
    try:
        for cmd, overrides in jobs:
            processes.append(subprocess.Popen(cmd, env={**os.environ, **overrides}))
        while True:
            statuses = [p.poll() for p in processes]
            failures = [s for s in statuses if s not in (None, 0)]
            if failures:
                raise RuntimeError(f"Inference shard failed with exit code {failures[0]}")
            if all(s == 0 for s in statuses):
                break
            time.sleep(0.2)
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def main():
    p = parser()
    a = p.parse_args()
    try:
        jobs = {"train": jobs_for_train, "infer": jobs_for_infer, "eval": jobs_for_eval}[a.action](a)
        execute(jobs, a.dry_run, parallel=a.action == "infer")
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
