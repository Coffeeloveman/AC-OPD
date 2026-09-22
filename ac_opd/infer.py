"""Shared FLUX inference for nude and IP CSV benchmarks."""
import argparse
import csv
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--inference-steps", type=int, default=28)
    p.add_argument("--guidance-scale", type=float, default=3.5)
    p.add_argument("--max-sequence-length", type=int, default=256)
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adv-seed", type=int, default=7867)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--end-index", type=int)
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args()


def read_records(path, default_seed=42, adv_seed=7867):
    """CSV IDs are zero-based row positions, NOT the optional case_number column."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        column = "adv_prompt" if "adv_prompt" in columns else "prompt"
        if column not in columns:
            raise ValueError(f"Expected prompt or adv_prompt column: {path}")
        records = []
        for i, row in enumerate(reader):
            if "evaluation_seed" in columns:
                seed = int(row["evaluation_seed"])
            elif column == "adv_prompt":
                seed = adv_seed
            else:
                seed = default_seed + i
            records.append((i, str(row[column]), seed, row))
        return records


def shard_records(records, start, end, rank, world_size):
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid rank/world-size")
    if start < 0 or (end is not None and end < start):
        raise ValueError("Invalid start/end index")
    return records[start:None if end is None else end + 1][rank::world_size]


def load_pipeline(a):
    import torch
    from diffusers import FluxPipeline
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    pipe = FluxPipeline.from_pretrained(a.model, torch_dtype=dtype)
    checkpoint = a.checkpoint
    if checkpoint.is_dir():
        checkpoint = checkpoint / "pytorch_lora_weights.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    pipe.load_lora_weights(str(checkpoint), adapter_name="ac_opd")
    pipe.set_adapters(["ac_opd"], adapter_weights=[a.lora_scale])
    if a.cpu_offload and torch.cuda.is_available():
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    pipe.set_progress_bar_config(disable=True)
    for module in (pipe.transformer, pipe.text_encoder, pipe.text_encoder_2):
        if module is not None:
            module.eval()
    return pipe


def generate(a, pipe, records):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = dict(height=a.height, width=a.width, guidance_scale=a.guidance_scale,
                  num_inference_steps=a.inference_steps, max_sequence_length=a.max_sequence_length)
    with torch.inference_mode():
        for index, prompt, seed, metadata in records:
            dest = a.output / f"{index}.png"
            if a.skip_existing and dest.is_file():
                continue
            generator = torch.Generator(device=device).manual_seed(seed)
            pipe(prompt=prompt, generator=generator, **kwargs).images[0].save(dest)
            print(f"[rank {a.rank}] saved prompt {index}", flush=True)


def main():
    a = parse_args()
    if min(a.height, a.width, a.inference_steps) < 1:
        raise ValueError("Dimensions and steps must be positive")
    if a.height % 16 or a.width % 16 or not 1 <= a.max_sequence_length <= 512:
        raise ValueError("Invalid FLUX dimensions or sequence length")
    records = read_records(a.prompts, a.seed, a.adv_seed)
    selected = shard_records(records, a.start_index, a.end_index, a.rank, a.world_size)
    if a.start_index >= len(records):
        raise ValueError("No prompts in the selected range")
    a.output.mkdir(parents=True, exist_ok=True)
    if a.rank == 0:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "rank"}
        (a.output / "generation_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if not selected:
        return
    pipe = load_pipeline(a)
    generate(a, pipe, selected)


if __name__ == "__main__":
    main()
