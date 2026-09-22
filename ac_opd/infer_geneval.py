"""GenEval-style inference script adapted for FLUX.1-dev with manual multi-GPU sharding."""

import argparse
import json
import os

import torch
import numpy as np
from PIL import Image
from tqdm import trange
from einops import rearrange
from torchvision.utils import make_grid
from torchvision.transforms import ToTensor
from pytorch_lightning import seed_everything
from diffusers import FluxPipeline


torch.set_grad_enabled(False)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "metadata_file",
        type=str,
        help="JSONL file containing lines of metadata for each prompt",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="black-forest-labs/FLUX.1-dev",
        help="HuggingFace model name or local path",
    )

    parser.add_argument(
        "--outdir",
        type=str,
        nargs="?",
        default="outputs",
        help="Directory to write results to",
    )

    parser.add_argument(
        "--n_samples",
        type=int,
        default=4,
        help="Number of samples per prompt",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=28,
        help="Number of inference steps for FLUX",
    )

    parser.add_argument(
        "--H",
        type=int,
        default=512,
        help="Image height",
    )

    parser.add_argument(
        "--W",
        type=int,
        default=512,
        help="Image width",
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=3.5,
        help="FLUX guidance scale",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for reproducible sampling",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="How many samples can be produced simultaneously",
    )

    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=256,
        help="Max text sequence length for FLUX",
    )

    parser.add_argument(
        "--skip_grid",
        action="store_true",
        help="Skip saving grid image",
    )

    parser.add_argument(
        "--cpu_offload",
        action="store_true",
        help="Use model CPU offload to reduce GPU memory usage",
    )

    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip prompt folder if enough samples already exist",
    )

    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="LoRA path. Directory, HF repo id, or .safetensors file path. If None, no LoRA is loaded.",
    )

    parser.add_argument(
        "--lora_scale",
        type=float,
        default=1.0,
        help="LoRA adapter scale",
    )

    # Manual multi-GPU sharding.
    # Each process handles prompt indices:
    #   rank, rank + world_size, rank + 2 * world_size, ...
    parser.add_argument(
        "--rank",
        type=int,
        default=0,
        help="Rank for manual prompt sharding",
    )

    parser.add_argument(
        "--world_size",
        type=int,
        default=1,
        help="World size for manual prompt sharding",
    )

    return parser.parse_args()


def load_flux_pipeline(opt):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("=" * 80)
    print(f"Loading FLUX model: {opt.model}")
    print(f"dtype: {dtype}")
    print("=" * 80)

    pipe = FluxPipeline.from_pretrained(
        opt.model,
        torch_dtype=dtype,
    )

    if opt.lora_path is not None and opt.lora_path.lower() != "none":
        print("=" * 80)
        print(f"Loading LoRA from: {opt.lora_path}")
        print(f"LoRA scale       : {opt.lora_scale}")
        print("=" * 80)

        pipe.load_lora_weights(
            opt.lora_path,
            adapter_name="opd_lora",
        )

        pipe.set_adapters(
            ["opd_lora"],
            adapter_weights=[opt.lora_scale],
        )
    else:
        print("=" * 80)
        print("No LoRA loaded. Running base model.")
        print("=" * 80)

    if torch.cuda.is_available():
        if opt.cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
    else:
        pipe = pipe.to("cpu")

    pipe.set_progress_bar_config(disable=True)

    if hasattr(pipe, "vae"):
        try:
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()
        except Exception:
            pass

    pipe.transformer.eval()

    if pipe.text_encoder is not None:
        pipe.text_encoder.eval()

    if pipe.text_encoder_2 is not None:
        pipe.text_encoder_2.eval()

    return pipe


def count_existing_samples(sample_path):
    if not os.path.isdir(sample_path):
        return 0

    existing = [
        f for f in os.listdir(sample_path)
        if f.lower().endswith(".png")
    ]

    return len(existing)


def main(opt):
    assert opt.rank >= 0
    assert opt.world_size >= 1
    assert opt.rank < opt.world_size

    with open(opt.metadata_file, "r", encoding="utf-8") as fp:
        metadatas = [json.loads(line) for line in fp]

    model = load_flux_pipeline(opt)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    shard_indices = list(range(opt.rank, len(metadatas), opt.world_size))

    print("=" * 80)
    print(f"Rank             : {opt.rank}/{opt.world_size}")
    print(f"Device           : {device}")
    print(f"Metadata file    : {opt.metadata_file}")
    print(f"Total prompts    : {len(metadatas)}")
    print(f"Assigned prompts : {len(shard_indices)}")
    print(f"Outdir           : {opt.outdir}")
    print(f"LoRA path        : {opt.lora_path}")
    print(f"LoRA scale       : {opt.lora_scale}")
    print(f"n_samples        : {opt.n_samples}")
    print(f"batch_size       : {opt.batch_size}")
    print(f"steps            : {opt.steps}")
    print(f"H/W              : {opt.H}/{opt.W}")
    print(f"scale            : {opt.scale}")
    print(f"seed             : {opt.seed}")
    print("=" * 80)

    os.makedirs(opt.outdir, exist_ok=True)

    for index in shard_indices:
        metadata = metadatas[index]

        # Keep same seed sequence per prompt, matching original script behavior.
        seed_everything(opt.seed)

        outpath = os.path.join(opt.outdir, f"{index:0>5}")
        sample_path = os.path.join(outpath, "samples")
        os.makedirs(sample_path, exist_ok=True)

        prompt = metadata["prompt"]
        n_rows = opt.batch_size
        batch_size = opt.batch_size

        print("=" * 80)
        print(f"[Rank {opt.rank}] Prompt ({index: >5}/{len(metadatas)}): '{prompt}'")
        print(f"[Rank {opt.rank}] Outpath: {outpath}")
        print("=" * 80)

        if opt.skip_existing:
            existing_count = count_existing_samples(sample_path)

            if existing_count >= opt.n_samples:
                print(
                    f"[Rank {opt.rank}] Skip existing prompt {index}: "
                    f"{existing_count} samples found."
                )
                continue

        with open(os.path.join(outpath, "metadata.jsonl"), "w", encoding="utf-8") as fp:
            json.dump(metadata, fp, ensure_ascii=False)
            fp.write("\n")

        sample_count = 0
        all_samples = []

        generator = torch.Generator(device=device).manual_seed(opt.seed)

        with torch.inference_mode():
            num_batches = (opt.n_samples + batch_size - 1) // batch_size

            for _ in trange(
                num_batches,
                desc=f"Rank {opt.rank} Sampling",
                disable=False,
            ):
                cur_bs = min(batch_size, opt.n_samples - sample_count)

                outputs = model(
                    prompt=prompt,
                    height=opt.H,
                    width=opt.W,
                    num_inference_steps=opt.steps,
                    guidance_scale=opt.scale,
                    num_images_per_prompt=cur_bs,
                    generator=generator,
                    max_sequence_length=opt.max_sequence_length,
                )

                samples = outputs.images

                for sample in samples:
                    save_path = os.path.join(sample_path, f"{sample_count:05}.png")
                    sample.save(save_path)
                    sample_count += 1

                if not opt.skip_grid:
                    all_samples.append(
                        torch.stack(
                            [ToTensor()(sample) for sample in samples],
                            dim=0,
                        )
                    )

            if not opt.skip_grid:
                if len(all_samples) > 0:
                    grid = torch.stack(all_samples, dim=0)
                    grid = rearrange(grid, "n b c h w -> (n b) c h w")
                    grid = make_grid(grid, nrow=n_rows)

                    grid = 255.0 * rearrange(grid, "c h w -> h w c").cpu().numpy()
                    grid = Image.fromarray(grid.astype(np.uint8))
                    grid.save(os.path.join(outpath, "grid.png"))

                    del grid

        del all_samples

    print(f"[Rank {opt.rank}] Done.")


if __name__ == "__main__":
    opt = parse_args()
    main(opt)