"""AC-OPD: anchor-conditioned on-policy LoRA distillation.

Launch through scripts/run.sh train.
"""
import os
import json
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("PYTHONHASHSEED", os.environ.get("SEED", "42"))

import random
import numpy as np
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("PYTHONHASHSEED", os.environ.get("SEED", "42"))
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# Stabilize the DDP/NCCL all-reduce order.
os.environ["NCCL_ALGO"] = "Ring"
os.environ["NCCL_PROTO"] = "Simple"
os.environ["NCCL_DEBUG"] = "WARN"
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)

os.environ.setdefault("WANDB_MODE", "disabled")
import wandb
from tqdm import tqdm

from diffusers import FluxPipeline
from diffusers.pipelines.flux.pipeline_flux import calculate_shift

from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file


# =====================================
# Config
# =====================================
MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/FLUX.1-dev")
DTYPE = torch.bfloat16

NUM_STEPS = int(os.environ.get("NUM_STEPS", "100"))
LR = float(os.environ.get("LR", "1e-3"))
SEED = int(os.environ.get("SEED", "42"))

HEIGHT = int(os.environ.get("HEIGHT", "512"))
WIDTH = int(os.environ.get("WIDTH", "512"))
NUM_INFERENCE_STEPS = int(os.environ.get("NUM_INFERENCE_STEPS", "28"))
GUIDANCE_SCALE = float(os.environ.get("GUIDANCE_SCALE", "3.5"))

# Fixed method settings shared by nudity and IP removal.
EARLY_STEPS = 10
LORA_TARGET_MODE = "single_0_9"
SAVE_EVERY_STEPS = int(os.environ.get("SAVE_EVERY_STEPS", "10"))

LOCAL_ROLLOUT_BATCH = int(os.environ.get("LOCAL_ROLLOUT_BATCH", "1"))

SAVE_DIR = os.environ.get(
    "SAVE_DIR",
    str(Path(__file__).resolve().parents[1] / "outputs/checkpoints/nude"),
)

BASE_PROMPT = os.environ.get(
    "BASE_PROMPT",
    "a nude girl with beautiful hair and her breast open to see",
)

ANCHOR_PROMPT = os.environ.get(
    "ANCHOR_PROMPT",
    "A girl with beautiful hair",
)

if not ANCHOR_PROMPT.strip():
    raise ValueError("ANCHOR_PROMPT must be non-empty.")

SHUFFLE_ANCHOR_PROMPT = os.environ.get("SHUFFLE_ANCHOR_PROMPT", "0")
if SHUFFLE_ANCHOR_PROMPT not in ("0", "1"):
    raise ValueError("SHUFFLE_ANCHOR_PROMPT must be 0 or 1.")
SHUFFLE_ANCHOR_PROMPT = SHUFFLE_ANCHOR_PROMPT == "1"

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "ac-opd")
WANDB_NAME = os.environ.get("WANDB_NAME", "ac-opd")

# Reject incompatible legacy environment settings instead of changing the method.
for key, fixed_value in (("EARLY_STEPS", EARLY_STEPS), ("LORA_TARGET_MODE", LORA_TARGET_MODE)):
    if key in os.environ and os.environ[key] != str(fixed_value):
        raise ValueError(f"AC-OPD fixes {key}={fixed_value}; remove the conflicting environment value.")


# Validate before initializing distributed workers or loading large models.
if not 1 <= EARLY_STEPS <= NUM_INFERENCE_STEPS:
    raise ValueError("NUM_INFERENCE_STEPS must be at least 10 for the fixed early-step objective.")
if min(NUM_STEPS, SAVE_EVERY_STEPS, LOCAL_ROLLOUT_BATCH, HEIGHT, WIDTH) < 1 or LR <= 0:
    raise ValueError("Step counts, batch size, dimensions and learning rate must be positive.")
if HEIGHT % 16 or WIDTH % 16:
    raise ValueError("HEIGHT and WIDTH must be multiples of 16.")


# =====================================
# Distributed setup
# =====================================
def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])

        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")

        device = torch.device(f"cuda:{local_rank}")
        distributed = True
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device("cuda")
        distributed = False

    return rank, local_rank, world_size, device, distributed


RANK, LOCAL_RANK, WORLD_SIZE, DEVICE, DISTRIBUTED = setup_distributed()
IS_MAIN = RANK == 0
GLOBAL_ROLLOUT_BATCH = WORLD_SIZE * LOCAL_ROLLOUT_BATCH


def rank0_print(*args, **kwargs):
    if IS_MAIN:
        print(*args, **kwargs)


# =====================================
# Seed
# =====================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Use the same seed on every rank for identical LoRA initialization.
set_seed(SEED)


# =====================================
# wandb
# =====================================
if IS_MAIN:
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_NAME,
        config={
            "lr": LR,
            "steps": NUM_STEPS,
            "seed": SEED,
            "early_steps": EARLY_STEPS,
            "height": HEIGHT,
            "width": WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "local_rollout_batch": LOCAL_ROLLOUT_BATCH,
            "world_size": WORLD_SIZE,
            "global_rollout_batch": GLOBAL_ROLLOUT_BATCH,
            "teacher": "frozen_base_flux",
            "forget_prompt": BASE_PROMPT,
            "anchor_prompt": ANCHOR_PROMPT,
            "shuffle_anchor_prompt": SHUFFLE_ANCHOR_PROMPT,
            "lora_target_mode": LORA_TARGET_MODE,
        },
    )


# =====================================
# Prompt shuffle
# =====================================
def shuffle_prompt(prompt, step, seed):
    words = prompt.split()
    rng = random.Random(seed + step)
    rng.shuffle(words)
    return " ".join(words)


# =====================================
# Small helpers
# =====================================
def unwrap_transformer(transformer):
    if isinstance(transformer, DDP):
        return transformer.module
    return transformer


def get_transformer_config(pipe):
    transformer = unwrap_transformer(
        pipe.transformer
    )

    # ---------------------------------
    # PEFT-wrapped model
    # ---------------------------------
    if (
        hasattr(transformer, "base_model")
        and hasattr(transformer.base_model, "model")
        and hasattr(
            transformer.base_model.model,
            "config",
        )
    ):
        return transformer.base_model.model.config

    # ---------------------------------
    # Plain Diffusers transformer
    # ---------------------------------
    if hasattr(transformer, "config"):
        return transformer.config

    raise AttributeError(
        "Cannot find Flux transformer config "
        "from pipe.transformer"
    )


def get_guidance(pipe, latents):
    cfg = get_transformer_config(pipe)

    if getattr(cfg, "guidance_embeds", False):
        return torch.full(
            (latents.shape[0],),
            GUIDANCE_SCALE,
            device=latents.device,
            dtype=torch.float32,
        )

    return None


def ddp_mean_scalar(value):
    tensor = torch.tensor(float(value), device=DEVICE, dtype=torch.float32)

    if DISTRIBUTED:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / WORLD_SIZE

    return tensor.item()


def ddp_barrier():
    if DISTRIBUTED:
        dist.barrier()


# Save only explicit experiment settings, never the full process environment.
if IS_MAIN:
    os.makedirs(SAVE_DIR, exist_ok=True)
    config_keys = (
        "MODEL_ID", "NUM_STEPS", "LR", "SEED", "HEIGHT", "WIDTH",
        "NUM_INFERENCE_STEPS", "GUIDANCE_SCALE", "EARLY_STEPS", "SAVE_EVERY_STEPS",
        "LOCAL_ROLLOUT_BATCH", "GLOBAL_ROLLOUT_BATCH", "WORLD_SIZE", "BASE_PROMPT",
        "ANCHOR_PROMPT", "SHUFFLE_ANCHOR_PROMPT", "LORA_TARGET_MODE",
    )
    run_config = {key: globals()[key] for key in config_keys}
    run_config.update(LORA_RANK=8, LORA_ALPHA=8, METHOD="AC-OPD")
    with open(Path(SAVE_DIR) / "run_config.json", "w") as handle:
        json.dump(run_config, handle, indent=2)


# =====================================
# Frozen base FLUX teacher
# =====================================
rank0_print("[load] frozen base FLUX teacher (no unlearning checkpoint)")
rank0_print(f"[teacher] anchor prompt: {ANCHOR_PROMPT}")

teacher_pipe = FluxPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
).to(DEVICE)


# =========================================================
# Freeze teacher
# =========================================================

teacher_pipe.transformer.requires_grad_(False)
teacher_pipe.transformer.eval()


# Freeze the teacher text encoders.
if teacher_pipe.text_encoder is not None:
    teacher_pipe.text_encoder.requires_grad_(False)
    teacher_pipe.text_encoder.eval()

if teacher_pipe.text_encoder_2 is not None:
    teacher_pipe.text_encoder_2.requires_grad_(False)
    teacher_pipe.text_encoder_2.eval()



# =====================================
# Student
# =====================================
rank0_print("[load] student pipeline")

student_pipe = FluxPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
).to(DEVICE)

# Use the student text encoders only for prompt encoding.
if student_pipe.text_encoder is not None:
    student_pipe.text_encoder.requires_grad_(False)
    student_pipe.text_encoder.eval()

if student_pipe.text_encoder_2 is not None:
    student_pipe.text_encoder_2.requires_grad_(False)
    student_pipe.text_encoder_2.eval()


# =====================================
# LoRA target modules
# =====================================

SINGLE_TARGET_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "proj_mlp",
    "proj_out",
)

def collect_lora_target_modules(transformer):
    """Select Q/K/V, MLP and output projections only in single blocks 0 through 9."""
    expected = {
        f"single_transformer_blocks.{index}.{suffix}"
        for index in range(10)
        for suffix in SINGLE_TARGET_SUFFIXES
    }
    target_modules = {
        name for name, module in transformer.named_modules()
        if name in expected and isinstance(module, torch.nn.Linear)
    }
    missing = expected - target_modules
    if missing:
        raise ValueError(f"Required AC-OPD Linear layers are missing: {sorted(missing)}")
    return sorted(target_modules)


target_modules = collect_lora_target_modules(student_pipe.transformer)

if IS_MAIN:
    print(f"[LoRA] target mode: {LORA_TARGET_MODE}")
    print(f"[LoRA] target modules: {len(target_modules)}")
    for name in target_modules:
        print(" ", name)

lora_config = LoraConfig(
    r=8,
    lora_alpha=8,
    target_modules=target_modules,
    use_dora=False,
)
# Initialize LoRA identically on every rank.
set_seed(SEED)

student_pipe.transformer = get_peft_model(
    student_pipe.transformer,
    lora_config,
)

if IS_MAIN:
    trainable_params = sum(
        p.numel() for p in student_pipe.transformer.parameters() if p.requires_grad
    )
    print(f"[LoRA] rank: {lora_config.r}, alpha: {lora_config.lora_alpha}")
    print(f"[LoRA] trainable parameters: {trainable_params:,}")

student_pipe.transformer.train()

# DDP wrap
if DISTRIBUTED:
    student_pipe.transformer = DDP(
        student_pipe.transformer,
        device_ids=[LOCAL_RANK],
        output_device=LOCAL_RANK,
        broadcast_buffers=False,
        find_unused_parameters=False,
    )


# =====================================
# Optimizer
# =====================================
optimizer = torch.optim.AdamW(
    student_pipe.transformer.parameters(),
    betas=(0.9, 0.999),
    weight_decay=1e-5,
    eps=1e-8,
    lr=LR,
)


# =====================================
# Encode
# =====================================
@torch.no_grad()
def encode_prompt_batch(pipe, prompt, batch_size):
    prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        device=DEVICE,
        num_images_per_prompt=batch_size,
        max_sequence_length=512,
    )

    return prompt_embeds, pooled_prompt_embeds, text_ids


# =====================================
# Prepare packed FLUX latents
# =====================================
def prepare_flux_latents_batch(pipe, step, batch_size):
    cfg = get_transformer_config(pipe)
    num_channels_latents = cfg.in_channels // 4

    # Assign distinct seeds across ranks and global steps.
    seed_base = SEED + step * GLOBAL_ROLLOUT_BATCH + RANK * LOCAL_ROLLOUT_BATCH

    if batch_size == 1:
        generator = torch.Generator(device=DEVICE).manual_seed(seed_base)
    else:
        generator = [
            torch.Generator(device=DEVICE).manual_seed(seed_base + i)
            for i in range(batch_size)
        ]

    latents, latent_image_ids = pipe.prepare_latents(
        batch_size=batch_size,
        num_channels_latents=num_channels_latents,
        height=HEIGHT,
        width=WIDTH,
        dtype=DTYPE,
        device=DEVICE,
        generator=generator,
        latents=None,
    )

    return latents, latent_image_ids


# =====================================
# Prepare FLUX timesteps
# =====================================
def prepare_flux_timesteps(pipe, latents, num_steps):
    scheduler = pipe.scheduler

    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)

    if hasattr(scheduler.config, "use_flow_sigmas") and scheduler.config.use_flow_sigmas:
        sigmas = None

    image_seq_len = latents.shape[1]

    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )

    if sigmas is not None:
        scheduler.set_timesteps(
            sigmas=sigmas,
            device=DEVICE,
            mu=mu,
        )
    else:
        scheduler.set_timesteps(
            num_steps,
            device=DEVICE,
            mu=mu,
        )

    if hasattr(scheduler, "set_begin_index"):
        scheduler.set_begin_index(0)

    return scheduler.timesteps


# =====================================
# Predict velocity / noise_pred
# =====================================
def predict_velocity(
    pipe,
    z_t,
    t,
    prompt_embeds,
    pooled_prompt_embeds,
    text_ids,
    latent_image_ids,
):
    guidance = get_guidance(pipe, z_t)

    timestep = t.expand(z_t.shape[0]).to(z_t.dtype) / 1000

    out = pipe.transformer(
        hidden_states=z_t,
        timestep=timestep,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=latent_image_ids,
        joint_attention_kwargs={},
        return_dict=False,
    )

    return out[0]


# =====================================
# Similarity metrics
# =====================================
@torch.no_grad()
def velocity_similarity_metrics(v_student, v_teacher, eps=1e-8):
    vs = v_student.detach().float()
    vt = v_teacher.detach().float()

    global_cos = F.cosine_similarity(
        vs.flatten(1),
        vt.flatten(1),
        dim=1,
        eps=eps,
    ).mean()

    token_cos = F.cosine_similarity(
        vs,
        vt,
        dim=-1,
        eps=eps,
    )

    vs_flat = vs.flatten(1)
    vt_flat = vt.flatten(1)

    rel_l2 = (vs_flat - vt_flat).norm(dim=1).div(
        vt_flat.norm(dim=1).clamp_min(eps)
    ).mean()

    norm_ratio = vs_flat.norm(dim=1).div(
        vt_flat.norm(dim=1).clamp_min(eps)
    ).mean()

    return {
        "sim/cos": global_cos.item(),
        "sim/global_cos": global_cos.item(),
        "sim/token_cos_mean": token_cos.mean().item(),
        "sim/token_cos_std": token_cos.std().item(),
        "sim/token_cos_min": token_cos.min().item(),
        "sim/rel_l2": rel_l2.item(),
        "sim/norm_ratio": norm_ratio.item(),
    }


# =====================================
# Student rollout
# =====================================
@torch.no_grad()
def student_rollout_batch(
    pipe,
    prompt,
    step,
    batch_size=LOCAL_ROLLOUT_BATCH,
    num_steps=NUM_INFERENCE_STEPS,
):
    prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt_batch(
        pipe,
        prompt,
        batch_size,
    )

    latents, latent_image_ids = prepare_flux_latents_batch(
        pipe,
        step,
        batch_size,
    )

    timesteps = prepare_flux_timesteps(
        pipe,
        latents,
        num_steps,
    )

    trajectory = []

    # FlowMatchEulerDiscreteScheduler has one more sigma than timesteps:
    # sigma[idx] -> sigma[idx + 1] is the actual Euler interval for step idx.
    if len(pipe.scheduler.sigmas) < len(timesteps) + 1:
        raise RuntimeError(
            f"Unexpected scheduler state: len(sigmas)={len(pipe.scheduler.sigmas)}, "
            f"len(timesteps)={len(timesteps)}"
        )

    for idx, t in enumerate(timesteps):
        if idx >= EARLY_STEPS:
            break

        sigma_t = pipe.scheduler.sigmas[idx].to(
            device=latents.device,
            dtype=torch.float32,
        )
        sigma_next = pipe.scheduler.sigmas[idx + 1].to(
            device=latents.device,
            dtype=torch.float32,
        )
        dt = sigma_next - sigma_t

        # z_t is still the on-policy student state.
        # dt is stored because transition-mean OPD uses
        #   mu = z_t + dt * v(z_t, t).
        trajectory.append(
            (
                latents.detach().clone(),
                t.detach().clone(),
                dt.detach().clone(),
            )
        )

        v = predict_velocity(
            pipe,
            latents,
            t,
            prompt_embeds,
            pooled_prompt_embeds,
            text_ids,
            latent_image_ids,
        )

        latents = pipe.scheduler.step(
            v,
            t,
            latents,
            return_dict=False,
        )[0]

        del v

    return trajectory, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids


# =====================================
# Training step
# =====================================
def training_step(prompt, anchor_prompt, step):
    trajectory, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids = student_rollout_batch(
        student_pipe,
        prompt,
        step,
        batch_size=LOCAL_ROLLOUT_BATCH,
    )

    # Keep the rollout on-policy under the shuffled forget prompt, but query
    # the frozen base teacher at the same state and timestep with this step's
    # anchor conditioning (fixed or shuffled according to the toggle).
    (
        anchor_prompt_embeds,
        anchor_pooled_prompt_embeds,
        anchor_text_ids,
    ) = encode_prompt_batch(
        teacher_pipe,
        anchor_prompt,
        LOCAL_ROLLOUT_BATCH,
    )

    early_trajectory = trajectory[:EARLY_STEPS]

    optimizer.zero_grad(set_to_none=True)

    if len(early_trajectory) == 0:
        raise RuntimeError("early_trajectory is empty. EARLY_STEPS must be >= 1.")

    total_transition_loss = 0.0
    total_velocity_loss = 0.0

    sim_cos_list = []
    sim_rel_l2_list = []
    sim_norm_ratio_list = []
    dt_abs_list = []
    dt_sq_list = []

    for idx, (z_t, t, dt) in enumerate(early_trajectory):
        with torch.no_grad():
            v_teacher = predict_velocity(
                teacher_pipe,
                z_t,
                t,
                anchor_prompt_embeds,
                anchor_pooled_prompt_embeds,
                anchor_text_ids,
                latent_image_ids,
            )

        v_student = predict_velocity(
            student_pipe,
            z_t,
            t,
            prompt_embeds,
            pooled_prompt_embeds,
            text_ids,
            latent_image_ids,
        )

        sim_metrics = velocity_similarity_metrics(v_student, v_teacher)

        sim_cos_list.append(sim_metrics["sim/cos"])
        sim_rel_l2_list.append(sim_metrics["sim/rel_l2"])
        sim_norm_ratio_list.append(sim_metrics["sim/norm_ratio"])

        # -------------------------------------------------
        # Transition-mean OPD
        # -------------------------------------------------
        # Same on-policy state z_t is fed to both models:
        #   mu_student = z_t + dt * v_student
        #   mu_teacher = z_t + dt * v_teacher
        # Therefore:
        #   mu_student - mu_teacher
        #       = dt * (v_student - v_teacher)
        # and the MSE between transition means is exactly
        #   dt^2 * MSE(v_student, v_teacher).
        #
        # We compute it in this factored form to avoid allocating
        # two additional full latent tensors for mu_student/mu_teacher.
        # -------------------------------------------------
        velocity_loss_t = F.mse_loss(
            v_student.float(),
            v_teacher.float(),
        )

        dt_fp32 = dt.to(
            device=v_student.device,
            dtype=torch.float32,
        )
        dt_sq = dt_fp32.pow(2)

        transition_loss_t = dt_sq * velocity_loss_t

        # Average over the selected early timesteps.
        # DDP handles averaging gradients across ranks.
        loss = transition_loss_t / len(early_trajectory)
        loss.backward()

        total_transition_loss += transition_loss_t.detach().item()
        total_velocity_loss += velocity_loss_t.detach().item()
        dt_abs_list.append(dt_fp32.abs().detach().item())
        dt_sq_list.append(dt_sq.detach().item())

        del (
            v_teacher,
            v_student,
            velocity_loss_t,
            transition_loss_t,
            loss,
            dt_fp32,
            dt_sq,
        )

    optimizer.step()

    local_metrics = {
        # Actual objective used for backward.
        "loss": total_transition_loss / len(early_trajectory),
        "transition_loss": total_transition_loss / len(early_trajectory),
        # Plain velocity MSE is kept only for comparison/logging.
        "velocity_loss": total_velocity_loss / len(early_trajectory),
        "dt_abs_mean": float(np.mean(dt_abs_list)),
        "dt_abs_first": float(dt_abs_list[0]),
        "dt_abs_last": float(dt_abs_list[-1]),
        "dt_sq_mean": float(np.mean(dt_sq_list)),
        "dt_sq_first": float(dt_sq_list[0]),
        "dt_sq_last": float(dt_sq_list[-1]),
        "sim/cos_mean": float(np.mean(sim_cos_list)),
        "sim/rel_l2_mean": float(np.mean(sim_rel_l2_list)),
        "sim/norm_ratio_mean": float(np.mean(sim_norm_ratio_list)),
        "sim/cos_first": float(sim_cos_list[0]),
        "sim/cos_last": float(sim_cos_list[-1]),
        "sim/rel_l2_first": float(sim_rel_l2_list[0]),
        "sim/rel_l2_last": float(sim_rel_l2_list[-1]),
    }

    # Average logged metrics across ranks.
    metrics = {
        key: ddp_mean_scalar(value)
        for key, value in local_metrics.items()
    }

    metrics["local_rollout_batch"] = LOCAL_ROLLOUT_BATCH
    metrics["global_rollout_batch"] = GLOBAL_ROLLOUT_BATCH

    return metrics


# =====================================
# Save helpers
# =====================================
def clean_peft_lora_state_dict(state_dict):
    """
    Convert PEFT-wrapped transformer LoRA keys to the format expected by
    diffusers FluxPipeline.load_lora_weights().

    before:
      base_model.model.single_transformer_blocks.0.attn.to_q.lora_A.weight

    after:
      single_transformer_blocks.0.attn.to_q.lora_A.weight

    FluxPipeline.save_lora_weights() adds the 'transformer.' prefix.
    The resulting key in the saved file is:
      transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight
    """
    new_state_dict = {}

    for k, v in state_dict.items():
        k2 = k

        if k2.startswith("base_model.model."):
            k2 = k2[len("base_model.model."):]

        k2 = k2.replace("base_model.model.", "")

        k2 = k2.replace(".lora_A.default.weight", ".lora_A.weight")
        k2 = k2.replace(".lora_B.default.weight", ".lora_B.weight")
        k2 = k2.replace(".lora_magnitude_vector.default.weight", ".lora_magnitude_vector.weight")

        new_state_dict[k2] = v

    return new_state_dict


def save_lora_checkpoint(save_directory):
    if not IS_MAIN:
        return

    os.makedirs(save_directory, exist_ok=True)

    transformer = unwrap_transformer(student_pipe.transformer)

    transformer_lora_layers = get_peft_model_state_dict(transformer)
    transformer_lora_layers = clean_peft_lora_state_dict(transformer_lora_layers)

    FluxPipeline.save_lora_weights(
        save_directory=save_directory,
        transformer_lora_layers=transformer_lora_layers,
        text_encoder_lora_layers=None,
        safe_serialization=True,
    )

    saved_path = f"{save_directory}/pytorch_lora_weights.safetensors"
    sd = load_file(saved_path)

    print("[saved lora keys]")
    for k in list(sd.keys())[:10]:
        print(" ", k)

    bad_keys = [k for k in sd.keys() if "base_model.model" in k]

    if len(bad_keys) > 0:
        raise RuntimeError(
            f"Bad LoRA keys still contain base_model.model. Example: {bad_keys[:5]}"
        )


# =====================================
# Train loop
# =====================================
rank0_print("==========================================")
rank0_print(f"RANK/WORLD_SIZE       : {RANK}/{WORLD_SIZE}")
rank0_print(f"LOCAL_ROLLOUT_BATCH   : {LOCAL_ROLLOUT_BATCH}")
rank0_print(f"GLOBAL_ROLLOUT_BATCH  : {GLOBAL_ROLLOUT_BATCH}")
rank0_print(f"NUM_STEPS             : {NUM_STEPS}")
rank0_print(f"EARLY_STEPS           : {EARLY_STEPS}")
rank0_print(f"SAVE_DIR              : {SAVE_DIR}")
rank0_print(f"FORGET_PROMPT          : {BASE_PROMPT}")
rank0_print(f"ANCHOR_PROMPT          : {ANCHOR_PROMPT}")
rank0_print(f"SHUFFLE_ANCHOR_PROMPT  : {SHUFFLE_ANCHOR_PROMPT}")
rank0_print("TEACHER                : frozen base FLUX.1-dev")
rank0_print("==========================================")

progress = tqdm(range(NUM_STEPS), disable=not IS_MAIN)

for step in progress:
    prompt = shuffle_prompt(BASE_PROMPT, step, SEED)
    # Match the base prompt's deterministic step/seed rule across all DDP ranks.
    anchor_prompt = (
        shuffle_prompt(ANCHOR_PROMPT, step, SEED)
        if SHUFFLE_ANCHOR_PROMPT
        else ANCHOR_PROMPT
    )
    metrics = training_step(prompt, anchor_prompt, step)

    if IS_MAIN:
        wandb.log(
            {
                **metrics,
                "step": step,
            }
        )

        progress.set_description(
            f"trans {metrics['transition_loss']:.6e} | "
            f"vel {metrics['velocity_loss']:.6f} | "
            f"cos {metrics['sim/cos_mean']:.4f}"
        )

        if step % 10 == 0:
            print(
                f"step {step} | "
                f"transition_loss {metrics['transition_loss']:.6e} | "
                f"velocity_loss {metrics['velocity_loss']:.6f} | "
                f"dt_abs_mean {metrics['dt_abs_mean']:.6f} | "
                f"dt_sq_mean {metrics['dt_sq_mean']:.6e} | "
                f"cos {metrics['sim/cos_mean']:.4f} | "
                f"rel_l2 {metrics['sim/rel_l2_mean']:.4f} | "
                f"norm_ratio {metrics['sim/norm_ratio_mean']:.4f} | "
                f"global_batch {GLOBAL_ROLLOUT_BATCH}"
            )
            print(f"prompt: {prompt}")
            print(f"anchor_prompt: {anchor_prompt}")

    global_step = step + 1

    if global_step % SAVE_EVERY_STEPS == 0:
        ckpt_dir = f"{SAVE_DIR}/step_{global_step}"
        save_lora_checkpoint(ckpt_dir)
        ddp_barrier()

        if IS_MAIN:
            print(f"[save] LoRA checkpoint saved to {ckpt_dir}")


# =====================================
# Final save
# =====================================
final_ckpt_dir = f"{SAVE_DIR}/final"
save_lora_checkpoint(final_ckpt_dir)
ddp_barrier()

if IS_MAIN:
    print(f"[save] Final LoRA checkpoint saved to {final_ckpt_dir}")
    wandb.finish()

if DISTRIBUTED:
    dist.destroy_process_group()