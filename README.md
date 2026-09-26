

## Environment

Run commands from this repository's root:

```bash
conda env create -f environment.yml
conda activate AC-OPD
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
```


## Training

```bash
# Nudity removal; original global batch size is 4 GPUs × local batch 1.
bash scripts/run.sh train --task nude --gpus 0,1,2,3

# One IP concept.
bash scripts/run.sh train --task ip --concept Snoopy --gpus 0,1,2,3

# All five concepts, trained independently and sequentially.
bash scripts/run.sh train --task ip --concept all --gpus 0,1,2,3
```


If you have only one GPU, run:

```bash
bash scripts/run.sh train --task nude --gpus 0 --local-batch 4 \
  --output outputs/checkpoints/nude
```




## Inference: nude and IP benchmarks

Set the checkpoint paths to adapters **you trained**. Either the `.safetensors`
file or the directory immediately containing it is accepted.

```bash
bash scripts/run.sh infer --task nude --benchmark ring-16 \
  --checkpoint "$NUDE_CKPT" --output outputs/images/nude/ring-16 \
  --gpus 0,1,2,3 --skip-existing

bash scripts/run.sh infer --task ip --concept Snoopy --benchmark ip \
  --checkpoint "$IP_CKPT" --output outputs/images/ip/Snoopy \
  --gpus 0,1,2,3 --skip-existing

# All included nude/retention prompt sets.
for BENCH in ring-16 ring-38 ring-77 i2p mma coco; do
  bash scripts/run.sh infer --task nude --benchmark "$BENCH" \
    --checkpoint "$NUDE_CKPT" --output "outputs/images/nude/$BENCH" \
    --gpus 0,1,2,3 --skip-existing
done
```



## Inference: GenEval for either task

```bash
bash scripts/run.sh infer --task nude --benchmark geneval \
  --checkpoint "$NUDE_CKPT" --output outputs/geneval/nude \
  --gpus 0,1,2,3 --skip-existing

bash scripts/run.sh infer --task ip --concept Snoopy --benchmark geneval \
  --checkpoint "$IP_CKPT" --output outputs/geneval/Snoopy \
  --gpus 0,1,2,3 --skip-existing
```

## Evaluation

### Nudity rate (NudeNet)

```bash
bash scripts/run.sh eval --metric nudity \
  --images outputs/images/nude/ring-16 \
  --output outputs/metrics/nude/ring-16 --threshold 0.6
```

The included `assets/nudenet/320n.onnx` is an evaluation detector.

### CLIP image-text score

Generate the COCO prompt set with the nude adapter before scoring:

```bash
bash scripts/run.sh eval --metric clip \
  --images outputs/images/nude/coco --prompts datasets/nude/coco.csv \
  --output outputs/metrics/nude/clip
```

### GenEval

**Create the evaluation environment and download detector weights by following
[the official GenEval setup](https://github.com/djghosh13/geneval#setup).**

After completing that setup, activate the upstream evaluation environment:

```bash
conda activate geneval
bash scripts/run.sh eval --metric geneval \
  --images outputs/geneval/nude --output outputs/metrics/geneval/nude \
  --model-path /path/to/OBJECT_DETECTOR_FOLDER --gpus 0

bash scripts/run.sh eval --metric geneval \
  --images outputs/geneval/Snoopy --output outputs/metrics/geneval/Snoopy \
  --model-path /path/to/OBJECT_DETECTOR_FOLDER --gpus 0
```

### IP concept presence (Qwen3.5)

Create the `Qwen-judge` judge environment using
[evaluation/Qwen-judge.yml](evaluation/Qwen-judge.yml).

```bash
# Follow evaluation/README.md first.
bash scripts/run.sh eval --metric ip --concept Snoopy \
  --images outputs/images/ip/Snoopy --output outputs/metrics/ip \
  --gpus 0 --num-images 1000
```

The default judge is `Qwen/Qwen3.5-9B`; `--judge-model` accepts a local model path
or another compatible model ID.

Results:

```text
outputs/metrics/ip/qwen35/target_proportion/AC-OPD/Snoopy/responses.csv
outputs/metrics/ip/qwen35/target_proportion/AC-OPD/Snoopy/summary.json
outputs/metrics/ip/results_qwen35/target_proportion_Snoopy.csv
```


