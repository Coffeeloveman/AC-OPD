# Qwen judge setup

Use [Qwen-judge.yml](Qwen-judge.yml) for the Qwen3.5 IP-concept judge.
Its environment name is `Qwen-judge`. Run the commands below from the **AC-OPD repository
root**.

## Install

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  conda env create --name Qwen-judge -f evaluation/Qwen-judge.yml
conda activate Qwen-judge
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
```

