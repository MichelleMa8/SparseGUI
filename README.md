<div align="center">

<img src="assets/logo.svg" width="72" alt="SparseGUI logo">

# SparseGUI

**Accelerating Long-Horizon GUI Agents with Learned Sparse Attention**

[![arXiv](https://img.shields.io/badge/arXiv-2612.02762-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.02762)
[![Indexer](https://img.shields.io/badge/%F0%9F%A4%97%20Indexer-M--Ma%2FSparseGUI--Indexer-yellow)](https://huggingface.co/M-Ma/SparseGUI-Indexer)
[![Benchmark](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-M--Ma%2FGUI--LongDep-yellow)](https://huggingface.co/datasets/M-Ma/GUI-LongDep)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

[**Paper**](https://arxiv.org/abs/2612.02762) ·
[**Installation**](#installation) ·
[**Part 1: Training**](#part-1-training-the-indexer) ·
[**Part 2: Accelerated Inference**](#part-2-accelerated-inference-with-the-indexer) ·
[**Evaluation**](#evaluation-on-gui-longdep) ·
[**Citation**](#citation)

</div>

---

This repository has two parts:

- **[Part 1: Training the Indexer](#part-1-training-the-indexer)**: train an Indexer from scratch on ProCUA-SFT.
- **[Part 2: Accelerated inference](#part-2-accelerated-inference-with-the-indexer)**: run EvoCUA with sparse
  decoding (and optional KV offload) using an Indexer checkpoint.

To use our trained checkpoint, [install](#installation) and go straight to Part 2. It is
downloaded automatically from [`M-Ma/SparseGUI-Indexer`](https://huggingface.co/M-Ma/SparseGUI-Indexer).
To train your own Indexer, start with Part 1.

## Installation

Requires Python 3.12 and an NVIDIA GPU with a CUDA 13 driver.

```bash
conda create -n sparsegui python=3.12 -y && conda activate sparsegui
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1+cu130 torchvision==0.24.1+cu130
pip install -r requirements.txt
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3%2Bcu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install -e .
```

The backbone is [EvoCUA-8B-20260105](https://huggingface.co/meituan/EvoCUA-8B-20260105). Every
script accepts `--model` as a Hugging Face id or a local directory.

## Part 1: Training the Indexer

### 1.1 Download ProCUA-SFT

[ProCUA-SFT](https://huggingface.co/datasets/nvidia/ProCUA-SFT) (CC BY 4.0) is stored as
`tar.zst` shards. We train on a subset of the shards, and you do not need the full dataset.
Choose which shards to download with `--include`:

```bash
hf download nvidia/ProCUA-SFT --repo-type dataset --local-dir /path/to/ProCUA-SFT \
    --include "shards/procua_sft_0000?.tar.zst"          # a subset of the shards

cd /path/to/ProCUA-SFT
for f in shards/*.tar.zst; do tar --zstd -xf "$f"; done     # needs zstd
```

After extraction the folder contains one directory per trajectory, holding `trajectory.json`
and its screenshots:

```
/path/to/ProCUA-SFT/part_{1,2,3,4}/<run>/<trajectory>/{trajectory.json, *.png}
```

### 1.2 Convert to the EvoCUA format and sample training steps

```bash
python scripts/build_train_data.py --procua-dir /path/to/ProCUA-SFT \
    --output-dir data/procua --workers 32
```

The script converts the ProCUA actions into EvoCUA replies (`computer_use` tool calls), splits
the trajectories into train / val / test, and samples the training and evaluation steps. It
writes `trajectories.jsonl`, `samples.jsonl` and `summary.json` to `data/procua/`.

### 1.3 (Optional) Calibrate the resident set

`configs/resident_evocua_8b.json` already holds the result for EvoCUA-8B. Run this only for a
new backbone:

```bash
python scripts/calibrate_resident.py --collect 300 --data-dir data/procua \
    --image-root /path/to/ProCUA-SFT --output-dir outputs/resident \
    --out outputs/resident/resident.json
```

### 1.4 Train

The hyperparameters are in `configs/train_indexer.yaml`.

```bash
torchrun --standalone --nproc_per_node 8 scripts/train_indexer.py \
    --config configs/train_indexer.yaml --data-dir data/procua \
    --image-root /path/to/ProCUA-SFT --output-dir runs/indexer
```

The weights are written to `runs/indexer/indexer.pt`. An interrupted run resumes from
`ckpt_last.pt`. For a single-GPU smoke test, add `--trajs <id1> <id2> --val-trajs 0`. Pass
`--indexer runs/indexer/indexer.pt` to any command in Part 2 to use your own checkpoint instead
of the released one.

## Part 2: Accelerated inference with the Indexer

All commands below load our checkpoint
[`M-Ma/SparseGUI-Indexer`](https://huggingface.co/M-Ma/SparseGUI-Indexer) by default. Use
`--indexer` to load another one: a Hub id, a local folder or a `.pt` file from Part 1. To
download the checkpoint ahead of time:

```bash
hf download M-Ma/SparseGUI-Indexer --include "evocua-8b-20260105/*" --local-dir checkpoints/SparseGUI-Indexer
# then: --indexer checkpoints/SparseGUI-Indexer/evocua-8b-20260105
```

### 2.1 Quick start

Decode the next action of one agent step, densely and with the Indexer:

```bash
# a step of the GUI-LongDep benchmark (downloads M-Ma/GUI-LongDep on first use)
python examples/sparse_decode.py --sample lr-0000

# your own screenshots and previous replies
python examples/sparse_decode.py \
    --instruction "Open the settings and turn on dark mode." \
    --screenshots step0.png step1.png step2.png --replies replies.json
```

### 2.2 Serving

An OpenAI-compatible server with sparse decoding and a per-session prefix cache:

```bash
bash scripts/serve.sh                                   # sparse decoding, port 8000
INDEXER=runs/indexer/indexer.pt bash scripts/serve.sh   # your own checkpoint
ATTN=dense bash scripts/serve.sh                        # dense reference
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
resp = client.chat.completions.create(
    model="EvoCUA-8B-20260105", messages=messages, max_tokens=2048, temperature=0,
    extra_body={"session_id": "episode-42"})          # same id for every step of an episode
print(resp.choices[0].message.content)
```

All options are listed in `configs/serve.yaml` (`python -m sparsegui.serving.server --config configs/serve.yaml`).

### 2.3 KV offload

`--kv-offload` keeps the KV cache in host memory and fetches only the rows the Indexer
selects. It works with sparse decoding only.

```bash
bash scripts/serve.sh --kv-offload
bash scripts/serve.sh --kv-offload --offload-cand 16384 --offload-ws-rows 8192
```

In Python, pass `Engine(..., offload=True)`.

## Evaluation on GUI-LongDep

`scripts/eval_step.py` downloads [GUI-LongDep](https://huggingface.co/datasets/M-Ma/GUI-LongDep),
decodes every sample densely and with the Indexer, and scores the replies with the benchmark's
`score.py`.

```bash
python scripts/eval_step.py run --output-dir outputs/gui_longdep            # released Indexer
python scripts/eval_step.py run --indexer runs/indexer/indexer.pt --output-dir outputs/mine
python scripts/eval_step.py report outputs/gui_longdep
```

`strict` is the benchmark accuracy. Add `--shard i/n` to split the run across GPUs, and
`--kv-offload --modes sparse` to evaluate with offload.

Other tools:

```bash
# Indexer recall / coverage against the dense teacher on the ProCUA-SFT val / test steps
torchrun --standalone --nproc_per_node 8 scripts/eval_indexer.py \
    --data-dir data/procua --image-root /path/to/ProCUA-SFT --sets val test \
    --output-dir outputs/eval_indexer

# step accuracy on the ProCUA-SFT test split
python scripts/eval_step.py run --dataset procua --samples data/procua/samples.jsonl --set test \
    --trajectories data/procua/trajectories.jsonl --image-root /path/to/ProCUA-SFT \
    --output-dir outputs/procua_step

# per-step latency of one long trajectory, dense vs sparse
python scripts/bench_latency.py --trajectories data/procua/trajectories.jsonl \
    --traj-id <id> --image-root /path/to/ProCUA-SFT --output-dir outputs/latency
```

## Acknowledgements

The agent prompt and reply parser follow the official [EvoCUA agent](https://github.com/meituan/EvoCUA)
(Apache-2.0). The Indexer is trained on [ProCUA-SFT](https://huggingface.co/datasets/nvidia/ProCUA-SFT)
(CC BY 4.0). GUI-LongDep is built from ProCUA-SFT and [AgentNet](https://huggingface.co/datasets/xlangai/AgentNet) (MIT).

## Citation

```bibtex
@misc{sparsegui2026,
  title         = {SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention},
  year          = {2026},
  eprint        = {2612.02762},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.02762}
}
```

## License

The code is released under the [Apache-2.0 License](LICENSE). The Indexer weights are Apache-2.0.
GUI-LongDep is CC BY 4.0; see its dataset card.
