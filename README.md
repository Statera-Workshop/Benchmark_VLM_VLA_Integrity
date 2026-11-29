# Benchmark_VLM_VLA_Integrity

**Tensor tests and convergence of compact VLM / VLA models on an 8 GB GPU - PAI-SG VLM/VLA Wave 1**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). Wave 1 of the VLM / VLA track: every model first passes a tensor test (do the official weights load, run, train and checkpoint correctly on an 8 GB GPU), then a small convergence study on synthetic and minimal public data. Integrity verification and performance are reported separately; the numbers are convergence evidence, not benchmarks.

Repositories: [Policy_Diffusion_DiffusionPolicy](https://github.com/Statera-Workshop/Policy_Diffusion_DiffusionPolicy), [Policy_Chunking_ACT](https://github.com/Statera-Workshop/Policy_Chunking_ACT), [VLM_EncoderDecoder_Florence2](https://github.com/Statera-Workshop/VLM_EncoderDecoder_Florence2), [VLM_Decoder_SmolVLM2](https://github.com/Statera-Workshop/VLM_Decoder_SmolVLM2), [VLM_Decoder_Qwen3_5](https://github.com/Statera-Workshop/VLM_Decoder_Qwen3_5), [Dataset_Synthetic_VLM_VLA](https://github.com/Statera-Workshop/Dataset_Synthetic_VLM_VLA).

## Convergence findings

- **SoC-VQA: every model converges** (3 seeds); ranking at 3,000 steps: Florence-2 Large 0.932 > Florence-2 Base 0.876 > SmolVLM2-500M 0.856 > Qwen3.5-2B 0.855 > SmolVLM2-256M 0.831 > Qwen3.5-0.8B 0.824.
- **Zero-shot ability does not predict the fine-tuned level**: Florence-2 starts near zero (0.025) and ends highest; the models with the best zero-shot score gain the least (Delta column).
- **Relational questions remain the hard part**: non-relational minus relational = 0.084 - 0.168 for all models; *nearest* and *farthest* are the weakest families.
- **PushT: Diffusion Policy converges** (40.0 % success, max coverage 0.87 at 60000 steps, 200 episodes); ACT's loss converges but its success stays near zero.
- **SoC-Reach: the language-free policies stay at or below chance** on the instructed object and cannot follow a swapped instruction; the language-conditioned SmolVLA results are published with the SmolVLA repository.

## Integrity findings

- **LeRobot SmolVLA trains part of its action expert in bf16 without an fp32 master copy.** T5: 33 trainable tensors (the expert's RMSNorm weights, dtype bf16) receive non-zero gradients (norm 5.7e-03 - 4.4e-01) but do not change after an AdamW step: near 1.0 the bf16 spacing (2^-7) is larger than the update, so it rounds away on every step. Keeping an fp32 copy of the trainable non-fp32 parameters (`code/train_lerobot_fp32.py`) makes T5 pass (PASS); all SmolVLA training here uses it.
- **The same happens to any full fine-tune held in bf16**: Florence-2 Base with bf16 weights leaves 92 tensors unchanged (T5). Full fine-tunes here keep fp32 master weights with bf16 autocast.
- **ACT: 3 tensors of the first decoder layer's self-attention get exactly zero gradient** (self_attn.in_proj_weight, out_proj.weight, norm1.weight): the decoder queries start at zero, so that attention's output does not depend on them. T5 classifies them as structural, not as a defect.
- **Training SmolVLA from `lerobot/smolvla_base` keeps the pretrained input declaration** (6-D state, three cameras) in every checkpoint although the run used the dataset's features (2-D state, one camera; `empty_cameras=0`, so the missing cameras are never padded). `lerobot-eval` then refuses the checkpoint; `code/fix_smolvla_ckpt.py` rewrites only the declaration (weights untouched).
- **Offline loss is not a convergence measure for the generative policies.** Diffusion Policy and SmolVLA reach their minimum held-out loss early and rise afterwards while closed-loop success keeps improving.

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Tensor tests

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `act_pusht_v2` | **PASS** | PASS | PASS | INFO | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 0.972 | - | 3 params with exactly zero gradient (structural) |
| `diffusion_pusht_v3` | **PASS** | PASS | PASS | INFO | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 4.931 | - |  |
| `smolvla_base_pusht_v3` | **FAIL** | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | INFO | PASS | - | PASS | PASS | 2.213 | - | 33 lost updates (torch.bfloat16, torch.float32); official LeRobot SmolVLA from lerobot/smolvla_base (finding 1) |
| `smolvla_vlm_pusht_v3` | **FAIL** | PASS | PASS | INFO | PASS | PASS | FAIL | PASS | INFO | PASS | - | PASS | PASS | 1.984 | - | 33 lost updates (torch.bfloat16, torch.float32); official LeRobot SmolVLA, VLM-only init (finding 1) |
| `smolvla_vlm_pusht_fp32n` | **PASS** | PASS | PASS | INFO | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 2.748 | - | same test with an fp32 master copy of 129 bf16 trainable params |
| `florence2_base_v2` | **FAIL** | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS | - | PASS | 4.682 | 0.0 | full fine-tune with bf16 weights - kept as evidence: T5 leaves tensors unchanged (finding 2); v4 = fp32 master |
| `florence2_base_v4` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 6.682 | 0.0 |  |
| `florence2_large_v5` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 2.312 | 0.057 |  |
| `smolvlm2_256m_v3` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 4.792 | 0.329 |  |
| `smolvlm2_500m_v2` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 1.498 | 0.514 |  |
| `qwen35_08b_v3` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 2.647 | 0.543 |  |
| `qwen35_2b_v3` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 4.756 | 0.671 |  |

## SoC-VQA convergence (mean of seeds; range in brackets)

| Model | Fine-tuning | Seeds | Zero-shot (step 0) | Exact match, 1,000 steps | Exact match, 3,000 steps (range) | Relational | Non-relational | Delta (3,000 - zero-shot) | Peak on the 280-question curve (step) | Drop after peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Florence-2 Base | full, fp32 master + bf16 autocast | 3 | 0.007 | 0.756 (0.048) | 0.876 (0.003) | 0.799 | 0.934 | +0.869 | 0.906 (2300) | 0.020 |
| Florence-2 Large | LoRA r=16 (language model), base bf16 | 3 | 0.025 | 0.868 (0.061) | 0.932 (0.024) | 0.884 | 0.968 | +0.907 | 0.942 (1900) | 0.017 |
| SmolVLM2-256M | full, fp32 master + bf16 autocast | 3 | 0.329 | 0.752 (0.043) | 0.831 (0.012) | 0.735 | 0.902 | +0.502 | 0.849 (2433) | 0.019 |
| SmolVLM2-500M | LoRA r=16 (language model), base bf16 | 3 | 0.511 | 0.795 (0.027) | 0.856 (0.007) | 0.760 | 0.928 | +0.345 | 0.875 (2667) | 0.014 |
| Qwen3.5-0.8B | LoRA r=16 (language model), base bf16 | 3 | 0.568 | 0.789 (0.052) | 0.824 (0.063) | 0.744 | 0.884 | +0.256 | 0.856 (2133) | 0.039 |
| Qwen3.5-2B | LoRA r=16 (language model), base bf16 | 3 | 0.693 | 0.798 (0.088) | 0.855 (0.019) | 0.764 | 0.922 | +0.162 | 0.888 (2500) | 0.031 |

Per question family at 3,000 steps:

| Model | count | exist | color | shape | leftright | nearest | farthest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Florence-2 Base | 0.870 | 0.998 | 0.937 | 0.930 | 0.947 | 0.718 | 0.733 |
| Florence-2 Large | 0.948 | 1.000 | 0.948 | 0.973 | 0.973 | 0.833 | 0.845 |
| SmolVLM2-256M | 0.750 | 0.995 | 0.937 | 0.928 | 0.910 | 0.567 | 0.728 |
| SmolVLM2-500M | 0.855 | 0.998 | 0.913 | 0.943 | 0.903 | 0.648 | 0.728 |
| Qwen3.5-0.8B | 0.688 | 0.995 | 0.933 | 0.918 | 0.923 | 0.622 | 0.687 |
| Qwen3.5-2B | 0.813 | 1.000 | 0.935 | 0.942 | 0.930 | 0.645 | 0.717 |

## PushT (mean of seeds; range in brackets)

| Run | Budget (steps) | Seeds | Final success, % (range) | Episodes | Final max coverage | Best success on the 50-episode curve, % (step) | Held-out loss: min (step) -> final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pusht_act` | 20000 | 2 | 0.0% (0.0) | 50 | 0.383 (0.006) | 1.0 (6000) | 0.427 (14000) -> 0.437 |
| `pusht_act` (n8) | 20000 | 2 | 1.0% (2.0) | 50 | 0.402 (0.010) | 6.0 (16000) | 0.427 (14000) -> 0.437 |
| `pusht_diffusion` | 20000 | 2 | 36.0% (4.0) | 50 | 0.874 (0.029) | 36.0 (20000) | 0.042 (3500) -> 0.142 |
| `pusht_diffusion_60k` | 60000 | 2 | 40.0% (5.0) | 200 | 0.873 (0.018) | 46.0 (57500) | 0.043 (4500) -> 0.257 |

## SoC-Reach language grounding

| Run | Execution | Seeds | Success, own instruction (range) | Follow, swapped instruction (range) | Habit, swapped (range) | Best follow (step) |
| --- | --- | --- | --- | --- | --- | --- |
| `socreach_act` | checkpoint value | 2 | 0.098 (0.005) | 0.092 (0.035) | 0.098 (0.005) | 0.128 (11000) |
| `socreach_diffusion` | checkpoint value | 2 | 0.072 (0.035) | 0.055 (0.000) | 0.070 (0.020) | 0.073 (4000) |

**SoC-VQA** (generated, `code/synthworld.py`): 384 x 384 Level-1 scenes, 7 question families with exact answers (count, exist, color, shape - non-relational; left/right, nearest, farthest - relational), one-word answers, exact match after lower-casing. Train: 10,000 scenes x 7 questions sampled on the fly; test: 200 unseen scenes x 7 = 1,400 questions (the first 280 every 100 steps, all 1,400 at the budgets). Training: `code/train_vqa.py`, effective batch 8, AdamW (wd 0), 100 warm-up steps then constant LR (LoRA 2e-4, full 2e-5), grad-norm clip 1.0, 3,000 steps; the 1,000-step budget is the checkpoint of the same run. Generation stops at the end-of-turn token used in training.

**PushT** (`lerobot/pusht`, MIT): 206 episodes / 25,650 frames, 96 x 96 image + 2-D state, 2-D target-position action, one instruction; last 10 % of episodes held out for the offline loss (`--dataset.eval_split=0.1`). Closed loop: `lerobot-eval` in `gym-pusht` on every saved checkpoint, env seeds from 100000 (disjoint from training), 50 episodes on the curve and 200 episodes at the published checkpoints; success = target coverage >= 95 %, *max coverage* = mean of the per-episode maximum coverage.

**SoC-Reach** (generated, `code/socreach.py`): Level-1 synthetic scene with six unique (shape, colour) primitives, an agent ring and an instruction naming one object (*move to the red T-shape*); 2,000 expert episodes / 24,947 frames (seeds 777000+). Closed loop on 200 unseen scenes (seeds 990000+): *success* = reach the instructed object; with the instruction swapped to another object of the same scene, *follow* = reach the newly named object and *habit* = reach the original target. A policy that ignores language cannot follow above chance; the expert oracle gives success = follow = 1.000 (evaluation gate).

Pending: SmolVLA (fp32 master) long-budget runs - published when they finish.

## Licence

Code and documentation: Apache-2.0 (`LICENSE`, `NOTICE`). Third-party licences: THIRD_PARTY.md, licenses/.

## Run

```bash
bash code/setup_env.sh
cp <queue file> ~/VLA_Wave1/queue/jobs.txt && HARD_STOP="<date time>" bash code/vq.sh
python code/summarize.py
```
