# Xiaozhuang 35B · DPO224 character dialogue

[Hugging Face](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA) · [Download DPO224 · PEFT](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/resolve/b46ae88d7cb19e6531f7e7500649209b7f79c64c/adapter_model.safetensors) · [GGUF LoRA](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/resolve/b46ae88d7cb19e6531f7e7500649209b7f79c64c/xz224-r64-f16.gguf) · [Release files · dpo224](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/tree/dpo224)

[中文](README.md) · [Training traces](training.csv) · [Matched sampling](sampling.csv) · [Checksums](WEIGHTS.sha256) · [Original training code](https://github.com/2485384996-bit/xiaozhuang-35b/tree/a5b2da5b76589e95515ab7d16660b7c319fbaecf/dpo224)

**Is someone open to discussing a plan, or have they already agreed to it?** The training asks the model to read memory, scene, the other speaker's turn and a short analysis. It writes a character note, then chooses what to say aloud. The aim is to answer the actual request, respect known facts and keep the character's voice. Only the spoken section belongs in the chat interface. Retrieval and scene analysis happen upstream.

DPO224 taught the 14.51B PureKD model. On 4,000 single-turn prompts, **19,934 of 20,000 samples** had two nonempty sections and a normal stop. That is 99.67% strict format compliance. Assess content separately, especially where a possibility could be mistaken for a commitment.

## Get the adapter

| File | Bytes | Use |
|---|---:|---|
| [PEFT safetensors](https://media.githubusercontent.com/media/2485384996-bit/xiaozhuang-35b/a5b2da5b76589e95515ab7d16660b7c319fbaecf/dpo224/round1/adapter/adapter_model.safetensors) | 228,101,568 | Pair with this [adapter_config.json](adapter_config.json) |
| [FP16 GGUF LoRA](https://media.githubusercontent.com/media/2485384996-bit/xiaozhuang-35b/a5b2da5b76589e95515ab7d16660b7c319fbaecf/local/outputs/MoE3/DPO224/xz224-r64-f16.gguf) | 114,050,752 | Scale 1.0 with the [Windows runtime](https://github.com/2485384996-bit/xiaozhuang-35b/tree/a5b2da5b76589e95515ab7d16660b7c319fbaecf/local) |

Choose one format and the text backbone of [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422). Do not stack earlier adapters or attach this one to the distilled 14.51B model. PEFT has 130 F32 matrix pairs and 57,016,320 parameters at rank 64 and α 128. Linear-attention targets are `in_proj_qkv`, `in_proj_z` and `out_proj`, with q/k/v/o in full attention. Expert weights stay fixed during LoRA training. The new config replaces a training-machine path with the public base ID. Weight bytes are unchanged.

Place `adapter_model.safetensors` beside [dialogue.py](dialogue.py). The first two commands use Python 3.10+ alone. Generation requires room for the BF16 model and downloads it on first use unless you specify a local path with `--base`.

```bash
python dialogue.py --check-only
python recompute.py
python -m pip install torch transformers==5.24.0 peft==0.22.0 accelerate==1.16.0
python dialogue.py --case 1
```

The script tokenizes only the body of [three new scenes](examples.json). It adds [fixed IDs](prompt.json), checks the input hash and generates greedily for up to 256 new tokens. It rejects incomplete replies, duplicate headings and missing stops. This release audit verified input IDs, weight hashes, tensor names and shapes. We did not reload the full 35B for a fresh generation run.

## Do the PEFT and GGUF files contain the same adapter?

Both formats encode 130 LoRA pairs with rank 64 and α = 128. We checked all **57,016,320 coefficients**. Casting 170 of the 260 factors from F32 to F16 reproduced their GGUF bytes directly. The other 90 required three layout changes in each of the 30 linear-attention layers.

- For the QKV B factor, keep Q and K in place and reorder only the V rows.
- Reorder the rows of the gate B factor and the columns of the output A factor.
- In all three cases, the 32 heads have 128 channels each. Pack the even-numbered heads first, followed by the odd ones, with IDs starting at zero. To reproduce the order, split the head axis into 16 × 2 and swap these two axes.

After reordering, all 260 F16 payloads matched the released GGUF byte for byte. Across the concatenated factors, the L2 norm of the rounding error divided by the original F32 norm was **0.0210%**. The maximum absolute error was 7.6294 × 10⁻⁶. These numbers measure factor rounding. Generated text also depends on base precision, backend and sampling.

Put both files beside the [checker](check_lora_layout.py) and use Python 3.10+ with NumPy. The script verifies both file digests and compares every matrix without loading a base model.

```bash
python check_lora_layout.py adapter_model.safetensors xz224-r64-f16.gguf
```

## From demonstrations to preferences

The supervised pool contained 4,708 demonstrations, with 4,567 for training and 141 for validation at rank 64. Ranks 16, 32 and 64 were explored. Preference training used rank 64. The first three runs started separately from that checkpoint. Later runs continued along 170 → 184 → 187 → 224. These are experiment IDs. Data overlap across runs.

| DPO run | Start | Pairs | Updates | Peak allocated GiB | Update seconds |
|---|---|---:|---:|---:|---:|
| 132 | SFT R64 | 3,949 | 247 | 68.73 | 909.03 |
| 148 | SFT R64 | 3,556 | 223 | 68.16 | 864.12 |
| 170 | SFT R64 | 5,000 | 313 | 68.85 | 1,270.36 |
| 184 | 170 | 5,074 | 318 | 68.27 | 1,053.69 |
| 187 | 184 | 1,732 | 109 | 67.63 | 633.87 |
| 224 | 187 | 1,255 | 79 | 67.00 | 432.93 |

Run 224 covers 1,110 distinct inputs. A frozen copy of 187 supplies reference scores. For each candidate, take the policy's summed log probability minus the reference score. Subtract the rejected candidate's result from the preferred candidate's. Optimize `−log σ(0.1 × difference)` with AdamW, peak learning rate 2×10⁻⁶, gradient norm cap 1, four pairs per microbatch and up to 16 per update over one epoch. Mean training loss over the first and last ten steps was 0.68972 and 0.66762. Timings exclude preparation, reference scoring, sampling and transfers. Training wins are minibatch statistics.

## How replies changed

Run 225 used vLLM with temperature 0.8, top-p 0.95 and a maximum of 1,024 new tokens. Each version answered each prompt five times with different seeds across versions. Length includes punctuation. Length and question-mark rates use strict passes only.

| Panel | Prompts | Format exceptions 187 → 224 | Mean spoken characters | With a question mark |
|---|---:|---:|---:|---:|
| Matched | 2,778 | 18 → 11 | 16.38 → 18.41 | 20.36% → 22.55% |
| In 224 | 954 | 6 → 3 | 17.72 → 19.76 | 20.30% → 22.51% |
| Outside 224 | 1,824 | 12 → 8 | 15.67 → 17.70 | 20.39% → 22.57% |
| No exact match in either training stage | 1,122 | 4 → 2 | 14.88 → 16.81 | 21.35% → 23.84% |

The last row is a subset. Five answers share a prompt and distinct prompts can share a source. The new adapter asks questions more often and says about two extra characters. Whether this helps depends on context. The 4,000-prompt check included 1,549 SFT matches, 1,041 DPO-only matches and 1,410 with neither exact match. One of the 66 exceptions reached the length limit. All 120 turns across 11 dialogues terminated normally, though prewritten partner turns could drift from actual replies. Multiple requests still lead to omissions. These observations do not establish an overall win rate.

## An 8 GB deployment experiment

On Windows with an RTX 5060 Laptop 8 GB, the FP16 adapter was paired with an experimental Q3_K_S requantized from Q4_K_M. Of 10,240 routed expert slots, 3,759 were on GPU, 849 in RAM and 5,632 initially on SSD. The resident 45% covered 95.57% of expert calls on four short prompts. Aggregate generation reached 21.12 tokens/s. Combined peak working sets were 1,313 MiB and whole-card peak was 6,499 MiB. Three-layer prefetch showed no consistent speed gain. The original repository points to a different downloadable Q3_K_S. This small experiment cannot be compared directly with the 200-prompt 14.51B study.

[Recompute](recompute.py) checks 1,289 logged steps and derives differences from aggregate sampling records. The original text and complete preference set are excluded. Full training and judging cannot be reconstructed. The [base license](BASE_LICENSE.txt) is Apache-2.0. The original release specifies no separate open license for the adapter. Zhuang Fangyi and Arknights: Endfield belong to Hypergryph and their respective rights holders. This independent study is unaffiliated with the game and base-model publishers.
