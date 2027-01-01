# 小庄 35B · 角色对话 DPO224

[Hugging Face](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA) · [下载 DPO224 · PEFT](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/resolve/b46ae88d7cb19e6531f7e7500649209b7f79c64c/adapter_model.safetensors) · [GGUF LoRA](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/resolve/b46ae88d7cb19e6531f7e7500649209b7f79c64c/xz224-r64-f16.gguf) · [版本文件 · dpo224](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/tree/dpo224)

[English](README.en.md) · [训练步骤](training.csv) · [同题采样](sampling.csv) · [校验清单](WEIGHTS.sha256) · [原训练代码](https://github.com/2485384996-bit/xiaozhuang-35b/tree/a5b2da5b76589e95515ab7d16660b7c319fbaecf/dpo224)

**同一句“可以”，什么时候只是愿意讨论，什么时候已经答应？** 这套训练让模型先根据记忆、场景、对方发言和简短分析写出角色的心理，再决定说出口的话。训练目标包括接住来话、尊重已知事实、保留角色口吻。只将“发言”交给聊天界面。上游负责检索和分析。

DPO224 是小庄 14.51B PureKD 的教师。它在 4,000 道单轮题的 20,000 次采样中，有 **19,934 次**给出了两个非空栏目并正常结束。严格格式通过率为 99.67%。内容质量另需判读，尤其要检查模型会不会把可能性当成承诺。

## 下载和加载

| 文件 | 字节 | 用法 |
|---|---:|---|
| [PEFT safetensors](https://media.githubusercontent.com/media/2485384996-bit/xiaozhuang-35b/a5b2da5b76589e95515ab7d16660b7c319fbaecf/dpo224/round1/adapter/adapter_model.safetensors) | 228,101,568 | 配合本目录的 [adapter_config.json](adapter_config.json) 使用 |
| [FP16 GGUF LoRA](https://media.githubusercontent.com/media/2485384996-bit/xiaozhuang-35b/a5b2da5b76589e95515ab7d16660b7c319fbaecf/local/outputs/MoE3/DPO224/xz224-r64-f16.gguf) | 114,050,752 | 倍率 1.0，参见 [Windows 本机方案](https://github.com/2485384996-bit/xiaozhuang-35b/tree/a5b2da5b76589e95515ab7d16660b7c319fbaecf/local) |

选择一种格式，配 [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422) 的文本主干使用。不要叠加旧 LoRA，也不要再挂到已蒸馏的 14.51B 上。PEFT 版本含 130 对 F32 矩阵、57,016,320 个参数，秩 64，α 128。线性注意力改 `in_proj_qkv`、`in_proj_z`、`out_proj`，全注意力改 q/k/v/o。专家权重不参与这一阶段的 LoRA 更新。配套配置将训练机底座路径改为公开模型 ID，原权重保持逐字节一致。

将 `adapter_model.safetensors` 放在 [dialogue.py](dialogue.py) 旁。前两条命令只需 Python 3.10+。后两条需要足够资源加载 BF16 底座，首次运行会下载底座，可加 `--base` 指定本地目录。

```bash
python dialogue.py --check-only
python recompute.py
python -m pip install torch transformers==5.24.0 peft==0.22.0 accelerate==1.16.0
python dialogue.py --case 1
```

脚本只给[新写的三个场景](examples.json)正文分词，按[训练模板](prompt.json)拼接固定词元，核对摘要，贪心生成至多 256 个词元。栏目不全、标题重复或没有结束标记时停止。示例校验覆盖模板词元、权重摘要、矩阵名与形状，本次没有重新加载全量 35B 生成。

## 从示范到偏好

监督微调输入 4,708 条，R64 使用 4,567 条训练、141 条验证。比较 R16、R32、R64 后沿用 R64。前三轮偏好实验从相同起点分别训练，后续沿 170 → 184 → 187 → 224 继续。编号表示项目批次，各轮数据有重叠。

| DPO 批次 | 起点 | 偏好对 | 更新步数 | 峰值分配 GiB | 更新耗时秒 |
|---|---|---:|---:|---:|---:|
| 132 | SFT R64 | 3,949 | 247 | 68.73 | 909.03 |
| 148 | SFT R64 | 3,556 | 223 | 68.16 | 864.12 |
| 170 | SFT R64 | 5,000 | 313 | 68.85 | 1,270.36 |
| 184 | 170 | 5,074 | 318 | 68.27 | 1,053.69 |
| 187 | 184 | 1,732 | 109 | 67.63 | 633.87 |
| 224 | 187 | 1,255 | 79 | 67.00 | 432.93 |

224 轮有 1,110 个不同输入。用冻结的 187 给同一对候选计算参考分，分别求策略与参考对每个续写的对数概率和之差，偏好项再减去拒绝项。损失为 `−log σ(0.1 × 差值)`。AdamW，峰值学习率 2×10⁻⁶，梯度范数上限 1，微批 4 对，每次更新至多 16 对，训练一轮。首末十步平均训练损失 0.68972 → 0.66762。表中计时来自更新循环，未计准备、参考分、采样和传输。训练批次胜率无法代替盲评。

## 同一批问题，回答怎么变了

第 225 批用 vLLM，温度 0.8，top-p 0.95，最多 1,024 个新词元。两个版本各答 5 次，随机种子不同。发言长度含标点，长度和问号占比只统计严格通过的回答。

| 范围 | 题数 | 格式异常 187 → 224 | 平均发言字数 | 含问号占比 |
|---|---:|---:|---:|---:|
| 全部同题 | 2,778 | 18 → 11 | 16.38 → 18.41 | 20.36% → 22.55% |
| 224 用过 | 954 | 6 → 3 | 17.72 → 19.76 | 20.30% → 22.51% |
| 224 未用 | 1,824 | 12 → 8 | 15.67 → 17.70 | 20.39% → 22.57% |
| 两类训练均无相同原题 | 1,122 | 4 → 2 | 14.88 → 16.81 | 21.35% → 23.84% |

末行是子集，不能重复相加。五次回答共享同一题，正文不同也可能同源。新版更常追问，平均多写两字。是否合宜要看语境。另一次 4,000 题检查含 1,549 道 SFT 见题、1,041 道仅 DPO 命中题和 1,410 道正文均未命中题。66 次格式异常中 1 次触及长度上限。11 段连续对话共 120 轮均正常结束，预写来话有时与实际生成不衔接。多条件问题仍可能漏答。以上数据支持行为分析，无法推断普遍胜率。

## 在 8 GB 显存上试过什么

Windows、RTX 5060 Laptop 8 GB，DPO224 FP16 LoRA 配实验用 Q4_K_M 再量化的 Q3_K_S。10,240 个路由专家位置中，3,759 个在显存、849 个在内存、5,632 个初始在 SSD。45% 常驻覆盖四道短题 95.57% 的调用。合计 21.12 token/s，两进程工作集峰值合计 1,313 MiB，整卡峰值 6,499 MiB。提前读取三层没有稳定提速。原仓库另指向一个可下载的 Q3_K_S，文件与测速版不同。这个小样本无法与 14.51B 的 200 题直接比较。

[复算脚本](recompute.py)核对 1,289 步训练记录，并从汇总表计算差值。历史文本与完整偏好集不随附，不能重建全部训练与判读。底座遵循 [Apache-2.0](BASE_LICENSE.txt)。原发布未另行授予适配器开放许可。庄方宜出自《明日方舟：终末地》，权利归鹰角网络及相关权利人。项目与原作及底座方无隶属关系。
