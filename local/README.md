# 我怎么在 8 GB 显卡上跑小庄

我用的是 Windows 和 RTX 5060 Laptop 8 GB。基座是 Qwen3.5-35B-A3B-Base，实测用 Q4_K_M 再量化的 Q3_K_S，搭配这里的 DPO224 FP16 GGUF LoRA，倍率 1.0。2026 年 12 月 22 日的原机记录见 [容量与速度 CSV](outputs/MoE3/DPO224/elastic/capacity.csv)。

## 我把哪些东西留在了硬盘上

基座文件完整放在 SSD 上。40 层各有 256 个路由专家，共 10,240 个。每生成一个 token，每层实际只选 8 个。先用[按段去重的专家排名](outputs/MoE3/DPO224/stats/专家排序.csv)挑一批常用权重，显存放最常用的一批，物理内存再接一批。两边都没有命中才按需从 SSD 读出对应的 gate、up、down 权重块。路由器依旧可以选全部专家。

这次自动档把 3,759 个放进显存，849 个放进内存。其余 5,632 个初始留盘。只常驻 45%，在四题生成阶段却覆盖了 95.57% 的专家调用。每步仍要读约 18.28 MiB 净载荷，所以我建议用本机 SSD。额外提前读三层的实验没有稳定提速，日常默认关闭。显存池在启动时确定，内存池随系统压力按组收缩，余量恢复后逐步补回。

## 速度与等待

|配置|生成 token/s|双进程工作集峰值 MiB|整卡峰值 MiB|
|---|---:|---:|---:|
|自动 45%|21.12|1,313|6,499|
|固定 50%|21.93|2,036|6,451|
|固定 57.5%|22.97|3,044|6,451|

自动档四题分别为 **19.43、25.22、23.55、18.97 token/s**，按总生成步数除以总生成耗时得 21.12。引擎启动 2.12 秒。首题含装池等 8.53 秒才出首 token，后三题平均等 3.04 秒。四题合计 25.97 秒，含输入处理，不含启动。短题样本有限，长上下文或并发负载可能慢很多。

**5 GB 是启动器和引擎的物理工作集峰值之和的保护线**，约每 150 毫秒采样。机器还要留出操作系统、文件缓存和提交空间。实测启动前可用物理内存 6,387 MiB，提交余量 9,097 MiB。引擎提交量峰值可达 8,122 MiB。保留 Windows 分页文件。监控无法保证瞬时绝不超限。

## Windows 环境

这是实验引擎的源码和启动方法。标准 llama.cpp 没有这套弹性缓存。公开版移除了本机私有题库依赖，仅支持 DPO224 弹性路径。已检查 Python 入口和资源策略，尚未在干净机器上复跑整套编译与推理。

1. 安装 NVIDIA 驱动、64 位 Python 3.11 或 3.12、Git LFS、VS 2022 C++ 桌面开发组件和 Windows SDK。原机 MSVC 14.44.35207，SDK 10.0.26100。以下命令从仓库根目录在 PowerShell 执行。
2. 将 [llama.cpp b13368 Windows CUDA x64 与配套 CUDA 运行库](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) 解压到 `local/outputs/llama-b13368/`。该目录直属文件应含 llama-server.exe、llama.dll、ggml 系列 DLL 和所需运行库。
3. 从 [Base GGUF 文件库](https://huggingface.co/mradermacher/Qwen3.5-35B-A3B-Base-GGUF/tree/2ca4be8f6bb987ed7c620e29c8816d1e98900d6e) 获取匹配的 Q3_K_S 文件，放到 `local/models/Qwen3.5-35B-A3B-Base.Q3_K_S.gguf`。以 SHA-256 `e2cda8a09343179a6a014eecfe1c1290a565f3849fdafdf54661cfeb5490f01b` 为准。可用环境变量 XZ_MODEL_DIR 指向其他目录。该发布版与原测速所用再量化文件不同。启动器只接受两种已核验布局，不建议绕过校验。

```powershell
git lfs pull --include="local/outputs/MoE3/DPO224/xz224-r64-f16.gguf"
python -m venv local/.venv
$py = ".\local\.venv\Scripts\python.exe"
& $py -m pip install numpy psutil
New-Item -ItemType Directory -Force local/work
Invoke-WebRequest https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13368.zip -OutFile local/work/llama-src.zip
$d = "local/outputs/MoE3/DPO224"
& $py -B "$d/elastic/test_policy.py"
& $py -B "$d/elastic/build.py" --sdk "C:\Program Files (x86)\Windows Kits\10"
& $py -B -X utf8 "$d/run224.py" --elastic --release --message - --tokens 128
```

若编译器位置不同，给 build.py 加 `--vc` 指向含 bin/Hostx64/x64/cl.exe 的 MSVC 版本目录。构建器检查源码摘要，在独立 engine 目录生成修改版 llama.dll。不要把原版和修改版 DLL 混放。

### 复用专家池

用 `--lines questions.txt` 替代 `--message -`，每行一条独立消息，UTF-8 编码。这样能复用已装入的专家。连续聊天还需自己传入记忆和上文，可用 `--history`、`--scene` 和 `--analysis`。内存紧张可加 `--slots 4096`，余量较大可试 `--slots 5120`。仅在持有原机再量化文件时去掉 `--release`，文件名为 `Qwen3.5-35B-A3B-Base.Q3_K_S.from-Q4-LAB.gguf`，SHA-256 为 `28d3e44d1504b29027121a357d54f435ffe40c86efb8d0df5bb23eb5f80b688c`。
