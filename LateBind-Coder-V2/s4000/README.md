# LateBind-Coder V2 · S4000 实验归档

[10 页实验报告](LateBind-Coder-V2-Report.pdf) · [交互式逐题查看](LateBind-Coder-V2-Explorer.html) · [原始运行结果](results.zip) · [盲测与复现包](LateBind-Coder-V2-Audit.zip) · [权重清单](weights/manifest.json)

2026-12-21，单张 MTT S4000，FP32。每个模型 7,137,920 个参数，使用相同批次，种子 2702，各训练 50,000,613 个非填充 token。下载 HTML 后在浏览器本地打开，可筛选 1,932 组代码记录。GitHub 文件视图仅展示源码。

## 实验结论

| 项目 | LateBind | Transformer |
| --- | ---: | ---: |
| 受控组合原题 | 202 / 204 | 203 / 204 |
| 原包同义改写 | 154 / 204 | 128 / 204 |
| 另一套改写及额外用例 | 155 / 204 | 140 / 204 |
| MBPP 短题子集 | 3 / 126 | 3 / 126 |
| 独立新题，每题 32 个用例 | 6 / 96 | 7 / 96 |
| 单请求解码，token/s | 454.32 | 378.55 |
| 128 路全批解码，token/s | 26,008.95 | 21,295.73 |
| 128 路请求/s | 885.78 | 746.23 |
| 128 路 P95，ms | 121.64 | 143.56 |
| 每会话逻辑缓存，KiB | 335 | 925 |

解码测速使用 26 token 提示和 48 步固定解码。请求测试用单进程同时到达的短任务，生成至结束标记。逻辑缓存按张量计算，不代表整卡显存。两套改写复用已有题目，不能与独立新题合并计分。本次有解码效率与部分改写优势，尚无陌生 Python 编程任务的领先证据。单种子、单卡结果需在其他训练与设备上复核。

## 还原两份权重

使用 Git 拉取本分支的实验目录，或[下载分支压缩包](https://github.com/xingzihai/LateBind/archive/refs/heads/coder-v2.zip)后进入 `LateBind-Coder-V2/s4000`。

```bash
git clone --filter=blob:none --sparse --depth 1 --branch coder-v2 https://github.com/xingzihai/LateBind.git latebind-v2
cd latebind-v2
git sparse-checkout set LateBind-Coder-V2/s4000
cd LateBind-Coder-V2/s4000
python restore.py
```

还原程序只用 Python 标准库，在本地磁盘合并 [8 个分片](weights/)，检查分片、完整 ZIP、late.pt 与 transformer.pt 的 SHA-256。若已存在同名文件，只校验，不覆盖。原始 `weights.zip` 共 57,182,619 字节，SHA-256 为 `8d533548875b03a361fc69cd9f38fb6f6127f1db9e0dd2590f9f3400a95997be`。该文件包含最终推理权重、词表和推理代码。原始上传不包含 AutoDL 优化器断点 `pair.pt`，不能精确恢复训练中间状态。

已在 Linux、Python 3.12、PyTorch 2.6.0 CPU 版验证如下命令。它在本地分别生成一段代码。

```bash
python -m zipfile -e weights.zip inference
cd inference
python infer.py --weights .
cd ..
```

## 核验与复跑

在本目录可用 `sha256sum -c SHA256SUMS` 核对归档。使用解压后的 audit/README.md 查看完整判分方法与运行环境。执行候选程序只应使用隔离的测试环境。

```bash
python -m zipfile -e LateBind-Coder-V2-Audit.zip audit
cd audit
python benchmark.py ../weights.zip replay
python supplement.py ../weights.zip ../results.zip replay
python analyze.py ../results.zip replay
python length_probe.py ../weights.zip replay
cd ..
```

解压复现包后，使用 Python 3.12 运行 `python report-source/make.py` 可从原始结果和包内实测记录重新生成 HTML，输出文件名带有 rebuilt。打开 HTML 后可另行打印为 PDF。

## 训练与数据

| 归档 | 用途 |
| --- | --- |
| [LateBind-S4000-V2.zip](LateBind-S4000-V2.zip) | 本次 MUSA 训练和评测的完整离线入口，含 Python 源码与数据。运行 `python -u LateBind-S4000-V2.zip train` 会启动训练 |
| [LateBind-S4000.py](LateBind-S4000.py) | 短测程序，3 步预热、16 步计时 |
| [LateBind-Coder-V2-AutoDL.zip](LateBind-Coder-V2-AutoDL.zip) | 早期 NVIDIA CUDA 运行包，另见[上级目录](../README.md) |
| [LateBind-Coder-V2.zip](LateBind-Coder-V2.zip) | 数据准备与 CPU 版实验代码，含筛选后的训练素材 |
| [metrics](metrics/) | 可直接查看的训练汇总、验证记录、原始评测与盲测统计 |
| [results.zip](results.zip) | 设备配置、完整训练日志、生成结果、速度和并发原始记录 |
| [LateBind-Coder-V2-Audit.zip](LateBind-Coder-V2-Audit.zip) | 固定题库、判分器、逐题答案、补充测试、复算脚本和校验值 |

数据来源为项目组合练习、[Google Research MBPP](https://github.com/google-research/google-research/tree/master/mbpp)（Austin 等，2021）及 [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct)（Ahmad 等，2025）。后两者以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供，项目进行了筛选、签名规范化、改写和分词。详见[原始数据说明](../README.md)及复现包中的说明。
