# 科研资产、校验和恢复

[研究入口](../LATEST.md) · [GitHub Release](https://github.com/xingzihai/LateBind/releases/tag/coder-v3.4-research) · [32 个包逐个下载](DOWNLOADS.md) · [逐成员清单](assets_manifest.json) · [数据重建](DATA.md)

## 先读或直接推理

用 Git 分支 `coder-v3.4` 或冻结标签 `coder-v3.4-research`。原始 `coder-v2` 提交为 `f5224320bfd6cdacc54037c6b1c5b8d16f2036d2`。Git 内的 Markdown、CSV、JSONL、Python、图片可单独读。GitHub 自动生成的 Source code 包不含另附的 Release 权重。较大的 CSV、JSONL 请下载原文件。

从仓库根目录开始。下面的命令使用全新目录和 CPU，不运行生成的代码。需要 Linux、Python 3.11+、PyTorch。示例推理使用 Python 3.12.3 和 CPU 版 PyTorch 2.14.1。GPU 训练记录为 Python 3.14.4、torch 2.12.1+cu126、V100 SXM2 16GB。请按 [V3.4 分段说明](../../LateBind-Coder-V3/REPRODUCE34.md)分离制数、训练、隔离判分环境。

```bash
set -eu
R=research/V3.4
sha256sum -c --quiet "$R/SHA256SUMS"
dest=$(mktemp -d)
file=LateBind-Coder-V34-inference.zip
curl --fail --location "https://github.com/xingzihai/LateBind/releases/download/coder-v3.4-research/$file" -o "$dest/$file"
python3 "$R/tools/verify.py" "$dest/$file"
python3 -m zipfile -e "$dest/$file" "$dest/inference"
cd "$dest/inference"
python3 LateBind-Coder-V3/generate34.py \
  "Please produce a list in input order. Look through values for numbers no smaller than 23 and not multiples of 2. For each match, add 10 to each." \
  --sig "def solve(values):" --symbolic
```

[verify.py](tools/verify.py) 读字节及 ZIP 成员，不执行 PyTorch 反序列化。可传多个下载包逐个校验。全量下载到同一目录时也可在其中执行 `sha256sum -c RELEASE_SHA256SUMS`。该文件覆盖 32 个 ZIP，另附两个元数据文件。源码校验表相对于仓库根生成，含本次交接文件、V3 树和参与训练的既有 V2 文件，排除校验表本身。对后续已修改工作区，请切换到独立的标签副本进行校验。

## 保存了什么

| 类型 | 文件名与恢复方式 |
|---|---|
| V2 | `V2-S4000-weights.zip` 是原分片复原的包。也可执行 [s4000/restore.py](../../LateBind-Coder-V2/s4000/restore.py)，再按 [S4000](../../LateBind-Coder-V2/s4000/README.md) 说明加载 |
| V100 预备与正式 | `R0-pilot-weights.zip` 保存 R0、P0、P1。`V30-V31-weights.zip` 保留 C0、V30、V31 的状态和候选词表。旧词表和输入见 V2。路径包含所属训练组，不能混用 V31 的跨度实现 |
| V3.2 至 V3.4 | `V32-weights.zip`、`LateBind-Coder-V33-inference.zip`、`LateBind-Coder-V34-inference.zip` 为正式长训结果。后两个包含最小推理代码。三个 `V3x-seeds.zip` 按种子和模型臂保留独立权重，base 与 noloss 仅在相应实验中出现 |
| 中间快照 | 六个 `*-trajectory.zip` 保存 C0/V30/V31 每百万、V32/V33/V34 每千万附近的非终点快照。以实际 seen 定位，含模型状态不含优化器。末次模型由终点文件覆盖，封装文件哈希可能不同 |
| 联合断点 | 17 个 `*-joint.zip` 为 P0/P1、C0/V30/V31、三代长训及九次种子训练。保留对应各臂与优化器，早期 `V30-V31-span-joint.zip` 对应 V31。按 [manifest](assets_manifest.json) 内部路径和实验编号选取，勿按文件名前缀推断版本 |

合计 **6,718,995,070 字节**的 ZIP，内部包含 47 份独立模型状态、39 份非终点快照、17 个联合训练断点。直接下载 [V34 终点联合断点](https://github.com/xingzihai/LateBind/releases/download/coder-v3.4-research/V34-joint.zip) 或 [V34 中途快照](https://github.com/xingzihai/LateBind/releases/download/coder-v3.4-research/V34-trajectory.zip)。同一条训练轨迹在不同封装中可能重复出现，文件数不代表独立训练次数。

## 联合状态与重现边界

先校验包，再解压到新目录，保持 `runs/` 内路径。用 `torch.load(..., map_location="cpu", weights_only=True)` 读取可信且校验成功的文件。以 V34 为例，`runs/v34-100m/long/pair.pt` 的 `options` 对应 [settings.json](raw/v34-100m/long/settings.json)。`i/seen/answers/elapsed` 是步数、已见输入、监督量和累计秒，`late`、`transformer` 及各自 `-opt` 保存参数和优化器。四臂短训再含 base 和 noloss。实际键名以本轮训练器为准。

```python
import json
import torch
from pathlib import Path

root = Path("runs/v34-100m/long")
state = torch.load(root / "pair.pt", map_location="cpu", weights_only=True)
assert (state["i"], state["seen"], state["answers"]) == (26542, 100003536, 45774025)
print(state["options"]["code"])
```

保存的联合包均已达到原预算。若要验证中断续训，应在新实验目录用同版本、同数据和同初始命令加 `--stop-after` 产生未完成断点，随后保留原参数、去掉该选项、加 `--resume`。例如 [train34.fit](../../LateBind-Coder-V3/train34.py) 比较全部 options，并检查输出锁与 summary。禁止借删除 summary、放宽哈希检查或修改预算把终点伪作未完成任务。扩展训练需要新协议、学习率与新实验编号。仅有快照无法逐位恢复 AdamW。

复现时将历史源码复制到独立工作副本的相应文件名下。按 [training_runs.json](configs/training_runs.json) 内 code 逐项校验。

| 编号 | 配套历史源码 |
|---|---|
| P0/P1/C0/V30 | [pair-r1.py](raw/formal-s2702-5m/pair-r1.py) 作为 pair.py |
| V31 | [pair-r2.py](raw/formal-s2702-5m/pair-r2.py) 作为 pair.py |
| G1 | [pair.py](raw/formal-s2702-5m/pair.py) 和 [graph_step.py](raw/formal-s2702-5m/graph_step.py) |
| G2 | V3 当前 pair.py 与 [graph_step_v31.py](raw/v32-100m/graph_step_v31.py) 作为 graph_step.py |
| V32–V34 | [V3 目录](../../LateBind-Coder-V3/)与[V2 共享模块](../../LateBind-Coder-V2/) |

## 未重新分发的部分

- 新外部原始分片、第三方代码全集、混合后的完整训练包和下载缓存，涉及体积、来源条件与重复内容。按[数据说明](DATA.md)从固定修订重建。
- V2 原交接无完整 S4000 优化器联合断点。R0 本机路径相关的恢复测试断点、三步 CPU 校验权重、图等价重放的重复状态、重复终点快照、临时锁及机器备份未附。保留已取得的终点、配置、偏差、步骤与核验记录。
- 运行区可变打包副本、环境、凭证和个人文件不属于研究发布物。原有 V2、Poetry 资产沿用所在分支与父提交，不覆盖它们。旧 ZIP 的内部路径按原版说明使用。

[pack.py](tools/pack.py) 和 [assets.py](tools/assets.py) 在完整实验区生成发布包与清单。重新压缩会受时间戳和压缩库影响，比较重建结果时优先对齐成员字节及哈希。
