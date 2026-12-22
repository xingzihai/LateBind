# 复现步骤和算力迁移

命令从 experiments/latebind-next 目录执行，建议 Python 3.12 和 NumPy 2.3.5。工作目录不在 Git 中。先预留约 4 GiB 空间，分组训练可减少临时用量。使用默认目录时先取消环境中旧的 LATEBIND_RUN。每一组只启动一个训练进程。

## 数据与原权重

```sh
unset LATEBIND_RUN
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/modern:$PWD/phase2"
mkdir -p runs/phase2
python modern/fetch.py
python modern/corpus.py
python modern/scenes.py
python modern/tokenizer.py
python modern/tests/data_checks.py
python phase2/shortcuts.py
python phase2/design.py
python phase2/rules.py
python phase2/collate.py rules
python phase2/composition.py
```

第一阶段的来源、校验、署名和缓存格式见 [modern](../modern/README.md)。上述命令只取四份原始材料。GitHub 连接受限时可把清单中的固定版本文件放在 runs/modern/raw 后执行 fetch.py --offline。OCNLI 由独立的 `python phase2/ocnli.py` 管理，遵守[上游非商业条款](https://github.com/CLUEbenchmark/OCNLI/blob/b53efdee17257a5c33993cf6fcf8ffff0497ea0e/README.md#license)，不参与下述模型训练。原始文档、问题与可逆词元序列都不提交。

```sh
bash phase2/replay.sh
python phase2/panel.py base --workers 8
python phase2/collate.py base
python phase2/audit.py
python phase2/panel.py remaining --workers 5
python phase2/collate.py offset other
for mode in post read multi attention; do
  for seed in 11 23 47; do python phase2/binding.py "$mode" "$seed"; done
done
python phase2/binding.py
```

replay.sh 只在缺文件时重放，验证六份 SHA-256。不同 BLAS、指令集或版本可能改变低位，哈希不一致即停止，不把近似重训算作旧权重。使用权重包可直接解码，不要求重新训练。panel.py 会重用本地完成权重和内容指纹一致的分片。若改变数据或程序，使用新的工作副本，避免误读历史状态。训练中断后重跑相同命令，自动从最近的 16 步边界恢复。原始六份旧模型遵循第一阶段脚本。

## 统一模型

```sh
python phase2/check_mix.py
python phase2/verify_decode.py
python phase2/slots.py
python phase2/late_state.py
bash phase2/run_mix.sh
for mode in multi post attention; do bash phase2/run_mix.sh "$mode" span; done
for head in token span; do python phase2/memory_eval.py "$head" --measure; done
```

run_mix.sh 可传主干、输出头和种子。主试验按锁定顺序跑满 512 步，默认 seed 11。train_mix.py 支持 --stop 1，在更新后原子保存。重启时检查训练源码、数据、词表、配置与顺序。完整运行保存推理权重、逐步历史及任务摘要。生成与复制的输入量相同，抽取不计算答案前缀。脚本默认评测 dev。确认集统一用 `python phase2/mix_eval.py read span --split confirm` 等命令读取，不在开发期选型。

## PyTorch 入口

额外依赖 PyTorch。本轮验证版本为 2.8.0+cpu。使用与设备匹配的 PyTorch 后，依次运行：

```sh
python phase2/test_torch.py
python phase2/resume_torch.py
python phase2/torch_train.py read span --device cuda --micro 4 --stop 2
python phase2/torch_train.py read span --device cuda --micro 4
```

第一项在可用时使用 CUDA 做 16 组双精度对照。第二项在 CPU 测两步恢复一致性。GPU 实际训练前应在目标设备运行前两步检查。torch_train.py 默认 FP32，批内分段并行仿射前缀扫描，输出头共享同一训练批次。--micro 是显存调节参数，改变后需要新目录。无 GPU 时显式用 --device cpu。检查点保留优化器、模型、训练步、历史和 CPU 随机状态，样本顺序固定，无 dropout，不承诺跨后端逐位一致。PyTorch 与 NumPy 分开存放，互不续训。不要加载来源不明的检查点。

## 无原始语料的推理

将对应推理包解压至 runs/infer，检查 manifest.json 中的哈希，再用包中的词表。主地址包按“主干-初始化-地址方式-顺序”命名。

```sh
LATEBIND_RUN=runs/infer python phase2/address_cli.py runs/infer/multi-11-next-227.npz '昨天小明在北京，今天小明在广州。' '小明今天在哪？'
LATEBIND_RUN=runs/infer python phase2/inference.py runs/infer/mix-read-span-11.npz '上海在浙江和江苏之间。' '上海在哪里？'
```

两个接口都要求正文每字恰好一个词元，遇到词表字节回退会报错。地址模型只允许一段连续文字或特殊回答。统一生成模型最多输出 17 个词元，遇到控制符结束。推理包仅对应研究检查点，不可用作可靠问答服务。

## 追加复验和汇总

使用前述命令已完成的工作目录。先保存 12 个主地址权重，再运行以下命令。每个试验均可单独调用。确认命令应在冻结全部方案后运行。

```sh
python phase2/table.py
for m in post read attention multi; do
  for seed in 11 23 47; do python phase2/filter.py "$m" "$seed"; done
done
python phase2/logbook.py filters
python phase2/clauses.py
python phase2/replicate.py replicate --workers 4
python phase2/replicate.py confirm --workers 4
for h in token span; do
  for seed in 11 23 47; do python phase2/channels.py "$h" "$seed"; done
  python phase2/memory_eval.py "$h" --split confirm
done
python phase2/logbook.py mix
python phase2/paired.py
python phase2/summarize.py
python phase2/bench.py
```

输出包使用 `python phase2/archive.py base runs/Address.zip` 等命令制作，目标必须尚不存在。base、offset、order、mix、replica、resume 分别打包主地址、移位实验、其他随机性、初始输出头、追加种子和 read 初始种子的优化器。最后一包包含已经完成的步 512，主要用于延续研究或复核状态。修改预算续训需要新建学习率日程，不能仅修改 --stop。包内 manifest.json 给出每个成员的 SHA-256，外层压缩包的文件时间可能不同。

用已验证的本轮模型包恢复时，将 mix、replica 包中模型与路由器文件放入 runs/phase2。用下面的命令恢复评测需要的只读摘要。数据、分词器按上文从固定版本重建。直接调用 inference.py 不需要这些摘要。

```sh
python - <<'PY'
from pathlib import Path
import json
from common import write,digest
from shortcuts import OUT,REPORT
for name,rec in json.loads((REPORT/'mix-training.json').read_text()).items():
    w=OUT/(name+'.npz')
    if not w.exists(): continue
    assert digest(w)==rec['sha256']
    write(w.with_suffix('.json'),rec)
PY
```

训练过程中中断时，保留当前 runs/phase2/*.resume，重跑相同训练命令。检验已归档的最终优化器时，运行 `python phase2/restore.py 权重包路径 新目录`，从状态中显式恢复训练历史与权重。原始训练循环在第 512 步已完成时会跳过写历史的步骤。若本机另有原始训练输出可加 --compare 核对全部张量和每步历史。恢复生成的文件不要覆盖在研权重。仅在自己的受信任副本运行。

## 数据包迁移

LateBind-Next-II-Data.zip 只含词表、合成问答和校验清单。自然部分需要按前文准备源数据，使用原分区与相同词表。机器上若已有本次数据目录，先用 `python phase2/packet.py check 数据包路径` 在独立临时目录中复原并比对 SHA-256。在已准备好 runs/modern 且尚无 runs/phase2 的新环境中，可执行 `python phase2/packet.py restore 数据包路径 --dest runs/phase2`。然后运行 PyTorch 入口。合成子集本身缺少 2048 条训练短答与 256 条开发短答，不可直接冒充完整数据。复原的真实材料仅留在授权环境。用 `python phase2/packet.py build 新包路径` 可从完整数据生成同内容的包。
