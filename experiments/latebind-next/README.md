# LateBind-Next

[700 万参数试跑报告](modern/RESULTS.md) · [现代中文试验](modern/README.md) · [研究计划](PLAN.md) · [八小时实验报告](docs/report.md) · [逐组测试与原样续写](results/summary.md) · [状态方程与梯度](docs/derivation.md)

此目录隔离研究代码，不改变 V3、V4、网页和默认训练入口。本轮比较四种 **6,951,168 参数**的现代中文模型。已实现[数据与分词流程、四组模型和评测工具](modern/README.md)。每组固定种子 11，试跑两档学习率，进度与数值记录在[试跑汇总](modern/reports/pilot.json)。[原始配置](next.json)与[开发用例](tests/modern.json)保持不变。

## 上一轮发现

- 四类古诗的轻量实验中，独立读门 read 与因果注意力 att 各有 267,328 个参数。五种子平均测试损失为 6.32436 和 6.34101。read 在查看部分原始对照结果后提出，需换数据复验。初版 lanes 未胜过注意力。
- [中文故事问答](docs/qa.md) 中，三问全对率为 47.06%。语言分类器、可写指针和诗歌语言模型彼此独立。现有问答只支持少量操作，无法可靠理解三元关系、否定或自由指代。
- [延迟实验](docs/timing.md) 未达到单查询节省 20% 的目标。不同初值共用同一段事件时，先合成再求值可能有益。所有时间均是特定运行时的测量。

此处收录中断后重建的 JavaScript 实验和可核对的原始记录。原 CPU 工作区的较大模型与完整日志未恢复。研究代码由已保存的独立脚本整合，共用同一数值内核，取消了原先的源码字符串补丁。未收录预训练权重。历史报告中的时间属于原始实验。

## 快速核对

在仓库根目录运行以下命令。代码使用 Node.js 20 以上版本与内置模块，无需安装依赖或恢复 V4 权重。归档时实测 Node.js 24.24.0。

```sh
cd experiments/latebind-next
node src/budget.cjs
node tests/check.cjs
node src/ask.cjs '「钥匙」在「盒子」里。「盒子」去了「南京」。「便条」记下「钥匙」的位置。「盒子」去了「杭州」。「钥匙」现在在哪里？「便条」记的是什么？'
```

预期分别回答杭州和南京。检查覆盖 10,000 条状态轨迹、六种轻量模型的梯度与前缀因果性、5,000 个问答场景和计时程序的数值一致性。现代中文用例只检查结构，不代表模型已答对。

## 从零训练和续写

以下命令均从本目录开始。在新建的空目录写入结果。首次可只跑 read。仓库中的 [corpus.json](../../LateBind-Poetry-V4/corpus.json) 来自基准提交 `c3f3daad11143dc2d80e6f1159ad06e23a5b9e6a`，请保留[数据许可](../../LateBind-Poetry-V4/LICENSE-data.txt)。仅使用五言、七言各四句和八句四类。

```sh
mkdir -p runs/demo
(
  cd runs/demo
  node ../../src/train.cjs ../../../../LateBind-Poetry-V4/corpus.json 11 read
  node ../../src/poem.cjs tiny-11-read-weights.json "山中一夜雨" 0 33 0.85
)
```

种子 11 预期 read 测试损失约 6.325952，具体浮点数随引擎略有不同。续写脚本仅支持 read 权重。体裁编号从 0 至 3，依次为五言四句、七言四句、五言八句、七言八句。最后两个参数为采样种子和温度。标点和长度由程序提供。

### 完整 28 组

```sh
mkdir -p runs/full
(
  cd runs/full
  corpus=../../../../LateBind-Poetry-V4/corpus.json
  node ../../src/train.cjs "$corpus" 11,23,47,71,89 local,lanes,offset,att,read
  node ../../src/train.cjs "$corpus" 11,23,47 near
  node ../../src/paired.cjs
)
```

模型名与数据顺序见 [model.cjs](src/model.cjs)。训练脚本遇到同名结果会停止。每组输出模型权重与逐篇结果。配对统计只使用当前目录中双方都有的种子，解读时检查 bySeed 的长度。差值方向为 mode 减 ref，损失越低越好。汇总记录见 [140 轮训练日志](results/epochs.csv)。

### 独立复核

```sh
node src/algebra.cjs
node src/qa.cjs
mkdir -p runs/latency
(cd runs/latency && node ../../src/bench.cjs)
```

建议在无其他训练时计时。程序会写入或覆盖当前目录的 latency-raw.json。归档的 [单终点数据](results/single.csv) 每行一轮，pre、post 是准备和绑定后单次平均纳秒。重复次数及 11 轮校准值见 [calibration.json](results/calibration.json)。[复用数据](results/reuse.csv) 中 K 表示初值份数，列值为准备与求值之和，单位纳秒。不要把模拟初值等待当作网络实测。
