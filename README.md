# LateBind

**最新研究**　[V3.5 完整报告](research/V3.5/REPORT.md) · [实时交接入口](research/LATEST.md) · [模型下载](research/V3.5/DOWNLOADS.md)

[研究进度与复现入口](research/LATEST.md) · [V2 至 V3.4 研究报告](research/V3.4/REPORT.md) · [权重与断点](research/V3.4/DOWNLOADS.md)

## 本地接手项目 · V100 SXM2 16 GB

[项目交接与研究目标](HANDOFF.md) · [V100 操作手册](handoff/V100.md) · [Coder V3 与长期路线](handoff/ROADMAP.md) · [V2 归档分支](https://github.com/xingzihai/LateBind/archive/refs/heads/coder-v2.zip)

## LateBind-Coder V3.4 · 可核验的内部计划与 H3

[三种子消融与长训结果](LateBind-Coder-V3/V34.md) · [1,542 条成对生成记录](LateBind-Coder-V3/results-v34/review.html) · [训练与复现](LateBind-Coder-V3/REPRODUCE34.md) · [本地推理](LateBind-Coder-V3/generate34.py)

V100 上两版均为 7,137,920 参数，各训练 100,003,536 个有效输入 token。LateBind 与 Transformer 在四种新题面上分别通过 82/128 与 88/128，独立命题的 H3 均为 0/64。排除训练后发现的一条结构重叠题，两版仍为 0/63。128 路混合长度新题面每秒答对 361.4 与 310.1 题。三种子短训中，监督计划与原九槽版在新题面上通过总数持平。

## LateBind-Coder V3.3 · 内部计划与改写

[正式结果](LateBind-Coder-V3/V33.md) · [1,350 条提示的逐题查看器](LateBind-Coder-V3/results-v33/review.html) · [数据、训练与复测](LateBind-Coder-V3/REPRODUCE33.md) · [本地推理入口](LateBind-Coder-V3/generate33.py)

V100 扩容后三种子短训，再用独立种子为两模型各训练 100,000,169 个有效输入，每版 7,137,920 参数。LateBind 和 Transformer 在三种新改写上分别通过 77/96 和 86/96，在 H2 跨族盲测中均为 0/64。128 路固定解码 21,124 / 17,399 token/s，独立的新名字组合题每秒答对 721 / 613 题。内部计划没有显示稳定的改写收益。

## LateBind-Coder V3.2 · 1 亿 token

[正式结果](LateBind-Coder-V3/V32.md) · [1,062 条提示的代码对照和曲线](LateBind-Coder-V3/results-v32/review.html) · [训练数据与复现](LateBind-Coder-V3/REPRODUCE32.md)

三种子验证后，在 V100 上从头配对训练各 100,001,208 个有效输入，每版 7,137,920 参数。终点两版在新名与双参数换序测试均通过 32/32。跨族 H1 均为 0/48。128 路固定解码为 21,390 / 17,617 token/s，另测新名组合题的正确请求吞吐为 735 / 613 个/秒。

## LateBind-Coder V3 · 500 万输入对照

[生成代码、隔离单测和性能](LateBind-Coder-V3/FORMAL.md) · [训练加速与恢复](LateBind-Coder-V3/TRAINING.md) · [数据与复现](LateBind-Coder-V3/README.md) · [V100 自检](LateBind-Coder-V3/V100-R0.md)

V100 SXM2 16 GB 上，LateBind V3.0、V3.1 和 Transformer 各有 7,137,920 个训练参数。未见组合开发集通过 32、32、30 题，共 32 题。三者在改名和跨族开发集均为 0/32。128 路固定解码约为 22,070、22,005、17,964 token/s。确定性配对训练采用共享临时显存的 CUDA Graphs 后，V3.1 同一轨迹的循环耗时从 213.7 秒降到 71.7 秒。单种子，H1 仍封存。

## LateBind-Coder V2 · Python 代码生成

[实验归档与权重还原](LateBind-Coder-V2/s4000/README.md) · [实验报告 PDF](LateBind-Coder-V2/s4000/LateBind-Coder-V2-Report.pdf) · [原始结果](LateBind-Coder-V2/s4000/results.zip) · [训练与评测](LateBind-Coder-V2/README.md)

在 MTT S4000 上完成两版各 714 万参数的同预算训练。128 路解码吞吐提升 22.1%，独立新题通过 6/96，对照为 7/96。完整结论、代码和复现说明见实验归档。

## LateBind-Poetry V4

**用 714 万参数写古典诗词曲。** LateBind-Poetry V4 在落笔前先构思四段，写出首句后再调整后文。仓库同时提供 V3 和 V4，方便用同一道题比较两版作品。

[下载诗词版（main）](https://github.com/xingzihai/LateBind/archive/refs/heads/main.zip) · [创作选读](LateBind-Poetry-V4/实例.md) · [评测数据](LateBind-Poetry-V4/对比.md) · [模型与训练说明](LateBind-Poetry-V4/README.md)

## 从一句诗开始

只给「别酒临江尽」，关闭额外格律辅助。以下是评测页「首句与主题」第 69 组的原始输出，人工选例，未改字。

| V3 | V4 |
| :---: | :---: |
| 别酒临江尽， | 别酒临江尽， |
| 寒蝉向暮行。 | 西风入故关。 |
| 更怜南畔岸， | 山川知我住， |
| 不似客愁声。 | 不复与君还。 |

**在浏览器里写诗**　下载并解压完整项目，用浏览器打开 [web/index.html](web/index.html)。请保留同目录的四个 `weights-*.js` 文件。模型在本地运行，无需安装 Python、启动服务器或填写 API 密钥。GitHub 的文件预览只显示源码。

**试试盲评**　用浏览器打开 [LateBind-Poetry-V4-评测.html](LateBind-Poetry-V4-评测.html)，从 1,824 组配对作品中抽题，隐藏版本后先读作品，再对照构思。这个文件可以单独下载。

| 体裁 | 网页支持的形式 |
| --- | --- |
| 诗 | 五言四句、七言四句、五言八句、七言八句 |
| 词 | 浣溪沙、菩萨蛮、西江月、鹧鸪天、如梦令、蝶恋花 |
| 曲 | 天净沙、山坡羊 |

## 用 Python 生成

已在 Python 3.12、PyTorch 2.6.0 CPU 和 NumPy 2.3.5 下测试。建议在独立的虚拟环境中运行。已解压项目的读者可以直接从仓库根目录执行安装命令。

```bash
git clone https://github.com/xingzihai/LateBind.git
cd LateBind
python -m pip install -r requirements.txt
python restore.py
cd LateBind-Poetry-V4
python generate.py --form 五言四句 --prompt 山中一夜雨 --free --count 1 --seed 53
python generate.py --form 五言四句 --prompt 山中一夜雨 --free --count 1 --seed 53 --v3
python smoke.py
```

- 大型权重以分块形式保存在 [checkpoints/](checkpoints/manifest.json)。`restore.py` 只用 Python 标准库，逐个校验文件大小和 SHA-256。已有文件内容不同时会停止，以保护本地训练结果。仅推理可用 `python restore.py --inference-only`。
- `--free` 关闭额外格律辅助。省略它可以启用句式、韵脚和用字等辅助。浏览器以 8 位权重存储，采样器和精度与 Python 有差异。
- 在模型目录执行 `python export.py` 可以在上一级生成单文件离线版 `LateBind-Poetry-V4.html`。回到根目录后运行 `python prepare_web.py` 可重建分块网页。
- [复现实验和断点续训](LateBind-Poetry-V4/README.md) 包括完整流程、数据来源和计分规则。建议先复制一份模型目录，训练和评测会写入同名结果文件。

## V4 如何构思

两版各有 **7,137,920 个参数**。V4 复用 354 行空闲嵌入权重，依次预测四个 128 维状态。体裁、主题、情绪和首句都可以影响构思。模型把分段状态送入递归主干，同时根据意象调整候选字的分数。首句写完后，后三段可随之更新。

训练使用 35,244 篇完整作品，以关键词生成弱监督标签。四段按句序划分，网页中的意象是模型状态摘要。起承转合没有经过逐篇人工标注。V4 保留 V3 的声律权重，并用训练语料校准诗体偶句韵脚。

| 同题评测 | V3 | V4 |
| --- | ---: | ---: |
| 末两句引入新主题字 | 119/480 | 176/480 |
| 辨别原作的承转顺序 | 1,620/1,743 | 1,624/1,743 |
| 仅替换首句时偏好原作结尾 | 1,324/1,871 | 1,335/1,871 |
| 固定五言首句押韵 | 125/128 | 122/128 |
| 五言首句另测八组随机种子 | 957/1,024 | 1,001/1,024 |
| 新增七言首句押韵 | 457/489 | 481/489 |

主题用字测试与训练共用字表，无法直接衡量文学质量。顺序和首尾匹配的变化仍在抽样误差范围内。韵位检查使用简化韵表，词曲的句式和押韵仍有较多失败样本。详见[分体裁结果和置信区间](LateBind-Poetry-V4/对比.md)。

## 模型与数据

- [构思与生成](LateBind-Poetry-V4/craft.py) · [主干网络](LateBind-Poetry-V4/base.py) · [训练代码](LateBind-Poetry-V4/train.py) · [本次训练配置](LateBind-Poetry-V4/run.json)
- [早期 NumPy 架构实验](experiments/latebind_7m.py) 用随机初始化验证延迟读入记忆的数值一致性。运行 `python experiments/latebind_7m.py --length 256 --batch 2` 可复测。诗词模型的训练序列上限为 128 个位置，尚未验证无限上下文或并发吞吐。
- 作品语料来自 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)，保留[原数据许可](LateBind-Poetry-V4/LICENSE-data.txt)。韵表参考 [LingDong-/cope](https://github.com/LingDong-/cope/blob/master/data/rhymebooks.json) 和维基文库的《词林正韵》《中原音韵》。来源、共享条款和处理方式见[语料说明](LateBind-Poetry-V4/README.md#语料来源)。数据许可仅适用于相应材料。
