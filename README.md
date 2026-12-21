# LateBind

## 本地接手项目 · V100 SXM2 16 GB

[项目交接与研究目标](HANDOFF.md) · [新会话开场白](handoff/NEXT_SESSION.md) · [V100 操作手册](handoff/V100.md) · [Coder V3 与长期路线](handoff/ROADMAP.md) · [下载本分支完整项目](https://github.com/xingzihai/LateBind/archive/refs/heads/coder-v2.zip)

在完整的 `coder-v2` 分支根目录，用已有 CUDA 版 PyTorch 运行 `python -u handoff/preflight.py --device cuda --bench` 可以校验归档、用 V2 两套权重生成同题代码，并用新模型短测。V100 性能有待本地验证。现有正式数据来自 S4000。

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
