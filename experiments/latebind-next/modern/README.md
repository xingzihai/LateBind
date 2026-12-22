# 现代中文试验

[本轮试跑报告](RESULTS.md) · [研究方案](../PLAN.md) · [来源与版本](sources.json)

所有命令均从 `experiments/latebind-next` 执行。原始语料、生成样本、缓存与权重默认只写入 `runs/modern/`。用 `LATEBIND_RUN` 可指定独立目录。提交仅包含构建方法、校验值和汇总。运行 `python modern/fetch.py` 按固定提交下载并校验，已有文件只读。离线时将清单所列原文件按 file 字段放在 raw 子目录并使用 `--offline`。

## 署名和使用范围

- Cui 等，2019，[A Span-Extraction Dataset for Chinese Machine Reading Comprehension](https://aclanthology.org/D19-1600/)。[CMRC 2018](https://ymcui.com/cmrc2018/) 发布的 CC BY-SA 4.0 中文维基阅读材料和答案。使用原训练集做内部划分，官方开发集单独保留，不报告官方隐藏测试成绩。
- [Universal Dependencies Chinese GSDSimp](https://github.com/UniversalDependencies/UD_Chinese-GSDSimp)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。只提取训练文件中的原句，忽略句法标注。缺少可靠篇章 ID，不能按原始文章或作者作完全隔离保证。
- Zhu 等，2020，[CrossWOZ](https://github.com/thu-coai/CrossWOZ)，仓库 [Apache 2.0](https://github.com/thu-coai/CrossWOZ/blob/master/LICENSE)。仅用公开验证集做额外域外对话检查，不使用目标状态和用户资料，不作为训练文本。上游训练压缩包本次未能取回。
- 派生语料不随代码分发。保留来源、变更说明和各自条款。原始数据下载到本地后仍可能含隐私信息，禁止直接将样本或对话日志提交到分支。

## 构建顺序

```sh
python modern/corpus.py
python modern/scenes.py
python modern/tokenizer.py
```

- **自然文本**　上游开发集优先，其次域外对话、内部调参和训练。CMRC 训练按归一化标题散列，约一成用于调参。统一 NFC 与空白，筛查部分电话、身份证号和电子邮件模式，不能保证完全去标识化。使用规范化文本和标题去重。字符五元组倒排表剔除 Jaccard ≥ 0.8 或较短集合至少 25 项且覆盖率 ≥ 90% 的后入记录。训练中剔除与调参或公开开发问题相同的规范化问题。答案仅保留原文中出现的候选。见 [语料报告](reports/corpus.json)。
- **合成场景**　次序、转移、时间、条件、修正、链条、指代和冲突各设最小对。按场景分配姓名池和句式，同组两题只改变关键事实或交换实体角色。每段三问。训练链深 1–4，挑战集 6、8、12。不同集共享关系类型和部分短语，不能当成完全未见的逻辑结构。公开 12 例只用于回归，不算成绩。见 [场景报告](reports/scenes.json)。
- **分词**　只用内部训练文本及训练问题答案拟合，频率相同时按 Unicode 码点排序。8 个控制位、256 个字节回退位、单字和常用双字词共 8,192 项。双字优先，未见字符以 UTF-8 字节无损表示。文本中的控制符字样不会被当成特殊 ID。所有分区逐条核对解码，词表在本地生成，核对 [分词报告](reports/tokenizer.json) 的 SHA-256。统计中的字符数包括问题与首个答案，因此大于正文统计。
- **评测边界**　内部 tune 才可选超参数。public_dev、dialog_dev 和 scenes-challenge 只作公开诊断。官方隐藏测试、新的人工盲评和整来源隔离的确认测试尚未执行。

## 评测

```sh
python modern/tests/data_checks.py
python modern/evaluate.py --split scenes-tune --export
python modern/evaluate.py --split tune --export
```

可选分区为 tune、scenes-tune、public_dev、scenes-challenge。导出的 prompts.jsonl 只含 id、text、q。模型只读取正文和问题，id 仅用于对齐。预测文件每行形如 `{"id":"…","answer":"…"}`，运行 `python modern/evaluate.py --split tune --pred 文件路径`。重复、缺失和多余 ID 均报错，空答案算错。

[基线统计](reports/baselines.json) 使用本地规范化短答完全匹配与字符多重集 F1，从合法参考中取最高值，不等同于官方评分器。overlap 在字词重合度最高的句子中抽取日期、数字或浅层短语；last2 返回末两字；abstain 固定答信息不足。首个基线按文档或整对场景重采样 5,000 次。报告单问、整段、全部六问、首问反事实对、深度及未知与冲突 F1。合成题使用独立提问，一个问题不附之前的金标准答案。有些句子有省略或歧义，自动生成结果仅用于诊断，正式人工盲测另建。

## 700 万参数 CPU 参考实现

使用 Python 3.12 与 NumPy 2.3.5，运行前设置 `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。因初始环境不含 PyTorch 或 GPU，本实现手写反传并使用 FP32。对照数值的独立逐步解码器只用于检查。

```sh
python modern/pack.py
python modern/tests/model_checks.py
```

[网络](net.py) 提供 post、read、multi 和 attention 四个等参数组。前三组使用仿射更新，注意力使用四头 RoPE。实际训练使用顺序递归，未做 GPU 算子或并行扫描优化。[核对记录](reports/checks.json) 覆盖小模型 FP64 中心差分、实际宽度 64 位置 FP32 批量与逐步读出、隔离和截断前缀。

[试跑批次](reports/packed.json) 固定种子 11，4,096 个 512 位置的输入块。总计 2,097,152 输入位置，其中 1,161,322 个受监督。segment ID 在拼接处隔离递归与注意力。自然文本长段可切分，问答样本必须完整容纳，问题与上下文不计入问答损失。多轮样本训练时仅可见之前的对话，独立问题单独计分。每个模型用相同顺序。

本次试跑实际输入约 51.6% 自然正文、10.8% 合成多轮、19.2% 合成单问、18.4% 阅读问答。没有重复自然正文段来凑原定的 60%。问答会重用相应文章上下文。合成对话不能代替真实对话。根据数据可用性调整配比，未将域外对话混入训练。正式训练前仍须扩充语料并重新登记配比。

## 试跑、恢复与选型

```sh
bash modern/panel.sh
python modern/progress.py
```

面板同时运行八个单线程任务。峰值学习率 0.0003 和 0.0008，固定种子 11。每组 128 步，每步累积 16 个 2 × 512 的微批，按实际监督位置归一化，裁剪全局梯度后用 AdamW 更新。第 1 步及每 4 步原子保存本地 resume.npz，含模型、优化器、历史、训练位置和配置指纹。运行时不要重复启动同一组。进程停止后用原命令重启，将校验配置与代码后从最近保存点接续。另存 best.npz 供推理。Git 仅归档汇总，完整本地恢复文件约 84 MB/组。空间不足时可分组运行。

```sh
python modern/pilot.py read 0.0003 --stop 4
python modern/pilot.py read 0.0003
```

每 32 步在相同 32 段内部 tune 正文上计算平均负对数似然，以最低值选该结构的轮次与学习率，若相同优先较小学习率、较早步数。另行报告完整 tune。训练初筛阶段不能用 public_dev 或挑战集选择模型。历史 CSV 的每行是一次参数更新。进程峰值含解释器和数组，训练用时不含验证与存盘。并行运行存在资源竞争，不能据此发布推理加速结论。

## 模型独立作答

完成同一结构两档学习率试跑后执行。下列命令以 read 为例。

```sh
python modern/tests/decode_checks.py
python modern/assess.py read tune scenes-tune dialog_dev public_dev scenes-challenge
python modern/decode.py read '白塔在湖心亭与石桥之间。' '湖心亭和石桥之间是什么？'
```

各分区可用 `--workers` 并行，attention 默认最多 4 个分区，其他默认 1 个，内存有限时设为 1。选择器只读取内部 32 段的损失。完整 tune 与 public_dev 的正文损失包含 EOS，评测回答时不给标准答案；正文超长只保留开头，不根据答案位置裁剪。固定留出 32 个生成位置，按最大概率生成，输出任何控制符即停止，空答记错。visible_span 只作为诊断，不替代全量评测。批量预填充后用缓存逐字读出；独立测试比较异长左填充、逐步追加与无填充整段重算。每组的本地答案和成绩写入所选任务目录。严禁提交含原文的生成日志。

语料和分词文件在本地重建。正式结果仍需未参与设计的人工评测与独立来源。本轮公开诊断集不再用作未见确认集。

## 成对选择诊断

`python modern/contrast.py read` 使用每组两个场景的首问。问题文字不变，正确答案不同。把两个候选答案依次放到两个场景中，计算包含结束符的整段对数概率。individual 是两个候选中正确者得分严格更高的比例，both 要求两个场景均答对。assignment 比较正确分配与交换分配的分数和，差值绝对值不超过 1e-5 记半分，ties 单列。这样相同的答案偏好会抵消。随机分配参照为 50%。区间以整对为单位重采样 5,000 次。该诊断在启动训练后、读取自由生成成绩前加入。候选已给定，不能当作自由问答正确率。

## 可恢复性与小样本检查

```sh
python modern/tests/overfit.py
python modern/tests/resume_checks.py
```

[小样本检查](reports/overfit.json) 重新初始化 read，只看合成训练集最前面八段的首问。检查贪心短答与给定完整答案后能否输出专用结束符。该模型不写入试跑目录的权重文件。它在第 20 步的两个指标均为 8/8，只说明能拟合训练例。[断点检查](reports/resume-check.json) 比较 read 从头运行两步和第一步保存后恢复至第二步，模型、两个优化器矩及训练指标完全一致。计时与进程内存不参与比较。检查需额外临时空间约 260 MB。

## 答案分词检查

```sh
python modern/exposure.py
for mode in read attention; do
  for setting in original char; do
    python modern/segmentation.py "$mode" "$setting"
  done
done
```

[词元覆盖](reports/exposure.json) 直接从打包矩阵中提取实际参与监督的 28,718 个回答，按词元序列统计。分区中的分母是该分区所有问题，排除信息不足与证据冲突，每题只取第一参考答案。exact_seen 表示完整词元序列曾经作为训练答案，any_unseen_token 表示至少一个词元未出现在训练答案中，它可能已在正文中出现。in_view 为可见原文中含有该答案，token_span 还要求分词边界重合。

分词消融是在观察训练与挑战分区的长度差异后增加的探索实验。每个模型重新初始化，只训练相同的 8,192 个单问，固定批次与顺序，128 次更新，学习率峰值 0.0008，种子 11。char 关闭双字合并，保持词表、输出维度和初始化一致。每次最多生成 10 词元。按题数配平，输入位置与监督量不同，不比较每词元损失。额外评测包括 512 个已训练问题、用训练模板和名字池另造的 768 个问题，以及完整的 3,072 个合成调参问题。该消融不读挑战集，也不替换主试跑的权重。

## 汇总与保存

四组各自运行完 assess.py 和 contrast.py 后执行下列命令。summarize.py 在 reports 下按结构生成汇总，只保留统计及仓库已有开发用例的短回答。bundle.py 导出四份所选 FP32 权重、词表和清单，逐项校验 SHA-256。文件已存在时拒绝覆盖。

```sh
python modern/progress.py --save
python modern/summarize.py
python modern/bundle.py runs/pilot.zip
unzip runs/pilot.zip -d runs/inference
LATEBIND_RUN=runs/inference python modern/decode.py read '上海在浙江和江苏之间。' '上海在哪里？' --weights runs/inference/read.npz
```

推理包无需下载原始语料，不含优化器和训练游标。恢复训练使用本地任务目录中的 resume.npz。清单中的权重与词表散列可和各组汇总交叉核对。

## 单路线题的捷径与双路线复核

```sh
python modern/routes.py
for mode in post read multi attention; do python modern/routes.py "$mode"; done
```

[结构检查](reports/routes-check.json) 发现单路线链条题的 626 道首问都能靠抽取“运抵”后的地名做对。原始集保留，单路线的深度成绩无法单独证明追踪能力。新增 384 对双路线题，深度 1、2、4、6、8、12 各 64 对。随机箱号、打乱静态装箱陈述的顺序、两条运抵信息的先后独立随机化。每对仅在随机一层交换两条路径的父箱，全文字符多重集、目的地句和问题保持不变，答案互换。

用文本解析出的子物件到外箱、外箱到城市的指针表生成有序证据句编号，与生成器的预期目的地交叉核对。取最后一个目的地答对 384/768，追踪指针答对 768/768。解析规则针对这套语法专用，不是中文通用基线。模型只读原文与问题，自由回答上限 8 词元，另测给定候选的成对分配。本组是补充诊断，不参与任何权重选择。

## 探索性抽取对照

```sh
python modern/pointer.py read
python modern/pointer.py attention
```

[分词对照](reports/segmentation.json) 的四组模型在合成调参集中均只答对 5.26% 的具体答案。因此增加独立的抽取对照，改为监督起止地址。重新初始化模型，与单字消融取相同的 8,192 道题和相同批次顺序。对照使用原骨干和一块 256 × 512 的投影矩阵，共 7,082,240 个参数，训练 128 步。没有参加混合语料的主试跑，不读取 public_dev 或挑战集。

输入由两个特殊位置、逐字正文、问题标记、问题、答案标记组成。以最后一位的隐向量投影为起点和终点查询，分别与地址向量做缩放点积。两处特殊位置表示“信息不足”和“证据冲突”，普通地址用读到下一字或问题分隔符时的状态。训练时监督第一个匹配片段的首尾位置，两个交叉熵等权。预测时不读取参考答案，在特殊答案或 1–10 字连续片段中选两项得分之和最高者。oracle_hits 为给定正确地址时能还原的答案数。实现只支持正文每字一个词元的短场景，不能直接当生成式问答接口。

数值核对在双精度小模型上对每个参数张量抽取最大绝对梯度坐标，和中心差分比较。结果按 read 和 attention 单独保存在 runs/modern/pointer-模型名.json。该对照同时改变参数量、训练目标、生成空间和输入长度，不能把所有差异归因于某一个因素。

要额外保存两组抽取模型，请在完成两次 pointer.py 后用 `python modern/bundle.py runs/all.zip --with-spans` 生成推理包。解压到 runs/inference 后执行下列命令。每次只问一个问题。生成模型使用 decode.py，抽取模型使用 extract.py，二者权重不可混用。

```sh
LATEBIND_RUN=runs/inference python modern/extract.py read '上海在浙江和江苏之间。' '上海在哪里？'
```

第一次抽取对照使用种子 11。看到这次的调参得分后，又增加 23 和 47 两次初始化复核，训练问题、顺序和评测样本保持固定。使用 `python modern/pointer.py read --seed 23` 等命令复现。额外运行的文件名带种子后缀。推理包中的抽取对照统一用种子 11，没有按分数择优。种子扩展仅用于抽取分支，不等同于原始计划中自然文本训练的三种子确认。

## 单步解码测时

```sh
python modern/tests/decode_checks.py
python modern/step_bench.py
```

[完整测时](reports/step-bench.json) 用同一组固定随机词元预填至目标长度减一。每个形状预热 5 次，打乱模型顺序，交错重复 50 次。只计追加一个输入词元、更新状态并计算下一词元的全部 logits。不计预填、复制起始快照、采样与分词。历史字节按实际状态数组统计，不含权重、中间张量与进程开销。attention 每步拼接 K/V。attention_reserved 复用预分配空间，测前验证两种实现的 logits，比较时采用后者。运行期间 CPU 与其他任务共享，代码为 NumPy 单线程参考实现，无法据此推断优化内核或其他硬件的速度。

### 配对复核

完成两种抽取模型的三个初始化后，按下列命令从六份权重重新预测，逐项核对与训练结束时保存的得分一致。以 512 对场景为抽样单元，每对共六问。每次将同一批抽到的场景用于两种模型及三个种子。5,000 次重采样的区间只反映固定种子下的题目波动，不包含重新训练的不确定性。

```sh
for mode in read attention; do
  for suffix in '' -23 -47; do
    python modern/paired.py "pointer-$mode$suffix"
  done
done
python modern/paired.py
```
