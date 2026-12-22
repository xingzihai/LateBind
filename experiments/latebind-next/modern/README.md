# 现代中文试验

[研究方案](../PLAN.md) · [来源与版本](sources.json)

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
