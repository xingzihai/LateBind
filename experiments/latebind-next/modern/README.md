# 现代中文试验

[研究方案](../PLAN.md) · [来源与版本](sources.json)

所有命令均从 `experiments/latebind-next` 执行。原始语料、生成样本、缓存与权重默认只写入 `runs/modern/`。用 `LATEBIND_RUN` 可指定独立目录。提交仅包含构建方法、校验值和汇总。运行 `python modern/fetch.py` 按固定提交下载并校验，已有文件只读。离线时将清单所列原文件按 file 字段放在 raw 子目录并使用 `--offline`。

## 署名和使用范围

- Cui 等，2019，[A Span-Extraction Dataset for Chinese Machine Reading Comprehension](https://aclanthology.org/D19-1600/)。[CMRC 2018](https://ymcui.com/cmrc2018/) 发布的 CC BY-SA 4.0 中文维基阅读材料和答案。使用原训练集做内部划分，官方开发集单独保留，不报告官方隐藏测试成绩。
- [Universal Dependencies Chinese GSDSimp](https://github.com/UniversalDependencies/UD_Chinese-GSDSimp)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。只提取训练文件中的原句，忽略句法标注。缺少可靠篇章 ID，不能按原始文章或作者作完全隔离保证。
- Zhu 等，2020，[CrossWOZ](https://github.com/thu-coai/CrossWOZ)，仓库 [Apache 2.0](https://github.com/thu-coai/CrossWOZ/blob/master/LICENSE)。仅用公开验证集做额外域外对话检查，不使用目标状态和用户资料，不作为训练文本。上游训练压缩包本次未能取回。
- 派生语料不随代码分发。保留来源、变更说明和各自条款。原始数据下载到本地后仍可能含隐私信息，禁止直接将样本或对话日志提交到分支。
