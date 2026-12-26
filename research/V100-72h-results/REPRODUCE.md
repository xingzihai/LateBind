# 公开统计复算

在本目录用 Python 3 和 NumPy 执行以下命令。无需 GPU、权重或原始代码数据。

~~~bash
sha256sum -c SHA256SUMS
python3 verify.py
~~~

training_metrics.csv 和 evaluation_metrics.csv 用 job 联结。训练表的输入和监督为实际计数，D 为名义预算。learning.csv 提供每次训练的四个快照。source_exposure.csv 按来源统计。历史配方未记录的字段留空。eval_groups.csv 中行为指标是总次数，分母参见 METHODS.md。inference_benchmarks.csv 的状态及峰值单位为字节，延迟与预填为毫秒。

heldout_nll.json 每行作业对应同序的 72 个匿名仓库回答区平均 NLL，仅保留数值。verify.py 校验逐作业均值、全部配对差及仓库重抽区间。每组 mean 行先逐仓库平均训练种子，再重抽仓库。复算范围限公开统计，无法仅凭本目录从头训练或重判代码。
