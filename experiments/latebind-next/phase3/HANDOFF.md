# Phase III 研究交接

交接日 2026-12-22。原仓库 xingzihai/LateBind，分支 research/latebind-next，目录 experiments/latebind-next/phase3。起始 HEAD 为 cabd86a28a704adf4d87083013f6cd45ecb1d240，与任务书指定的 Phase II 起点 d78fa6113d0f44fe4c8b740f2417d83ed6197572 相比只新增任务书。本轮以新增文件交付，保留该任务书、旧成果及其他分支。报告所在提交为 b85de376bf29c1ccc7256ed00c52b52bb48e2dc0。

## 进度与入口

|事项|完成状态和证据|
|---|---|
|旧资产|工作区七个 Phase II 原包均可读，带有私有文件和版本标记。整包 SHA-256 对上旧清单，逐成员核验。干净目录恢复 Multi 11，广州单例和 1024 问的历史分组统计吻合。[核验记录](reports/assets.json)保存本次逐答摘要。旧资料缺少逐答序列，无法证明与旧运行逐字一致。未把旧权重用于训练，也未重新公开旧包。|
|预登记与开发|[协议](PROTOCOL.md)、[数据](reports/data.json)、[流程检查](reports/checks.json)、[变更](BRANCH.md)、[决策](reports/decision.json)、[开发明细](DEV.md)。初次评分器自测预期和开发时固定坐标的问题均已在确认前修正。|
|训练|主对照 18、时机补齐 9、C 3、联合损失 3、重排 18。均已完成。两个小样本诊断另存，Attention 未拟合也保留。看 [reports](reports) 内各批次的 -fit.csv 与 -trace.csv。|
|一次内部确认|[冻结清单](reports/freeze.json)保留全部 51 个模型指纹、输入和批次、依赖散列及命令。[结果](CONFIRM.md)、[逐种子](reports/confirm.csv)、[成对区间](reports/confirm-paired.csv)、[模板](reports/confirm-forms.csv)、[规则](reports/confirm-rules.csv)。生成器按预登记散列在揭晓后同步。|
|事后分析|[配对改名分解](reports/paired-names.csv)直接读取既有预测。初稿错误地把统计函数的二元返回值当作映射，运行报错，改为取第一项后生成完整 528 行。无模型重跑，未调参或换赢家。|
|未执行|未触发保留器或角色头。没有新增外部语料、自由生成、人工盲测、32M 或 134M 训练。只使用云端 CPU。确认分区今后限回归。|

[主报告](REPORT.md)解释结论，[方法](METHODS.md)给出损失梯度、诊断、内存和列定义，[复现说明](REPRODUCE.md)给出从零训练及私有恢复的完整命令。工作目录固定在 experiments/latebind-next，保留其相邻 modern 和 phase2 依赖。建议新建独立工作副本，不要覆盖原始发布表格。

## 私有交付

七个新包已存入委托人的私有文件库。Git 仅收录[外层校验和](SHA256SUMS)、代码、说明、合成生成器、数值汇总和训练轨迹。请勿把权重、原始逐题记录、用户文件标识或存储链接加入仓库。每个包均有 manifest.json 和内部 SHA-256。

|文件名|用途|
|---|---|
|LateBind-Next-III-Pilot.zip|初值 11 的六个 A/B 主配置|
|LateBind-Next-III-Seed23.zip|初值 23 的六个主配置，另含初值 **11** 的两个 32 组诊断|
|LateBind-Next-III-Seed47.zip|初值 47 的六个主配置|
|LateBind-Next-III-Timing.zip|三种时机补充配置各三初值、Read-mean C 三初值、Read-mean B 初值 11 第 64 步 Adam 断点|
|LateBind-Next-III-Joint.zip|Read-mean B 联合损失三初值|
|LateBind-Next-III-Order.zip|批次顺序 907 的全部 18 个配对模型|
|LateBind-Next-III-Records.zip|合成训练、开发、确认分区，模型和规则的逐题数组、计数与数值日志。无权重。|

模型包附相同词表。未发生变化的词向量行按初值重建，随后以完整 FP32 参数指纹验算。本轮逐包重新读入，核对七个内部清单、53 个完整参数指纹与 51 个正式冻结指纹。断点复算后半程损失、梯度范数和最终文件一致，见 [resume.json](reports/resume.json)。只有一个中段断点，其他模型交付最终参数、轨迹与确定性重建配置。临时工作区剩余空间很少，恢复到新目录并预留至少 3 GiB。

### 最小核查

按[恢复命令](REPRODUCE.md)设置变量并安装 Pilot 与 Records 即可查下例。只核验已交付文件，无需再次执行确认评测。导出文件名须未被使用。

```sh
python phase3/records3.py read-mean-B-11-331 dev novel runs/review.csv
python - <<'PY'
import csv
with open('runs/review.csv',encoding='utf8') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==2048
assert [r['answer'] for r in rows[:4]]==['州','阳，','宁','阳，']
assert [r['answer'] for r in rows[8:12]]==['福州','济南','济南','福州']
PY
python phase3/paired_names.py
```

本轮另用干净临时目录仅取 Pilot 的该模型、词表与 Records 的开发文件，重导 2048 行与原 CSV 逐字节一致，重新前向的前四问也相同。安装 Timing 后可按复现说明做第 64 步恢复测试。模型名按“主干-时机-任务-初值-顺序”拼接，联合模型末尾另加 -joint。逐题文件列出参考和实际输出、端点、正确标记、错误码、两地分数、胜出分、最佳特殊标签分、d 与 G。三人面板只给前两人定义 G。

## 下一轮只建议一个实验

**先判断完整姓名的使用能否通过训练分布恢复。** 这是待检验的假设。当前同末字条件会同时摧毁换答、双正和自由抽取。联合损失也只能部分挽救同末字。直接研究淘汰器会把选人错误混入淘汰错误。

1. 固定 Read-mean、独立端点、B 任务、每次 8192 问和 128 步。按 11、23、47 和 331、907 完整配对。对照组仍是两字均不同。实验组让一半故事有共享字，其中一半同首字、一半同末字。总计 12 次新训练，保持人物位置、姓名边际、城市、干扰、批成员和训练时长一致。
2. 新数据另建目录。先固定谓语“在”，每个确认故事同时生成两字均异、同首字、同末字三个版本，保持城市、事实、干扰位置与问题格式不变。留出新的姓名组合与完整故事族，至少 256 簇。冻结后一次确认。再用“去了”作单列迁移检测，避免把动词和姓名的效果混为一谈。
3. 主要对比为两臂在同末字相对两字均异时的四问损失之差，按故事及所有改写成簇。同步报告双正、换答、自由双对、G、逐初值和顺序。要求检查两字均异是否退化，避免靠降低参照成绩缩小差距。遮名和打乱姓名作负对照。
4. 若同末字双正与四问在新组合上一起恢复，支持训练分布诱导捷径。若双正恢复而四问仍低，优先查端点与其他地址竞争。若连训练内共享姓名都无法拟合，先查学习与表示。若训练拟合而新组合持续失败，再比较独立姓名查询与原读头。原始对照在完全交叉题上若已无明显同末字损失，应先撤回当前解释。

后续需另建人工独立盲测。现有生成器、种子、聚合表与诊断样例均已揭晓。
