> 历史执行记录。当前研究已冻结并完成唯一确认。请使用 [最终复算说明](REPRODUCE.md)，不要再次运行下文的冻结和确认命令。

# Phase VI 续跑、恢复与封存

起点为 research/latebind-next 的 c76a6da894f3a13efed4cc568983efb0e9db0b85。仅云端 CPU，Python 3.12、NumPy 2.3.5。保持原 [训练锁](reports/lock.json) 和 [预登记](PROTOCOL.md)。所有命令从 experiments/latebind-next 执行，先按 [复现说明](REPRODUCE.md) 的运行配置设置目录、单线程变量与 original 备份。原首格前缀复跑已登记，不重复计样。

## 在已有研究基础上恢复

1. 在新的空目录核对私有索引给出的包长、整包 SHA-256。Data 取第二批 LB6B 版一份。G2 的 16 个 P、16 个 R0、16 个 R100 用 LB6B。G1 先前原包在此次环境中无可用索引。按相同配置重建全体缺失的 G1 前缀和最终确认需要的基线。新存档 LB6C 是同一内部格式，勿将两批不同计时的同名断点互相覆盖。
2. 使用 `python phase6/compact6.py "$PKG"/LB6B-*.zip`，再用同一命令装已有 LB6C 包。安装器核对内部清单、词表、数据哈希、训练锁、权重和 Adam 双矩。P 保留 resume.npz，512 终点为 model.npz。保留源包。精简安装的目录有 installed 标记，归档服务会跳过。归档服务初版曾试图将已精简的 G2 终点作为新训练重新打包，缺少本地 resume.npz 即退出。废弃未完成的 part，不影响原始包和训练。安装完再启动服务。
3. 只核验公开结果可用 `node phase6/coredev6.mjs`。恢复过程另见 [非正式 16 步](reports/resume26.json)、[48 个 G2 状态](reports/recovered-g2.csv)、[从同一前缀重放两臂第 129 步](reports/restored-replay.csv)。重建每一格时，mix6.audit 同时比对历史的每 16 步损失、梯度范数均值、末步学习率，各阶段开发计数与几何统计。计时不参加。无法用汇总统计证明缺失的历史私有文件逐字节相同。
4. 仅在一次训练完整结束且已核验私存回执后回收临时缓存。64 步滚动断点及恢复要求见原说明。若原环境已丢失且未得到私存回执，按同格最后一个可验证的完整包继续。不要从另一臂末次状态开始。不要并发写同一模型。

## 续跑顺序

以下入口自动跳过装好的 done 项。先核对每个 done 项的实际缓存存在。每个八格块用同样的 2 池 × 2 初值 × 2 批序。11、12、21、22 表示组批和语料编号。运行中可以在每个完整块后执行 mix6.py，末参数取连续完成的 8、16、24 或 32 格。各表随共同网格扩大而重算，保留中间提交。R50 和 R25/R75 都从各自对应的第 128 步 P 开始。下列 G1 两端命令仅重建缺失材料，不增加样本量。

```sh
python phase6/test_closure6.py
python phase6/qstart6.py test
python phase6/wave6.py P,R50 8 11 12 21 22
python phase6/mix6.py R50 32
python phase6/wave6.py R25,R75 8 11 12 21 22
python phase6/mix6.py R25 32
python phase6/mix6.py R75 32
python phase6/wave6.py R0,R100 8 11 12
python -c 'from mix6 import *; r=audit([unit(*f) for f in grid()]);assert len(r)==96;table("restored-all.csv",r)'
python phase6/dev6.py diagnose
```

开发轨迹写入 reports/closure-*.csv，避免覆盖原版 G1 开发表。检查 gate.json 与已公开的 core-gate.csv。两池拟合均达线，且四人均值或最差序、候选错误占比满足预登记时，才可开始完整的 16 个查询模型。资源不足不改比较集合。Q0 只取 G1 6201 的 8 个 R0。

```sh
python phase6/qstart6.py 6
python phase6/mix6.py Q1 8
python phase6/mix6.py Q2 8
python phase6/dev6.py diagnose
```

qstart6 固定 query6.py 的原始 SHA-256，启动前重算 160 个终点的门槛。检查全两池 16,384 条 P0 问题，第二路长度都是 9，只有姓名两位置的词元不同。以实际序列复核，避免把整数类型差异造成的哈希差当作匿名化证据。训练仍调用 train6.run 和原 query6.step_query，只在保存第 128 步时额外保存 w128.npz。Q1、Q2 均从初值训练，每个终点多 294,912 位置（+18%），不增加参数。Q2−Q0 同时包含重复计算、中性词、融合及反传路径变化，不能视为纯计算效应。Q1−Q2 为在这一控制下的姓名信息差。Q1−Q0 为净差。

## 仅一次确认

全体训练和私存核验后再冻结。确认前运行 freeze6.py freeze 检查 176 个终点、上游与本目录代码、输入、门槛、阶段历史、数据散列与指纹。私存 OUT/frozen.json、报告目录的 freeze.json 以及锁定代码，确保中断恢复时不重新选模或再次冻结。按原复现说明运行 confirm、stats6.py、analysis6.py。缓存按五个面板逐一核验。出现问题先保留旧文件，只可在原名单和同一版本补缺失项。stats6 生成私有 questions.csv.gz 全部逐问与反事实配对索引。保存每个确认包、指纹、原始日志和逐题表，严禁提交至公开仓库。公开汇总与许可范围内的合成正反样例单独审查。确认之前的任何差值都仅是开发观察。
