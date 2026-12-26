# LateBind-Core 0.2 ｜ 研究决策与复算包

本地执行先读 [P0 启动说明](START-P0.md)。研究材料包括 [决策报告](LateBind-Core-0.2-Review.md)、[任务书](LateBind-Core-0.2-Taskbook.md) 与 [图](Core-02-review.png)。本包不含训练语料、私有权重或封存题，不启动 GPU 或远程任务，不写入 GitHub。文件 `source_index.json` 固定被审阅协议、结果与历史源码的提交和 blob ID。仓库的数字只从固定提交导出，附录的 CPU 试验只使用合成矩阵。

## 独立复算

推荐 Python 3.12.16、NumPy 2.3.5、pandas 2.2.3，作图另用 Matplotlib 3.10.8 与 Noto Sans CJK JP。以下命令在本研究目录的独立副本中执行。先核对清单，复算会覆盖同名输出表，请在副本进行。`audit.py` 接受公开结果目录路径；原始公开文件使用 Git 已有的相应对象导出，无须切分支或接触私有训练目录。若已持有固定版本的公开证据目录，可直接设置 pub。

~~~bash
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rev=9dd763a735cb42a87fa141132f2250bec08fd796
pub=$(mktemp -d)
git -C "$LATEBIND_REPO" archive "$rev":research/V100-72h-results | tar -xf - -C "$pub"
(cd "$pub" && sha256sum -c SHA256SUMS && python verify.py)
python audit.py "$pub"
python chart.py "$pub"
python sim/rank1.py
python sim/check.py
python sim/transport.py
python sim/readpath.py
~~~

`LATEBIND_REPO` 指已含固定提交的本地 Git 仓库。公开结果目录 `SHA256SUMS` 本身的 SHA-256 为 `fb6dcac92d4e58905ad3719f092f48b414412e56310f4ff763efab17af3b3109`，其内 25 个文件全部通过。源码 `verify.py` SHA-256 为 `5e2d63bceca6b77e7fa44ed56347e4976391f31fb1743e58ed02f516da53e84a`。可独立执行四个 sim 脚本，无须下载公开结果。模拟只验证公式和实现路径，不测 LM 解题成绩。

## 输出索引

| 文件 | 用途 |
|---|---|
| analysis/contrasts.csv | B−A、G−T、CR−C0、分池与组批差，仓库、种子、交叉重抽及留一法 |
| analysis/budget.csv、source_share.csv | 更新步、非零与逻辑输入、EOS 偏差、监督组成 |
| analysis/behaviour.csv、behaviour_changes.csv | 双向、仅一向、两向失败及相对变化 |
| analysis/direction_grid.csv、seed_influence.csv | 逐条件双过次数及种子影响 |
| analysis/service.csv | 吞吐、状态、平均耗时、预填与补位时间和反事实预算 |
| analysis/audit_log.txt | 独立审计实际输出。原仓库的 verify.py 在其公开目录单独运行 |
| sim/NOTE.md | 秩一更新的反例、数值和梯度推导，采用与主报告互为转置的约定 |
| sim/pair.csv、streams.csv、summary.csv、growth.csv | 串扰、正交键、连续写入和幅度上界测量 |
| sim/checks.csv | 原更新的树形合并、反传和梯度检查 |
| sim/transport.csv、prefill.csv | 交叉供体运输恒等式与仅最后读取的数值对照 |
| sim/readpath.csv | 末层 FFN 读出路径的局部 VJP、前向与梯度误差 |

重抽固定种子 260219，30,000 次。在同一对照内先合并同种子的两个组批，分池只用 J0 首三个种子。抽仓库与抽种子的权重独立生成，同一差值两侧使用相同权重。`repo_lo/hi`、`seed_lo/hi`、`cross_lo/hi` 分别表示这三种口径。行为指标缺少逐题表，只按种子重抽，不主张覆盖任务族随机性。

服务表 `good_s` 取逐作业正确数/秒的算术均值，`pooled_good_s` 为总正确数除总秒数。`pre_rate_needed_at_T` 是保持答案和剩余耗时固定、追平 T 的合并口径所需的预填补位加速倍数；`pre_matched_good_s` 假设降至 T 的预填段耗时，`twice_pre_good_s` 假设预填耗时减半。这三列不是实测结果。`peak` 是最大分配 MiB，不等于显卡用量或物理吞吐上限。

另一个目录中重新运行独立审计和四个数学检查，生成的 8 张分析表与 8 张模拟表全部对齐。跨平台可能出现浮点差异。
