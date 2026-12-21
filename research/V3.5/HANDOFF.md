# V3.5 云端研究交接与工程复核

先读 [REPORT.md](REPORT.md) 和 [任务书](protocol.md)。本轮使用已知题面和针对失败案例设计的面板，所有题目均已用于诊断。无新盲测。前三种子是主队列，后两种子是按时间预算加入的重复实验。所有成绩均使用冻结题库与原始程序。

## 建议下一轮

- 原数据 A 的计划监督与读取都没有显示稳定的净收益。F 分布满足送入冷测的工程门槛。先把监督但不读取的 S 补到 F 和 M，验证只在训练时用辅助目标是否足够。不要把旧回归题继续当新冷测。
- 在符号语序上，五种子监督版与 T 的差之差相差 22.50 pp。逐种子极差大，建议推导固定前缀摘要与条件继续概率的联系，另造带约束的干扰输入，区分顺序、符号、因果依赖。
- 旧 2705 的 18 道取模题，换全槽后仍为零。请分析教师强制时在保留过滤条件和提前闭合之间的竞争，特别是已知正确除数但不输出取模操作的情形。
- 角色符号贡献小，优先构造同数域反事实和带有向数据依赖的计划。先定义条件对象 x 或变换后的 y，再决定需要几个语义字段。
- 固定解码与正确吞吐出现排名反转。下一步分离慢请求、截止行为、连续合批和错误类型，保留相同的停止上限。

## 阅读和下载

完整分支 coder-v3.5 从 97fca09 派生。每项任务路径为 received/组/seed-整数。A11 代表 A 组种子 2711。各自目录保留 settings、summary、原步骤文件。旁边的 verified 文件为独立回放证据。scores 为逐题判分，panel-scores 为专用面板判分，mid-seed-* 为约 40M 的审查。预测 JSONL 存储真实整数 token、EOS 和解码原文。所有输出请视为不可信输入。

[下载索引](DOWNLOADS.md) 每包一份作业，含四个臂、五份快照及一个联合训练断点。终点快照和独立模型状态均保留。按 [artifacts.json](artifacts.json) 核对包和成员大小、摘要及原始相对路径。仓库自动产生的源代码 ZIP 不含这些文件。在全新副本的 research/V3.5 下操作。包名从索引选择。先在不加载模型的情况下验证，随后在该目录解压。

~~~bash
python3 verify_archive.py /path/to/V35-A-seed-2711.zip
python3 -m zipfile -e /path/to/V35-A-seed-2711.zip .
ln -s ../../LateBind-Coder-V3 LateBind-Coder-V3
ln -s ../../LateBind-Coder-V2 LateBind-Coder-V2
cp -n ../../LateBind-Coder-V3/*.py Bsrc/
cp -n ../../LateBind-Coder-V3/protocol*.json Bsrc/
cp -n ../../LateBind-Coder-V3/*.sha256 Bsrc/
sha256sum -c B.sha256
~~~

Bsrc 中只提交有差异的代码。建议在拷贝前校验 SHA256SUMS。V2 路径由 audit.py 相对自身解析。标准运行使用 train34.py，B 使用 Bsrc/train35.py 和该目录内的模型工厂。S、R、R0 和 late 都能用 Bsrc/evaluate34.py 加载。只需 CPU 读单条输出时，在上述目录运行以下示例，无需完整训练语料。B 组将两个 A 改为 B，并将搜索目录替换为 Bsrc。

~~~python
import sys, torch
from pathlib import Path
sys.path.insert(0, "LateBind-Coder-V3")
from evaluate34 import load, run, codec, rows
torch.set_num_threads(3)
root = Path("received/A")
model = load(root/"seed-2711", "late", "cpu")
print(run({"late":model}, codec(root/"data"), rows(root/"novel34.jsonl")[:1]))
~~~

全量重算可以直接运行 python3 stats35.py、python3 alignment.py、python3 curves.py 和 python3 tables35.py。stats35 依赖 NumPy，图形依赖 Matplotlib 与 Noto Sans CJK。日志和表中设备字段为训练卡，评测为同机 CPU，隔离执行在本地 Linux。paired.csv 的左减右用对照名标识，.mid 表示右侧为中途快照。训练日志中的 late、S、R 为复合目标，不能当作裸代码交叉熵。training_windows.csv 的最后一窗可能不足 200 步。

## 重建与恢复

完整复训环境为 Ubuntu 26.04、V100、Python 3.14.4、torch 2.12.1+cu126。利用 [V3.4 数据复现步骤](../../LateBind-Coder-V3/REPRODUCE34.md) 重建上代数据，再按 [任务书](protocol.md) 调用 order_pack.py。原始训练包和派生混合包涉及第三方语料，未再次分发。对照协议中的三个唯一 manifest 摘要，核验 parent、more 和 vocab。F/M 的软链接仅为只读复用。诊断的 judge 文件只用于独立评分。归档中没有未来盲测。

运行环境分开。训练端用独立目录放置 V2、V3、Bsrc、protocol.json、baseline.json、B.sha256、gateB.sh、worker.py、post.py。在 A/F/M/B 目录下各准备 data 和 suites 内同名文件。将协议 UUID 占位符改为本机实际设备，按新任务时间更新调度预算并标为新实验。训练端无需面板答案。B.ready 是开启独立 CUDA 验收的信号，验收通过才建立 B.passed。派生包检查后用 packs.ready 标记。worker.py 由 tmux 单独运行，post.py 轮询已完成作业，在 GPU 主机的 CPU 上禁用 CUDA 后重建批次和逐项验证并生成原始预测。bench.sh 在 worker 退出后获得同一把锁，extra.sh 另行执行。

本地消费者 consumer.py 用独立用户服务运行，SSH 地址已替换成 lb-gpu 别名，需为新机器准备受保护的复用连接。消费端须独立保留基线检出和本轮题库、manifest、vocab。CPU 判分使用 Python 3.12.3、Bubblewrap，严禁绕过哈希与隔离。判分器和预测文件独占创建，重算时使用空输出目录。B 和快照用 score.py，A/F/M 用随包 grade_orders.py。阶段状态见 STATUS.md 与 received/queue.jsonl，后者是训练器事件，verify 表示交给校验器，最终看 verified 与 scored 标记。运行日志中的私有绝对路径与设备标识已脱敏。训练机时区 UTC，用户端 UTC+8。

每 1,000 步或快照点原子更新 pair.pt，训练器检查 options 后才能加 --resume，恢复的日志按 compare_runs.steps 合并。完成的包已到预算，不可改写 summary 或假装从其继续原实验。快照只有模型，不能代替联合断点。中断恢复实测限非正式验收短跑，正式队列未中断。异常时保留最近完整断点并核对磁盘和设备。已完成的目录不可复用为新实验目录。仪表每 20 秒左右记录，CPU 批量回收期间本地状态页更新可能延后。
