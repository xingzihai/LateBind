# LateBind-Core · 地址碰撞研究包

阅读 LateBind-Core-Collision.md。此包仅用 CPU 合成数据，包含可执行代码与本轮原始统计表（每行是一个种子、条件与方法的批量统计），不含语言模型权重。训练从种子重建，未持久化小矩阵。Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0 / pandas 2.2.3。建议从解压后的副本运行，生成器会覆盖同名 CSV。

## 快速检查

~~~bash
sha256sum -c SHA256SUMS
sha256sum -c frozen.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python chunk.py
python verify_route.py
python stats.py
python trained.py
python band_stats.py
python final_stats.py
python route_stats.py
python route2_stats.py
~~~

## 从头复现

CPU 进程池用 4–5 个进程。需要时降低 Pool 的进程数，所有配置按种子独立取样。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python lab.py
python explore.py
python panel.py
python learn.py
python band.py
python front.py
python guard.py
python repeat.py
python route.py
python route2.py
~~~

随后重复快速检查中的 Python 命令。校验和用于验证原件。跨机器浮点路径和 CSV 不一定逐字节一致。pilot.csv 为初步对照，explore.csv 为搜索。prereg.md 和 frozen.txt 是主面板运行前的本地记录。后续均为探索加测。panel.csv 对应 stats.py。learn.csv、band.csv 的 all 是整组准确率，acc 是单键准确率，edit 和 keep 为被改写和未改写子集的命中。batch_ce 是最近一次训练批的损失，同一模型在多个评测条件中重复保存，不能当作新样本。front 记录直接存储键和值的强对照，数字方法名为更新阈值。guard 为预算搜索，repeat 是换种子增加负载与正则对照。route 为因果组合，route2 为单次与二次阈值。实际源码中的模式名 nov4 对应报告 P，模型编号 20、24 对应强度 2.0、2.4。

## 实现边界

- 训练器仅对 17 次完整写入和末态查询的小任务实现梯度。真实块间状态传递与门的前向在 chunk.py。单次内核输入 x、q 需要预先单位化，R 初始化为单位阵。训练全程没有混入正确的身份编号作为推理提示。
- guard.py 和 route.py 的窗口实现是小批量矩阵参照。后者限制单个窗口至 64 次写入。verify_route.py 为独立逐次对照。硬路由无训练实验。不建议在没有梯度和速度检查时合并主干。
- 所有结果与已启动的 Coder V3.8、Next Phase VI 独立。没有连接 V100，没有更新任何远端分支。
