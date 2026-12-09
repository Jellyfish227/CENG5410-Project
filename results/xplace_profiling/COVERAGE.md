# Profiling 时间覆盖率审计

## 两个不同的覆盖口径

原 category_hotspots.csv 按实际 GPU kernel 时长归类，未舍入合计 100%，12 个窗口均无未归属 kernel。原先展示的 Other tensor operations 是已归属的 objective/evaluation/scheduler 操作合并项，不是未采集时间；现已进一步按实际 ATen 操作拆分。

但是 kernel 百分比不包含 memcpy/memset，也不代表端到端 wall time。新的 activity_details.csv 列出全部 kernel、memcpy、memset 的完整名字、次数、时长、scope 和对应 ATen 操作。没有截断 top-N；尾部全部保留。

## 中期复跑：GPU 活动覆盖

| 设计 | kernel ms | copy/set ms | GPU 活动合计 ms | 未归属 GPU 活动 | <3% |
|---|---:|---:|---:|---:|---|
| des_repeat | 8.1300 | 0.8797 | 9.0097 | 0.069% | 通过 |
| fft_repeat | 6.7711 | 0.6064 | 7.3775 | 0.086% | 通过 |
| matrix_repeat | 7.5656 | 1.1844 | 8.7500 | 0.071% | 通过 |

未归属指无法落到 ARC 业务范围的 GPU 活动，事件本身的名字和时长仍在明细中。百分比以所有 GPU 活动 duration 之和为分母，不包含 GPU 空闲间隙；并发情况下也不能直接当 elapsed time。

## 实际经过时间：尚未达到 <3%

取第一个采样 ARC CPU 范围开始，至最后一个 ARC CPU 范围/实际 GPU 活动结束，做不重叠时间划分：GPU kernel → GPU copy/set → CPU CUDA API → CPU operator → 无对应事件的间隙。优先级仅用于避免 CPU/GPU 重叠重复计时，不是性能因果判断。

| 设计 | 观察窗口 ms | 尚未解释的 elapsed time | <3% |
|---|---:|---:|---|
| des_repeat | 61.824 | 31.37% | 未通过 |
| fft_repeat | 57.257 | 32.27% | 未通过 |
| matrix_repeat | 58.605 | 29.35% | 未通过 |

这些间隙可能包含 Python 逻辑、未被 CPU operator 包围的 C++、profiler 开销、OS 调度或等待。当前 trace 无法把它们可靠拆分，所以保留 UNRESOLVED，不把它们改名为“其它”然后宣称覆盖达标。即使 CPU operator/CUDA API 已记录，也不代表已经解释了内部所有耗时原因。

要达到端到端未解释 <3%，需要额外主机侧采样/范围覆盖和 profiler-overhead 对照，并明确是否把全部 Python 框架时间作为一个已报告类别；本轮不能凭 GPU 热点表证明这一点。

## 原合并张量项的细分

具体见 tensor_operator_breakdown.csv（按设计、窗口、objective/evaluation/scheduler、ATen 算子列出实际 kernel ms）。它们也出现在 activity_details.csv 的完整 GPU 活动账本中。
