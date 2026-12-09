# 实际仿真结果

在 proj241 运行 FlashGPU-Sim 的 SM90_H100 配置，OMP_NUM_THREADS=1。以下均为实际日志读取值，周期包含固定 5500-cycle launch latency。

## 总周期与正确性

| 输入 | 原顺序 cycles | degree 分组 cycles | 周期变化 | 最大绝对误差 |
|---|---:|---:|---:|---:|
| balanced | 10,728 | 10,728 | +0.00% | 0 |
| skewed | 19,337 | 19,738 | +2.07% | 0 |
| mgc_fft_1_sample256 | 9,362 | 12,008 | +28.26% | 0 |
| mgc_des_perf_1_sample256 | 10,767 | 12,955 | +20.32% | 0 |
| mgc_matrix_mult_1_sample256 | 8,821 | 9,446 | +7.09% | 0 |
| mgc_fft_1_4096 | 490,747 | 650,349 | +32.52% | 0 |
| mgc_des_perf_1_4096 | 2,148,599 | 2,811,320 | +30.84% | 0 |
| mgc_matrix_mult_1_4096 | 19,889 | 23,291 | +17.10% | 0 |

256-net 真实输入是从全量信号 net 中按 seed=42 均匀采样；4096-net 输入取 OpenDB 顺序前 4096 个，保留完整连接。不能将这些子集的结果推广成整个 placement 流程的加速比。

![周期对比](figures/cycles_comparison.png)

## Warp 证据

| skewed 的 SM7/warp1 | 指令加权 lane utilization | pin-loop lane utilization | 接受的全局读请求 | memory dependency cycles |
|---|---:|---:|---:|---:|
| skewed | 33.00% | 25.23% | 425 | 11490 |
| skewed_grouped | 98.51% | 99.58% | 1673 | 12108 |

分组后 lane utilization 提高，但同一 warp 承担更多内存请求，等待周期也增加。这支持“减少发散并不保证性能改善”的判断；当前实验没有证明唯一的全局瓶颈，也没有把负收益包装成加速。

![Warp 活跃度和等待](figures/warp_activity.png)

![真实 FFT 指令时间线](figures/instruction_timeline.png)

## 校验

- 26 份导出输入通过 hash、维度、原连接和 pin 坐标映射校验；34 个输出通过独立 Python reference。
- 37 项结果/事件校验通过，包括排序输出恢复、baseline/off/trace 周期一致、请求配对及动态 coordinate-load/min active-lane 数与 net degree 一致。
- 上游 Konata parser 实际解析 25 份时间线，总计 0 条 warning。
- 独立 PTX 寄存器回放验证完整 producer/consumer 集合；早期 trace 的地址寄存器依赖由转换器重建，并在 dependencies.json 标记来源；新版 observer 直接采集。
- OpenDB 几何测试覆盖 R0/R180/MX/MY/R90；6 类非法输入在 CUDA 启动前拒绝。
- tiny 覆盖空 net、单 pin、重复坐标与尾部 warp，总 HPWL=13。截断 6000..6500 周期窗口正确保留 external dependency / missing response 标记。

## 观测开销

| 模式 | 三次 host wall time 中位数（秒） | 模拟周期 |
|---|---:|---:|
| baseline | 13.54 | 10728 |
| off | 12.64 | 10728 |
| trace | 12.91 | 10728 |

以上 host 时间与其他压力实验并行，机器负载有噪声。它们只说明该次运行的开销；三个模式的模拟周期均未变化。排序/repack 的独立 CPU 时间见 `results/preprocessing.json`，不计文件 I/O。

## 数据规模与交付边界

| 设计 | 全量信号 net | 全量 pin |
|---|---:|---:|
| mgc_fft_1 | 33,307 | 104,385 |
| mgc_des_perf_1 | 112,878 | 319,119 |
| mgc_matrix_mult_1 | 158,527 | 457,756 |

已完成 HPWL 仿真研究链路、真实数据导出、分组实验及 trace 可视化。没有运行完整 XPlace global-placement 优化，也没有把全量设计都放入周期级模拟。输入为随机初始位置，trace 是选定 SM/warp 的观察。详细复现命令和限制见 README.md。
