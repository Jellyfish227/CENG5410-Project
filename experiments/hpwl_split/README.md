# 融合线长 kernel 的三段拆分

已把 `wa_wirelength_masked_scale_hpwl_kernel` 拆为三个 CUDA kernel，并用真实 XPlace 第 200 次优化迭代的输入进行实机运行和正确性校验。随后按用户要求增加了三段顺序执行的 FlashGPU-Sim 实验，入口为 `split_sim.cu` 和 `run_sim_checked.sh`。下文实机计时记录保留原有口径；模拟结果在 `results/split_sim/`。

输入为 ISPD2015_fix/mgc_fft_1：33,307 nets、104,385 pins、35,291 nodes。保留真实坐标、连接、net mask、scale、gamma；没有截断 nets。原始 snapshot 保存在远端 data/hotspot_inputs/fft/，导出的数组在 data/hpwl_split/fft/。

## 分段定义

| 段 | 函数 | 工作 | 输出/依赖 |
|---|---|---|---|
| 1 | split_bounds | 扫描 pin 坐标求 min/max，输出 round((max-min)*scale) | HPWL、min/max |
| 2 | split_wa | 计算正负方向指数、加权和与分母，得到 WA wirelength | WA、归一化常数和加权均值；依赖 min/max |
| 3 | split_gradient | 再次遍历 pins，计算 WA wirelength 对 pin 坐标的梯度 | pin gradient；依赖前两段 |

每个线程处理一个 net 的一个坐标方向，两个线程处理 x/y；每 block 128 threads，与原始融合 kernel 相同。masked 或 empty nets 保留零输出。

对一个坐标方向，设 t=1/gamma：

- 阶段 1：L=min(x_i)，H=max(x_i)，HPWL=round((H-L)*scale)。
- 阶段 2：a_i=exp((x_i-H)t)，b_i=exp((L-x_i)t)，A=sum(x_i*a_i)/sum(a_i)，B=sum(x_i*b_i)/sum(b_i)，WA=A-B。
- 阶段 3：p_i=a_i/sum(a_i)，q_i=b_i/sum(b_i)，gradient_i=p_i[1+t(x_i-A)]-q_i[1-t(x_i-B)]。

**阶段 1 是共享 min/max 工作，不能全归为“单纯报告 HPWL”的开销。** 后两段用它做指数重定心。第三段是 WA wirelength 的梯度，不是 HPWL 的梯度。去掉 HPWL 指标输出，不意味着可以直接去掉 min/max 遍历。

## 对照与正确性

融合版的 kernel 函数体从组内 XPlace 源文件原样提取到 harness/original_fused.cuh，来源 hash 在 harness/source_manifest.json。独立 harness 提供了连续二维/一维 PackedTensorAccessor32 的最小实现；不声称二进制与原 PyTorch 扩展完全相同。

- 重建融合版 WA 和 HPWL 与真实 XPlace snapshot 输出逐元素相同。
- 重建融合版 pin gradient 按原 node2pin 顺序在 CPU 累加，所得 node gradient 与 snapshot 逐元素相同。
- 拆分版的 WA、HPWL、pin gradient 与重建融合版逐元素相同。
- 所有检查最大绝对误差为 0；完整结果见 results/hpwl_split/fft_sequence_external/correctness.json。

## 性能测量与限制

CUDA 12.8、-O3、sm_80，A100 实机；GPU 上有其他任务。本次不是仿真周期结果。

先使用普通逐次 launch，再使用 CUDA Graph（100 次重复/批次，15 次随机顺序 trial）。三段单独回放时可获得稳定参考值，但其和与实际连续运行时间明显不同。因此没有把它们解释为融合 kernel 内部成本占比。

最终实验 fft_sequence_external 的单独回放中位数：

| 独立回放 | us/调用 |
|---|---:|
| shared bounds + HPWL | 7.59 |
| WA wirelength | 11.03 |
| pin gradient | 16.88 |

这些数值包含该独立回放的缓存/运行上下文，**不能直接相加预测组合耗时，也不能乘以前一次 profiling 的融合 kernel 占比来分摊 HPWL 时间**。

融合版和连续拆分序列受共享 GPU 影响波动明显。同一最终实验中，融合版 52.20–90.03 us，拆分序列 61.72–95.91 us。插入细粒度事件后，序列时间上升到 109.27–166.56 us，且阶段读数波动很大。因此序列内事件计时被判定为有明显扰动，不用于最终内部比例。

fft_sequence 是一次失败的计时试验：默认被 graph 捕获的 event 无法通过 cudaEventElapsedTime 取得有效间隔。日志保留；后续改为 cudaEventRecordExternal 后正常运行，但计时扰动仍然过大。

可信结论：三段计算已拆分并验证，主要数学工作分别是共享 bounds、指数加权线长和梯度。当前不提供原融合 kernel 的“精确内部百分比”。要获得该比例，需要隔离 GPU 条件下的进一步低扰动测量或验证后的指令级分析。

## 文件

- split_bench.cu：最终 CUDA Graph 与序列事件计时版本。
- split_bench_launchloop.cu：初始普通 launch 计时版本。
- extract_original.py：从原 XPlace 文件提取融合 kernel，不修改其计算函数体。
- export_snapshot.py：从真实捕获的 extension 调用导出输入和参考输出。
- results/hpwl_split/：原始 timings.csv、正确性报告与 GPU 使用情况。

远端编译命令：

```bash
cd /research/d7/ascstd/qkduan25/arc_hw
python3 experiments/hpwl_split/extract_original.py /research/d7/ascstd/qkduan25/Xplace/cpp_to_py/wa_wirelength_hpwl_cuda/wa_wirelength_hpwl_cuda_kernel.cu experiments/hpwl_split
/usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_80 -cudart shared experiments/hpwl_split/split_bench.cu -o bin/split_bench_graph
mkdir -p results/hpwl_split/new_run
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 bin/split_bench_graph data/hpwl_split/fft results/hpwl_split/new_run
```

## 三段顺序执行的模拟结果

使用 FlashGPU-Sim 的 SM90_H100 PTX 配置，核心频率 1500 MHz，配置 kernel launch latency 5500；每段 521 blocks × 128 threads。输入是上述完整 snapshot，三段顺序运行，中间数组保留。不包含 XPlace 其他 stages、CPU 和数据传输计时。模拟结果不代表 A100 实机时间，也不是原融合 kernel 内部耗时分解。

| Kernel | gpu_sim_cycle | 模型时间/μs | 顺序执行耗时占比 | 全局内存依赖等待采样占比 | 活跃 lane 比例 |
|---|---:|---:|---:|---:|---:|
| Bounds + HPWL | 28096 | 18.731 | 23.42% | 74.10% | 70.08% |
| WA wirelength | 39954 | 26.636 | 33.30% | 58.72% | 55.73% |
| Pin gradient | 51932 | 34.621 | 43.28% | 68.30% | 53.51% |

合计 119982 cycles，按模型频率换算 79.988 μs。等待比例由全 SM 累计 warp-scheduler counters 逐 kernel 取差分计算，各状态合计 100%；不是墙钟时间比例。SFU 依赖等待在 WA / gradient 中分别约 3.2% / 4.9%，不足以声称 exp 是主要瓶颈。全局内存依赖等待也不能单独证明 DRAM 带宽饱和。当前证据支持优先研究 gradient 的间接访存、依赖链和 net 度数不均引起的线程分歧；优化收益仍需后续对照实验。

数值验证：同一拆分 harness 原生 A100 输出与 XPlace snapshot 完全相同。模拟输出 HPWL 完全相同；node gradient 最大绝对误差 3.20375e-6；WA 最大绝对误差 0.000366211，66614 个坐标结果中 306 个超过初始 `2e-4 + 2e-4*abs(reference)` 阈值。该失败保留，没有宣称逐位一致。另报告以最大坐标处 4 个 FP32 ULP 为绝对预算的诊断检查（在发现严格检查失败后增加），全部通过。FP64 公式参考中，原生和模拟 WA 的最大绝对误差均为 0.000573957。完整数据在 numerical_audit.json。

无 trace 基线及三次按 kernel 选择的 trace：三段周期、指令数一致，最终输出逐元素一致。三个观测 warp 的 issue/complete、全局 load request/response 完整；普通寄存器 RAW 依赖经独立 PTX 回放校验（包含 16-bit mask 寄存器及前端消去的 bitcast 别名）；三份 Konata 文件均零 warning。Predicate/control 依赖和 store transaction 不在该 observer 的覆盖范围内。

本地结果目录 `results/split_sim/`；proj241 原始运行目录 `results/split_sim_checked/`。overview.png/pdf 是全局统计，warp_timeline.png/pdf 是各 kernel 的 SM0/warp0 观测，不代表全 GPU 时间线。三个 `trace_N/timeline.kanata` 可查看指令依赖、访存与等待事件。初次严格校验失败的日志保留在本地 initial_baseline / initial_trace_1，以及远端 results/split_sim/。

复现入口：`split_sim.cu`、`run_sim_checked.sh`；本地分析依次运行 `scripts/convert_split_trace.py`、`scripts/verify_split_dependencies.py`、`reference64.py`、`audit_outputs.py`、`analyze_sim.py`。最终运行仅修改 host 输出检查流程，三个 kernel 函数体与原先拆分版本一致。
