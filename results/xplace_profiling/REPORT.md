# XPlace 实际运行热点 profiling

> 覆盖率更新：GPU kernel 分类合计 100% 不等于端到端时间覆盖。加入 memcpy/memset 后，中期复跑未归属 GPU 活动 <0.1%；elapsed time 仍有约 29–32% 的主机间隙未解释。详见 [覆盖率审计](COVERAGE.md) 和完整 activity_details.csv。


## 结论

应把研究对象从独立 HPWL 扩展到实际 GP 路径：优先关注 DCT/FFT 场求解、融合 wirelength/gradient、density map accumulation，以及优化器和调度中的 reduction/逐元素运算。单独 density backward 在本轮中期样本中约占 2–3%，不能把整个 density 链路的成本都归给 backward。

三个设计均完成 GP → legalization → detailed placement，并写出最终 DEF；每个设计复跑一次。GPU 是 proj241 的 A100 80GB PCIe，这里是实机 profiling，不是之前的 H100 配置模拟。

## 方法和边界

- 直接调用组内现有 XPlace，未改写计算 kernel。Python 包装器只增加 record_function 标记、窗口采集和阶段边界同步；源目录没有被修改。
- 源目录：`/research/d7/ascstd/qkduan25/Xplace`；当前 HEAD `83de90c079c7a1e0db66c4de3850bfab321868bc`。加载的是现有已编译扩展，二进制 SHA256 见 binary_manifest.json；不把 HEAD 当作这些预编译文件的构建证明。
- PyTorch 2.9.1+cu128，CUDA 12.8；torch.profiler/Kineto/CUPTI 捕获实际 CUDA kernel。
- ISPD2015_fix 全设计，seed=42，deterministic=True，8 CPU threads，默认 GP/LG/DP。无 timing-driven、routing optimization；本次没有测 timing kernel。
- 首轮采样零起始 optimizer calls [20,40)、[200,220)、[500,520)，复跑采样 [200,220)。每个窗口均包含 20 次完整 optimizer step 及其后的 evaluator/scheduler；line search 可能额外调用 objective。
- 百分比的分母是窗口内 CUDA kernel duration 之和。按 CUDA launch correlation 找到 CPU launch，再按最内层命名范围归类，每个 kernel 只计一次。分类合计 100%，不是端到端 wall time 占比。
- 不把嵌套 record_function 的 CUDA total 相加；原始 operators_*.txt 仅供检查，最终统计使用 Chrome trace 中 cat=kernel 的实际事件。memcpy/memset 和 CPU 同步另列 summary.json。
- 完整 placement 跑到了结束，但详细 CUDA 采样仅覆盖 GP 的上述窗口，没有完整覆盖初始化/LG/DP。
- GPU 是共享设备；首轮有其他活跃任务，复跑开始前 GPU0 观察到 0% 利用率但没有独占锁。比例重复性可检查，绝对耗时及端到端性能不应当作隔离 benchmark。

## 中期窗口结果（复跑）

| 阶段 | FFT | DES | Matrix |
|---|---:|---:|---:|
| DCT/FFT 场变换（含前后处理） | 31.16% | 26.06% | 20.18% |
| Density accumulation | 3.42% | 9.10% | 7.81% |
| Density backward | 1.74% | 1.84% | 2.76% |
| Density normalization | 1.40% | 2.41% | 3.36% |
| 融合 wirelength/gradient/HPWL | 12.55% | 15.15% | 16.90% |
| 位置更新与步长计算 | 14.14% | 10.54% | 11.96% |
| 目标函数/评估/调度张量操作 | 35.59% | 34.90% | 37.02% |

![实机热点](figures/hotspots.png)

FFT/DES 的实际 density bins 为 128×128，Matrix 为 256×256（程序根据行数调整默认参数）。FFT/Matrix 在此配置下未生成 filler，DES 有 filler；这也影响密度累积次数。

## 具体 kernel 与优先级

| 路径 | 捕获到的 kernel/工作 | 解读 |
|---|---|---|
| DCT/FFT | regular_fft、regular_fft_c2r、DCT/IDCT 前后处理 | 稳定的高占比阶段；后续模拟 cuFFT 库 kernel 前须验证模拟器兼容性 |
| 融合线长 | wa_wirelength_masked_scale_hpwl_kernel、calc_node_grad_deterministic_cuda_kernel | 比独立 hpwl_cuda_kernel 更能代表当前 GP 热点 |
| 密度累积 | density_map_cuda_deterministic_forward_kernel、float/integer buffer 转换 | DES/Matrix 尤其值得关注；单独算法与原子更新行为适合做案例 |
| 密度梯度 | density_map_cuda_deterministic_backward_kernel | 确实执行，但此次样本占比低于 FFT 和密度累积 |
| 位置更新/步长 | add/mul/copy 与 NormTwo reduction | 不是一个独立“计算位置”kernel，应观察整个 Nesterov step，排除 objective 子调用 |
| 其他张量运算 | sum、NormOne、逐元素操作、evaluation/scheduler | 合计不可忽略；多次小 kernel 的融合/减少调用可能比只优化一个 kernel 更值得研究 |

完整 kernel 名、调用次数、总时间、平均时间见 kernel_hotspots.csv；跨阶段合并后的具体 kernel 排名见 kernel_totals.csv。

## 为什么不能只看早期或只看 HPWL

代码 src/calculator.py 在 enable_sample_force=True 时，每 20 次迭代才采样 density force，随后根据 force ratio 或迭代条件关闭采样。首轮早期 DCT/FFT 比例只有约 1.6–4.4%，中后期增至约 20–31%；仅抓开头会严重误判。

![阶段变化](figures/phase_changes.png)

本次采样的 GP 迭代没有独立 hpwl_cuda_kernel，走融合线长梯度与 HPWL 缓存路径。独立 HPWL 在精确 placement evaluation 中仍有用途，但不应把它当成本轮主循环的主热点。融合线长路径默认 net_mask 只保留 degree 2–100；之前独立 HPWL 包含超高扇出 net 的压力实验不能直接代表该路径。

## 验证与完整运行

| 设计 | optimizer steps | 最终 DP HPWL（日志精度） | 复跑分类最大偏差 |
|---|---:|---:|---:|
| fft | 642 | 2.024385E+06 | 1.02 percentage points |
| des | 709 | 5.629879E+06 | 0.38 percentage points |
| matrix | 734 | 1.049767E+07 | 0.30 percentage points |

6 次完整运行成功；每个设计两次的迭代数和日志中的最终 HPWL 一致。12 个采样窗口的所有 CUDA kernel 均关联到 launch。这里没有声称逐 bit 比较了两次完整 DEF。

## 复现和查看

脚本位于项目 profiling/；远端也有 scripts/profile_xplace.py。示例：

```bash
cd /research/d7/ascstd/qkduan25/arc_hw
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 /home/qkduan25/.conda/envs/gnn/bin/python -u scripts/profile_xplace.py \
  --xplace /research/d7/ascstd/qkduan25/Xplace --out results/profiling/new_fft \
  --windows 20:40,200:220,500:520 -- \
  --dataset_root /research/d7/ascstd/qkduan25/arc_hw/data/raw \
  --dataset ispd2015_fix --design_name mgc_fft_1 --num_threads 8 --seed 42 \
  --result_dir /research/d7/ascstd/qkduan25/arc_hw/results/profiling/new_fft/placement
```

iterations_*.json 是 Chrome/Perfetto trace；包含实际 GPU kernels、CUDA API 和带 ARC:: 前缀的 CPU 范围。完整 placement 输出保留在远端各运行目录的 placement/ 下；本地保留采样 trace、日志、元数据和汇总。
