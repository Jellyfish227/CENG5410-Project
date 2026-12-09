#!/usr/bin/env python3
import pathlib,json,csv,re,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]/'results/profiling';F=R/'figures';F.mkdir(exist_ok=True)
rows=list(csv.DictReader((R/'category_hotspots.csv').open()));lookup={(r['design'],r['window'],r['category']):float(r['percent_kernel_time']) for r in rows}
designs=['fft','des','matrix'];win='iterations_200_220'
categories=['DCT/FFT transforms','Density accumulation','Density gradient','Density normalization','Wirelength + gradient + HPWL','Optimizer arithmetic / step size','Other tensor operations']
def val(d,w,c):
 if c=='Other tensor operations':return sum(lookup.get((d,w,x),0) for x in ['Objective tensor arithmetic','Evaluation tensor arithmetic','Scheduler tensor arithmetic','Other / unattributed'])
 return lookup.get((d,w,c),0)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(10,6));bottom=np.zeros(3);colors=['#2563a6','#e58f32','#b23c39','#e9bc6a','#218c74','#8056a1','#b9c3ce']
for c,color in zip(categories,colors):
 v=np.array([val(d+'_repeat',win,c) for d in designs]);ax.bar(np.arange(3),v,bottom=bottom,label=c,color=color,width=.62)
 for i,y in enumerate(v):
  if y>=6:ax.text(i,bottom[i]+y/2,f'{y:.1f}%',ha='center',va='center',color='white' if c!='Other tensor operations' else '#222',fontweight='bold')
 bottom+=v
ax.set_xticks(range(3),['FFT design\n128 x 128 bins','DES design\n128 x 128 bins','Matrix design\n256 x 256 bins']);ax.set_ylim(0,100);ax.set_ylabel('Share of summed CUDA kernel duration (%)');ax.set_title('Actual XPlace global-placement hotspots on A100\nIterations 200-219, repeat run',fontweight='bold');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,fontsize=9,frameon=False);fig.tight_layout(rect=[0,.12,1,1]);fig.savefig(F/'hotspots.png',dpi=170);fig.savefig(F/'hotspots.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4))
for d in designs:ax.plot([30,210,510],[val(d,f'iterations_{lo}_{hi}','DCT/FFT transforms') for lo,hi in [(20,40),(200,220),(500,520)]],marker='o',label=d)
ax.set_xticks([30,210,510],['20-39','200-219','500-519']);ax.set_xlabel('Captured optimizer iterations');ax.set_ylabel('DCT/FFT share of CUDA kernel time (%)');ax.set_title('Early density-force sampling hides spectral work');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(F/'phase_changes.png',dpi=170);plt.close(fig)
meta={d:json.loads((R/d/'metadata.json').read_text()) for d in designs+[d+'_repeat' for d in designs]}
checks=[]
for d in designs:
 for n in [d,d+'_repeat']:assert meta[n]['success'] and (R/n/'exit_code.txt').read_text().strip()=='0'
 assert meta[d]['optimizer_steps']==meta[d+'_repeat']['optimizer_steps']
 hpwl=[re.findall(r'After DP, HPWL: ([0-9.E+]+)',(R/n/'run.log').read_text())[-1] for n in [d,d+'_repeat']];assert hpwl[0]==hpwl[1]
 drift=max(abs(val(d,win,c)-val(d+'_repeat',win,c)) for c in categories)
 checks.append({'design':d,'both_full_runs_successful':True,'optimizer_steps':meta[d]['optimizer_steps'],'reported_dp_hpwl':hpwl[0],'repeat_category_max_difference_percentage_points':drift})
summary=json.loads((R/'summary.json').read_text());assert len(summary)==12 and all(x['unmatched_launches']==0 for x in summary)
for d,w in {(r['design'],r['window']) for r in rows}:assert abs(sum(val(d,w,c) for c in categories)-100)<1e-7
(R/'validation.json').write_text(json.dumps({'runs':checks,'captures':len(summary),'all_kernel_launches_correlated':True,'category_sums_percent':100},indent=2))
lines=['# XPlace 实际运行热点 profiling','', '## 结论','', '应把研究对象从独立 HPWL 扩展到实际 GP 路径：优先关注 DCT/FFT 场求解、融合 wirelength/gradient、density map accumulation，以及优化器和调度中的 reduction/逐元素运算。单独 density backward 在本轮中期样本中约占 2–3%，不能把整个 density 链路的成本都归给 backward。','', '三个设计均完成 GP → legalization → detailed placement，并写出最终 DEF；每个设计复跑一次。GPU 是 proj241 的 A100 80GB PCIe，这里是实机 profiling，不是之前的 H100 配置模拟。','', '## 方法和边界','', '- 直接调用组内现有 XPlace，未改写计算 kernel。Python 包装器只增加 record_function 标记、窗口采集和阶段边界同步；源目录没有被修改。',f"- 源目录：`{meta['fft']['xplace']}`；当前 HEAD `{meta['fft']['commit']}`。加载的是现有已编译扩展，二进制 SHA256 见 binary_manifest.json；不把 HEAD 当作这些预编译文件的构建证明。",f"- PyTorch {meta['fft']['torch']}，CUDA {meta['fft']['cuda']}；torch.profiler/Kineto/CUPTI 捕获实际 CUDA kernel。",'- ISPD2015_fix 全设计，seed=42，deterministic=True，8 CPU threads，默认 GP/LG/DP。无 timing-driven、routing optimization；本次没有测 timing kernel。','- 首轮采样零起始 optimizer calls [20,40)、[200,220)、[500,520)，复跑采样 [200,220)。每个窗口均包含 20 次完整 optimizer step 及其后的 evaluator/scheduler；line search 可能额外调用 objective。','- 百分比的分母是窗口内 CUDA kernel duration 之和。按 CUDA launch correlation 找到 CPU launch，再按最内层命名范围归类，每个 kernel 只计一次。分类合计 100%，不是端到端 wall time 占比。','- 不把嵌套 record_function 的 CUDA total 相加；原始 operators_*.txt 仅供检查，最终统计使用 Chrome trace 中 cat=kernel 的实际事件。memcpy/memset 和 CPU 同步另列 summary.json。','- 完整 placement 跑到了结束，但详细 CUDA 采样仅覆盖 GP 的上述窗口，没有完整覆盖初始化/LG/DP。','- GPU 是共享设备；首轮有其他活跃任务，复跑开始前 GPU0 观察到 0% 利用率但没有独占锁。比例重复性可检查，绝对耗时及端到端性能不应当作隔离 benchmark。','', '## 中期窗口结果（复跑）','', '| 阶段 | FFT | DES | Matrix |','|---|---:|---:|---:|']
cn=['DCT/FFT 场变换（含前后处理）','Density accumulation','Density backward','Density normalization','融合 wirelength/gradient/HPWL','位置更新与步长计算','目标函数/评估/调度张量操作']
for c,label in zip(categories,cn):lines.append('| '+label+' | '+' | '.join(f'{val(d+"_repeat",win,c):.2f}%' for d in designs)+' |')
lines+=['','![实机热点](figures/hotspots.png)','', 'FFT/DES 的实际 density bins 为 128×128，Matrix 为 256×256（程序根据行数调整默认参数）。FFT/Matrix 在此配置下未生成 filler，DES 有 filler；这也影响密度累积次数。','', '## 具体 kernel 与优先级','', '| 路径 | 捕获到的 kernel/工作 | 解读 |','|---|---|---|','| DCT/FFT | regular_fft、regular_fft_c2r、DCT/IDCT 前后处理 | 稳定的高占比阶段；后续模拟 cuFFT 库 kernel 前须验证模拟器兼容性 |','| 融合线长 | wa_wirelength_masked_scale_hpwl_kernel、calc_node_grad_deterministic_cuda_kernel | 比独立 hpwl_cuda_kernel 更能代表当前 GP 热点 |','| 密度累积 | density_map_cuda_deterministic_forward_kernel、float/integer buffer 转换 | DES/Matrix 尤其值得关注；单独算法与原子更新行为适合做案例 |','| 密度梯度 | density_map_cuda_deterministic_backward_kernel | 确实执行，但此次样本占比低于 FFT 和密度累积 |','| 位置更新/步长 | add/mul/copy 与 NormTwo reduction | 不是一个独立“计算位置”kernel，应观察整个 Nesterov step，排除 objective 子调用 |','| 其他张量运算 | sum、NormOne、逐元素操作、evaluation/scheduler | 合计不可忽略；多次小 kernel 的融合/减少调用可能比只优化一个 kernel 更值得研究 |','', '完整 kernel 名、调用次数、总时间、平均时间见 kernel_hotspots.csv；跨阶段合并后的具体 kernel 排名见 kernel_totals.csv。','', '## 为什么不能只看早期或只看 HPWL','', '代码 src/calculator.py 在 enable_sample_force=True 时，每 20 次迭代才采样 density force，随后根据 force ratio 或迭代条件关闭采样。首轮早期 DCT/FFT 比例只有约 1.6–4.4%，中后期增至约 20–31%；仅抓开头会严重误判。','', '![阶段变化](figures/phase_changes.png)','', '本次采样的 GP 迭代没有独立 hpwl_cuda_kernel，走融合线长梯度与 HPWL 缓存路径。独立 HPWL 在精确 placement evaluation 中仍有用途，但不应把它当成本轮主循环的主热点。融合线长路径默认 net_mask 只保留 degree 2–100；之前独立 HPWL 包含超高扇出 net 的压力实验不能直接代表该路径。','', '## 验证与完整运行','', '| 设计 | optimizer steps | 最终 DP HPWL（日志精度） | 复跑分类最大偏差 |','|---|---:|---:|---:|']
for x in checks:lines.append(f"| {x['design']} | {x['optimizer_steps']} | {x['reported_dp_hpwl']} | {x['repeat_category_max_difference_percentage_points']:.2f} percentage points |")
lines+=['','6 次完整运行成功；每个设计两次的迭代数和日志中的最终 HPWL 一致。12 个采样窗口的所有 CUDA kernel 均关联到 launch。这里没有声称逐 bit 比较了两次完整 DEF。','', '## 复现和查看','', '脚本位于项目 profiling/；远端也有 scripts/profile_xplace.py。示例：','', '```bash','cd /research/d7/ascstd/qkduan25/arc_hw','CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 /home/qkduan25/.conda/envs/gnn/bin/python -u scripts/profile_xplace.py \\','  --xplace /research/d7/ascstd/qkduan25/Xplace --out results/profiling/new_fft \\','  --windows 20:40,200:220,500:520 -- \\','  --dataset_root /research/d7/ascstd/qkduan25/arc_hw/data/raw \\','  --dataset ispd2015_fix --design_name mgc_fft_1 --num_threads 8 --seed 42 \\','  --result_dir /research/d7/ascstd/qkduan25/arc_hw/results/profiling/new_fft/placement','```','', 'iterations_*.json 是 Chrome/Perfetto trace；包含实际 GPU kernels、CUDA API 和带 ARC:: 前缀的 CPU 范围。完整 placement 输出保留在远端各运行目录的 placement/ 下；本地保留采样 trace、日志、元数据和汇总。','']
(R/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(checks,indent=2))
