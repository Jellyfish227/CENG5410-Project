#!/usr/bin/env python3
import json,re,pathlib,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=pathlib.Path('results/split_sim'); names=['Bounds + HPWL','WA wirelength','Pin gradient']
def parse(path):
 s=path.read_text(); blocks=re.split(r'^kernel_name = ',s,flags=re.M)[1:]; out=[];prev={}
 for name,b in zip(names,blocks):
  def val(key):return float(re.search(r'^'+key+r'\s*=\s*([\d.]+)',b,re.M)[1])
  w=b.split('Warp Stall Breakdown:\n')[1].split('Total warp-scheduler')[0]
  cumulative={k:int(v) for k,v in re.findall(r'^\s+(\w+)\s+(\d+)\s+[\d.]+%',w,re.M)}
  stalls={k:v-prev.get(k,0) for k,v in cumulative.items()}; assert min(stalls.values())>=0;prev=cumulative
  out.append(dict(name=name,cycles=int(val('gpu_sim_cycle')),instructions=int(val('gpu_sim_insn')),occupancy=val('gpu_occupancy'),stalls=stalls,stall_percent={k:100*v/sum(stalls.values()) for k,v in stalls.items()}))
 return out
stats=parse(root/'baseline/simulation.log');assert len(stats)==3
checks={}
for k in range(1,4):
 d=root/f'trace_{k}';t=parse(d/'simulation.log');assert [x['cycles'] for x in t]==[x['cycles'] for x in stats];assert [x['instructions'] for x in t]==[x['instructions'] for x in stats]
 checks[f'trace_{k}']=json.loads((d/'correctness.json').read_text())
 # Preserve strict-tolerance failures; numerical audit below records them explicitly.
 checks[f'trace_{k}']['trace']=json.loads((d/'trace_summary.json').read_text())
 ts=checks[f'trace_{k}']['trace'];assert not ts['validation_errors'] and ts['unmatched_requests']==0 and ts['external_references']==0
 assert ts['events']['ISSUE']==ts['events']['COMPLETE']
(root/'metrics.json').write_text(json.dumps({'stages':stats,'checks':checks,'stall_counter_scope':'cumulative simulator counters differenced per kernel; all SMs','timing':'reported gpu_sim_cycle / 1500 MHz; not native A100 measurement'},indent=2))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained'); colors=['#2878b5','#e99335','#44a27b'];cy=np.array([s['cycles'] for s in stats]); total=cy.sum()
a=axs[0,0];a.barh(names,cy/1000,color=colors);a.invert_yaxis();a.set_xlabel('Simulated core cycles (thousands)');a.set_title('A. Full-grid execution time')
for i,x in enumerate(cy):a.text(x/1000+0.5,i,f'{x:,}  ({x/total:.1%})',va='center',fontsize=10)
a.set_xlim(0,max(cy)/1000*1.38)
a=axs[0,1];a.bar(names,[s['instructions']/1e6 for s in stats],color=colors);a.set_ylabel('Executed thread instructions (millions)');a.set_title('B. Dynamic instruction work')
for i,s in enumerate(stats):a.text(i,s['instructions']/1e6,f"{s['instructions']/1e6:.2f}M",ha='center',va='bottom')
a=axs[1,0]; groups=[('Global-memory dependency',['SB_MemGlobal'],'#c95151'),('ALU dependency',['SB_SpInt'],'#e5a146'),('SFU dependency',['SB_Sfu'],'#9965ad'),('No instruction',['NoInstruction'],'#b3b9c1'),('Selected',['Selected'],'#4a9d78'),('Other',[], '#487eae')];left=np.zeros(3)
for label,keys,col in groups:
 vals=np.array([sum(s['stall_percent'].get(k,0) for k in keys) for s in stats]) if keys else 100-left
 a.barh(names,vals,left=left,label=label,color=col)
 for i,v in enumerate(vals):
  if v>=7:a.text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',fontsize=9,color='white' if col!='#b3b9c1' else 'black')
 left+=vals
a.invert_yaxis();a.set_xlim(0,100);a.set_xlabel('All-SM warp-scheduler samples (%)');a.set_title('C. Where warps wait (not elapsed-time fractions)');a.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,fontsize=9)
a=axs[1,1];util=[100*s['instructions']/(32*s['stalls']['Selected']) for s in stats];a.bar(names,util,color=colors);a.set_ylim(0,100);a.set_ylabel('Active lanes per issued instruction (%)');a.set_title('D. Whole-grid SIMD lane utilization')
for i,v in enumerate(util):a.text(i,v+2,f'{v:.1f}%',ha='center')
fig.suptitle('XPlace: three split kernels on a real placement snapshot',fontsize=17)
fig.supxlabel('ISPD2015 FFT circuit · iteration 200 · 33,307 nets · 104,385 pins · H100 PTX model\nEach kernel: 521 blocks × 128 threads. Sequential execution; intermediate arrays retained. Model results, not A100 timings.',fontsize=10)
fig.savefig(root/'overview.png',dpi=180);fig.savefig(root/'overview.pdf');plt.close(fig)
fig,axs=plt.subplots(3,1,figsize=(14,10),layout='constrained')
for k,a in enumerate(axs,1):
 d=root/f'trace_{k}';rs=[line.split() for line in (d/'events.tsv').read_text().splitlines() if line and not line.startswith('#')];iss=[r for r in rs if r[1]=='ISSUE'];comp={int(r[5]):int(r[0]) for r in rs if r[1]=='COMPLETE'}
 # Full lifetime of the first dynamic warp in the observed hardware slot.
 dyn=iss[0][4];sel=[r for r in iss if r[4]==dyn];base=int(sel[0][0]);t=[int(r[0])-base for r in sel];lanes=[int(r[7]).bit_count() for r in sel]
 a.scatter(t,lanes,s=8,c=colors[k-1],alpha=.75,label='Active lanes at instruction issue')
 intervals=json.loads((d/'stall_intervals.json').read_text())
 for r in intervals:
  if str(r['dyn'])!=dyn:continue
  color={'scoreboard_global_local':'#c95151','scoreboard_sp_int':'#e5a146','scoreboard_sfu':'#9965ad'}.get(r['reason'])
  if color:a.broken_barh([(r['start']-base,r['end']-r['start'])],(-4,3),facecolors=color)
 a.set_ylim(-5,34);a.set_yticks([0,8,16,24,32]);a.set_ylabel('Active lanes / 32');a.set_title(f'{names[k-1]} | SM 0, warp slot 0, dynamic warp {dyn} | {len(sel):,} issued instructions');a.set_xlabel('Cycles from this warp\'s first issue')
fig.suptitle('Instruction issue and dependency waits: one observed warp per kernel',fontsize=16)
fig.supxlabel('Dots: actual active-lane masks. Bottom strip: memory (red), ALU (orange), SFU (purple) dependency waits.\nRepresentative trace only; whole-GPU conclusions use the all-SM counters in the overview.',fontsize=10)
fig.savefig(root/'warp_timeline.png',dpi=180);fig.savefig(root/'warp_timeline.pdf');plt.close(fig)
print(json.dumps(stats,indent=2))
