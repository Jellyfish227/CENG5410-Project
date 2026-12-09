#!/usr/bin/env python3
"""Audit GPU activity accounting separately from elapsed-window coverage."""
import pathlib,json,csv,collections,bisect,heapq
ROOT=pathlib.Path(__file__).resolve().parents[1];R=ROOT/'results/profiling';reports=[];details=[];walls=[]
for path in sorted(R.glob('*/iterations_*.json')):
 es=json.loads(path.read_text())['traceEvents'];es=[e for e in es if e.get('ph')=='X' and e.get('dur',0)>0]
 scopes=collections.defaultdict(list);launch={};ops={}
 for e in es:
  if e.get('cat')=='user_annotation' and e['name'].startswith('ARC::') and not e['name'].startswith('ARC::phase'):scopes[(e['pid'],e['tid'])].append(e)
  if e.get('cat') in ('cuda_runtime','cuda_driver') and 'correlation' in e.get('args',{}):launch[e['args']['correlation']]=e
  if e.get('cat')=='cpu_op' and 'External id' in e.get('args',{}):ops[e['args']['External id']]=e['name']
 for k in scopes:scopes[k].sort(key=lambda e:e['ts'])
 starts={k:[e['ts'] for e in ss] for k,ss in scopes.items()}
 gpu=[e for e in es if e.get('cat') in ['kernel','gpu_memcpy','gpu_memset']];total=sum(e['dur'] for e in gpu);group=collections.Counter();count=collections.Counter();unknown=0
 for e in gpu:
  l=launch.get(e.get('args',{}).get('correlation'));scope='';op=ops.get(e.get('args',{}).get('External id'),'custom CUDA / no ATen operator')
  if l:
   key=(l['pid'],l['tid']);t=l['ts'];ss=scopes.get(key,[])
   for s in reversed(ss[:bisect.bisect_right(starts.get(key,[]),t)]):
    if t<s['ts']+s['dur']:scope=s['name'].removeprefix('ARC::');break
  if not scope:unknown+=e['dur'];scope='UNATTRIBUTED'
  key=(e['cat'],scope,op,e['name']);group[key]+=e['dur'];count[key]+=1
 design=path.parent.name;window=path.stem
 for key,us in group.most_common():details.append(dict(design=design,window=window,activity=key[0],scope=key[1],operator=key[2],name=key[3],calls=count[key],ms=us/1000,percent_gpu_activity=100*us/total))
 # Disjoint elapsed-time partition. GPU wins over overlapping host activity;
 # remaining CUDA API and CPU-op intervals are observed, not additive wall timers.
 scope_events=[s for ss in scopes.values() for s in ss];lo=min(s['ts'] for s in scope_events);hi=max(max(s['ts']+s['dur'] for s in scope_events),max(e['ts']+e['dur'] for e in gpu));bounds=[]
 for idx,e in enumerate(es):
  c=e.get('cat');label=None;prio=9
  if c=='kernel':label='GPU kernel active';prio=0
  elif c in ('gpu_memcpy','gpu_memset'):label='GPU copy/set active';prio=1
  elif c in ('cuda_runtime','cuda_driver'):label='Host CUDA API, no observed GPU activity';prio=2
  elif c=='cpu_op':label='Host CPU operator, no observed GPU/CUDA activity';prio=3
  if label:
   a=max(lo,e['ts']);b=min(hi,e['ts']+e['dur'])
   if b>a:bounds.extend([(a,1,idx,prio,label),(b,0,idx,prio,label)])
 bounds.sort();active=set();heap=[];tot=collections.Counter();prev=lo;i=0
 while i<len(bounds):
  t=bounds[i][0]
  while heap and heap[0][1] not in active:heapq.heappop(heap)
  label=heap[0][2] if heap else 'UNRESOLVED host gaps / Python / profiler / scheduling'
  tot[label]+=t-prev
  while i<len(bounds) and bounds[i][0]==t:
   _,begin,idx,prio,label=bounds[i]
   if begin:active.add(idx);heapq.heappush(heap,(prio,idx,label))
   else:active.discard(idx)
   i+=1
  prev=t
 tot['UNRESOLVED host gaps / Python / profiler / scheduling']+=hi-prev
 assert abs(sum(tot.values())-(hi-lo))<.01
 for label,us in tot.items():walls.append(dict(design=design,window=window,category=label,ms=us/1000,percent_elapsed=100*us/(hi-lo)))
 reports.append(dict(design=design,window=window,kernel_ms=sum(e['dur'] for e in gpu if e['cat']=='kernel')/1000,copy_set_ms=sum(e['dur'] for e in gpu if e['cat']!='kernel')/1000,total_gpu_activity_ms=total/1000,unattributed_gpu_percent=100*unknown/total,elapsed_window_ms=(hi-lo)/1000,unresolved_elapsed_percent=100*tot['UNRESOLVED host gaps / Python / profiler / scheduling']/(hi-lo),gpu_under_3_percent=unknown/total<.03,elapsed_under_3_percent=tot['UNRESOLVED host gaps / Python / profiler / scheduling']/(hi-lo)<.03))
for name,rows in [('activity_details',details),('elapsed_coverage',walls),('coverage_audit',reports)]:
 with (R/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(R/'coverage_audit.json').write_text(json.dumps(reports,indent=2))
# Split formerly compressed tensor-operation bucket by actual CPU operator.
agg=collections.Counter()
for x in details:
 if x['activity']=='kernel' and x['scope'] in ['objective','evaluation','scheduler']:
  agg[(x['design'],x['window'],x['scope'],x['operator'])]+=x['ms']
with (R/'tensor_operator_breakdown.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['design','window','scope','operator','kernel_ms'])
 for key,ms in sorted(agg.items(),key=lambda x:(x[0][0],x[0][1],-x[1])):w.writerow([*key,ms])
for r in reports:
 if r['design'].endswith('_repeat'):print(json.dumps(r))
