#!/usr/bin/env python3
import pathlib,json,csv,collections,bisect,sys
root=pathlib.Path(sys.argv[1]);reports=[];all_kernel_rows=[];all_category_rows=[]
def category(scope,name):
 if scope.startswith('ARC::spectral/'):return 'DCT/FFT transforms'
 if scope=='ARC::density/backward':return 'Density gradient'
 if scope.startswith('ARC::density/forward'):return 'Density accumulation'
 if scope=='ARC::density/pre_normalize':return 'Density normalization'
 if scope.startswith('ARC::wirelength/'):return 'Wirelength + gradient + HPWL'
 if scope.startswith('ARC::hpwl/node_pos'):return 'Node-to-pin positions'
 if scope.startswith('ARC::hpwl/'):return 'Standalone HPWL'
 if scope=='ARC::objective':return 'Objective tensor arithmetic'
 if scope=='ARC::optimizer/step':return 'Optimizer arithmetic / step size'
 if scope=='ARC::evaluation':return 'Evaluation tensor arithmetic'
 if scope=='ARC::scheduler':return 'Scheduler tensor arithmetic'
 return 'Other / unattributed'
for path in sorted(root.glob('*/iterations_*.json')):
 events=json.loads(path.read_text())['traceEvents'];scopes=collections.defaultdict(list);launches={};external={}
 for e in events:
  if e.get('ph')!='X':continue
  if e.get('name','').startswith('ARC::'):scopes[(e['pid'],e['tid'])].append(e)
  if e.get('cat') in ['cuda_runtime','cuda_driver']:
   arg=e.get('args',{});c=arg.get('correlation');x=arg.get('External id')
   if c is not None:launches[c]=e
   if x is not None:external[x]=e
 for k in scopes:scopes[k].sort(key=lambda e:e['ts'])
 starts={k:[e['ts'] for e in v] for k,v in scopes.items()};counts=collections.Counter();dur=collections.Counter();groups=collections.Counter();groupcount=collections.Counter();scope_names=collections.Counter();kernel_events=[];unmatched=0
 for e in events:
  if e.get('cat')!='kernel':continue
  kernel_events.append(e);name=e['name'];arg=e.get('args',{});launch=launches.get(arg.get('correlation')) or external.get(arg.get('External id'));scope=''
  if launch:
   k=(launch['pid'],launch['tid']);t=launch['ts'];ss=scopes.get(k,[]);idx=bisect.bisect_right(starts.get(k,[]),t)
   for s in reversed(ss[:idx]):
    if s['ts']<=t<s['ts']+s.get('dur',0):scope=s['name'];break
  else:unmatched+=1
  cat=category(scope,name);dur[(name,cat)]+=e['dur'];counts[(name,cat)]+=1;groups[cat]+=e['dur'];groupcount[cat]+=1;scope_names[scope]+=1
 total=sum(dur.values());design=path.parent.name;window=path.stem;lo,hi=map(int,window.split('_')[1:]);n=hi-lo
 for (name,cat),us in dur.most_common():all_kernel_rows.append({'design':design,'window':window,'category':cat,'kernel':name,'calls':counts[(name,cat)],'total_ms':us/1000,'percent_kernel_time':100*us/total,'mean_us':us/counts[(name,cat)]})
 for cat,us in groups.most_common():all_category_rows.append({'design':design,'window':window,'category':cat,'calls':groupcount[cat],'total_ms':us/1000,'percent_kernel_time':100*us/total,'ms_per_iteration':us/1000/n})
 mem=[e for e in events if e.get('cat') in ['gpu_memcpy','gpu_memset']];sync=[e for e in events if e.get('cat')=='cuda_runtime' and 'Synchronize' in e['name']]
 reports.append({'design':design,'window':window,'iterations':n,'kernel_calls':len(kernel_events),'summed_kernel_ms':total/1000,'kernel_span_ms':(max(e['ts']+e['dur'] for e in kernel_events)-min(e['ts'] for e in kernel_events))/1000 if kernel_events else 0,'memory_activity_ms':sum(e.get('dur',0) for e in mem)/1000,'host_sync_api_ms':sum(e.get('dur',0) for e in sync)/1000,'unmatched_launches':unmatched,'scope_counts':scope_names})
 assert kernel_events,(path,'No CUDA kernels collected; profiling unavailable')
for name,rows in [('kernel_hotspots',all_kernel_rows),('category_hotspots',all_category_rows)]:
 if rows:
  with (root/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(root/'summary.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports,indent=2))

aggregated={}
for row in all_kernel_rows:
 key=(row['design'],row['window'],row['kernel'])
 if key not in aggregated:aggregated[key]={k:row[k] for k in ['design','window','kernel','calls','total_ms','percent_kernel_time']}
 else:
  for k in ['calls','total_ms','percent_kernel_time']:aggregated[key][k]+=row[k]
if aggregated:
 rows=sorted(aggregated.values(),key=lambda r:(r['design'],r['window'],-r['total_ms']))
 with (root/'kernel_totals.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert all(r['unmatched_launches']==0 for r in reports),'Missing CUDA launch correlations'
