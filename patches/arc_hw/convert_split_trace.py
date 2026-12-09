#!/usr/bin/env python3
import argparse,collections,json,pathlib,re,array
STATES=['selected','no_instruction','barrier','membar','wait_tma','wait_wgmma','wait_tcgen05','atomic','scoreboard_global_local','scoreboard_shared','scoreboard_tensor','scoreboard_sp_int','scoreboard_sfu','scoreboard_tma','scoreboard_other','math_pipe_throttle','mio_throttle','pipe_stall_other','not_selected']
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--input',required=True);a=p.parse_args();d=pathlib.Path(a.run);inp=pathlib.Path(a.input)
rows=[]
for line in (d/'events.tsv').read_text().splitlines():
 if not line or line.startswith('#'):continue
 c,e,sm,w,dyn,uid,pc,mask,x,y,k=line.split('\t');rows.append(dict(zip(['cycle','event','sm','warp','dyn','uid','pc','mask','a','b','kernel'],[int(c),e,*map(int,[sm,w,dyn,uid,pc,mask,x,y,k])])))
rows.sort(key=lambda e:e['cycle'])
issues={};completes={};requests={};responses={};deps=[];counts=collections.Counter();states=collections.Counter();errors=[];external=0
for r in rows:
 e=r['event'];u=r['uid'];counts[e]+=1
 if e=='ISSUE':
  if u in issues:errors.append('duplicate issue '+str(u))
  issues[u]=r
 elif e=='COMPLETE':completes[u]=max(r['cycle'],completes.get(u,0))
 elif e=='DEP':deps.append(r)
 elif e=='MEM_REQUEST':
  if r['a'] in requests:errors.append('duplicate request '+str(r['a']))
  requests[r['a']]=r
 elif e=='MEM_RESPONSE':responses[r['a']]=r
 elif e=='WARP_STATE':states[STATES[r['a']]]+=1
for uid,c in completes.items():
 if uid not in issues:external+=1
 elif c<issues[uid]['cycle']:errors.append('complete before issue')
for r in deps:
 if r['uid'] in issues and r['a'] in issues:
  if issues[r['a']]['cycle']>r['cycle']:errors.append('producer after consumer')
 else:external+=1
for req,r in responses.items():
 if req not in requests:external+=1
 elif r['cycle']<requests[req]['cycle']:errors.append('response before request')
# Group consecutive warp-state cycles into exact half-open intervals.
bywarp=collections.defaultdict(list)
for r in rows:
 if r['event']=='WARP_STATE':bywarp[(r['sm'],r['warp'],r['dyn'])].append(r)
intervals=[]
for key,rs in bywarp.items():
 last=None
 for r in rs:
  if last and last['reason']==STATES[r['a']] and last['end']==r['cycle']:last['end']+=1
  else:
   last={'sm':key[0],'warp':key[1],'dyn':key[2],'start':r['cycle'],'end':r['cycle']+1,'reason':STATES[r['a']]};intervals.append(last)
(d/'stall_intervals.json').write_text(json.dumps(intervals,indent=2))
labels={}
if (d/'issue_text.log').exists():
 for line in (d/'issue_text.log').read_text().splitlines():
  m=re.search(r'pc=0x([0-9a-f]+).*? \| (.*)',line)
  if m and (um:=re.search(r'uid=(\d+)',line)) and int(um[1]) in issues:labels[int(m[1],16)]=m[2].strip().replace('\t',' ')
from address_dependencies import recover
address_deps=recover(issues,labels,deps)
deps.extend(address_deps)
(d/'dependencies.json').write_text(json.dumps([dict(r,origin=r.get('origin','native_observer')) for r in deps],indent=2)+'\n')
ends_input=array.array('q');ends_input.frombytes((inp/'ends.bin').read_bytes());ids=list(range(len(ends_input)));manifest={'degrees':[b-a for a,b in zip([0]+list(ends_input[:-1]),ends_input)]}
# Keep stage lifetimes open until all memory observations have been emitted.
ends={u:completes.get(u,max(r['cycle'] for r in rows)) for u in issues}
for r in rows:
 if r['uid'] in ends:ends[r['uid']]=max(ends[r['uid']],r['cycle'])
items=[];idmap={u:i for i,u in enumerate(issues)};nextid=len(idmap)
for u,r in issues.items():
 i=idmap[u];first=r['a']*64+r['b']//2;netids=[ids[n] for n in range(first,min(first+16,len(ids)))];degree=manifest['degrees'][first:first+16];label=labels.get(r['pc'],'pc='+hex(r['pc']))
 recovered=[x['register'] for x in address_deps if x['uid']==u]
 if recovered:label+=' [PTX-replayed address RAW: '+','.join(sorted(set(recovered)))+']'
 label += ' [completion outside trace window]' if u not in completes else ''
 text=f"{label} active={r['mask'].bit_count()}/32 mask={r['mask']:08x} block={r['a']} nets={netids} degree={degree}"
 items.append((r['cycle'],0,f"I\t{i}\t{u}\t{r['dyn']}\nL\t{i}\t0\t{text}\nS\t{i}\t0\tX"))
 items.append((completes.get(u,ends[u])+1,2,f"E\t{i}\t0\tX"))
 items.append((ends[u]+1,3,f"R\t{i}\t{i}\t0"))
for r in deps:
 if r['uid'] in idmap and r['a'] in idmap:items.append((r['cycle'],1,f"W\t{idmap[r['uid']]}\t{idmap[r['a']]}\t0"))
for req,r in requests.items():
 if r['uid'] not in idmap:continue
 i=nextid;nextid+=1;end=responses.get(req,{}).get('cycle',ends[r['uid']]);label='MEM_REQUEST '+str(req)+' address='+hex(r['b']);label+=(' [response outside window or missing]' if req not in responses else '')
 items.append((r['cycle'],1,f"I\t{i}\t{req}\t{r['dyn']}\nL\t{i}\t0\t{label}\nS\t{i}\t0\tMemory\nW\t{i}\t{idmap[r['uid']]}\t0"));items.append((end+1,3,f"E\t{i}\t0\tMemory\nR\t{i}\t{i}\t0"))
for r in intervals:
 i=nextid;nextid+=1;items.append((r['start'],0,f"I\t{i}\t{i}\t{r['dyn']}\nL\t{i}\t0\tWarp state: {r['reason']}\nS\t{i}\t0\t{r['reason']}"));items.append((r['end'],2,f"E\t{i}\t0\t{r['reason']}\nR\t{i}\t{i}\t0"))
items.sort(key=lambda x:(x[0],x[1]));cycle=0
with (d/'timeline.kanata').open('w') as f:
 f.write('Kanata\t0004\nC=\t0\n')
 for c,_,text in items:
  if c>cycle:f.write(f'C\t{c-cycle}\n');cycle=c
  f.write(text+'\n')
util=sum(r['mask'].bit_count() for r in issues.values())/(32*len(issues)) if issues else 0
pcs=collections.defaultdict(list)
for r in issues.values():pcs[r['pc']].append(r)
perpc=[{'pc':hex(pc),'instruction':labels.get(pc,''),'issued':len(rs),'lane_utilization':sum(r['mask'].bit_count() for r in rs)/(32*len(rs))} for pc,rs in pcs.items()]
# Discover backward-branch loop spans from the simulator's decoded PTX guide.
loop_lines={}
for guide in d.glob('sass_ptxline/*/guide.input.ptx'):
 lines=guide.read_text().splitlines();targets={}
 for number,line in enumerate(lines,1):
  m=re.match(r'\s*(\$L[^:]+):',line)
  if m:targets[m[1]]=number
 spans=[]
 for number,line in enumerate(lines,1):
  m=re.search(r'\bbra\s+(\$L[^; ]+)',line)
  if m and m[1] in targets and targets[m[1]]<number:spans.append((targets[m[1]],number))
 loop_lines[str(guide.relative_to(d))]=spans
loop_pcs=set()
for pc,label in labels.items():
 m=re.search(r'\((sass_ptxline/[^:]+):(\d+)\)',label)
 if m and any(lo<=int(m[2])<=hi for lo,hi in loop_lines.get(m[1],[])):loop_pcs.add(pc)
loop_issues=[r for r in issues.values() if r['pc'] in loop_pcs]
loop_util=sum(r['mask'].bit_count() for r in loop_issues)/(32*len(loop_issues)) if loop_issues else None
summary={'reconstructed_address_dependencies':len(address_deps),'instructions':len(issues),'lane_utilization':util,'pin_loop_lane_utilization':loop_util,'pin_loop_instructions':len(loop_issues),'pin_loop_pcs':[hex(p) for p in sorted(loop_pcs)],'events':dict(counts),'warp_state_cycles':dict(states),'requests':len(requests),'responses':len(responses),'unmatched_requests':len(set(requests)-set(responses)),'external_references':external,'validation_errors':errors,'trace_bytes':(d/'events.tsv').stat().st_size,'per_pc':perpc}
(d/'trace_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='per_pc'}))
if errors:raise SystemExit(1)
