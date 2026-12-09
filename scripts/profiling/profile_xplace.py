#!/usr/bin/env python3
"""Profile unmodified XPlace execution with bounded CUPTI windows and named scopes."""
import argparse,pathlib,sys,os,time,json,functools,subprocess,hashlib,importlib
p=argparse.ArgumentParser();p.add_argument('--xplace',required=True);p.add_argument('--out',required=True);p.add_argument('--windows',default='20:40,200:220,800:820');a,args=p.parse_known_args();args=args[1:] if args[:1]==['--'] else args
root=pathlib.Path(a.xplace).resolve();out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);os.chdir(root);sys.path.insert(0,str(root))
print("ARC_IMPORT torch",flush=True)
import torch
print("ARC_IMPORT XPlace",flush=True)
import main
print("ARC_IMPORT complete",flush=True)
import cpp_to_py
from torch.profiler import profile,ProfilerActivity,record_function
windows=[tuple(map(int,x.split(':'))) for x in a.windows.split(',') if x];captures=[];state={'step':0,'prof':None,'window':None};start=time.perf_counter()
def scoped(obj,name,tag):
 if not hasattr(obj,name):return
 old=getattr(obj,name)
 @functools.wraps(old)
 def wrapped(*x,**kw):
  with record_function('ARC::'+tag):return old(*x,**kw)
 setattr(obj,name,wrapped)
for name in ['pre_normalize','forward','forward_naive','backward']:
 scoped(cpp_to_py.density_map_cuda,name,'density/'+name)
for name in ['dct2_fft2','idct2_fft2','idct_idxst','idxst_idct']:
 scoped(cpp_to_py.dct_cuda,name,'spectral/'+name)
for name in ['merged_forward_backward_with_masked_scale_hpwl','masked_scale_hpwl_sum']:
 scoped(cpp_to_py.wa_wirelength_hpwl_cuda,name,'wirelength/'+name)
for name in ['hpwl','node_pos_to_pin_pos']:scoped(cpp_to_py.hpwl_cuda,name,'hpwl/'+name)
# Wrap the actual Python optimizer; nesting retains separation of gradient work.
opt=importlib.import_module('src.nesterov_optimizer').NesterovOptimizer;original_step=opt.step
phase_times=[]
def finish_capture():
 prof=state['prof']
 if prof is None:return
 torch.cuda.synchronize();prof.stop();lo,hi=state['window'];file=out/f'iterations_{lo}_{state["step"]}.json';prof.export_chrome_trace(str(file));captures.append({'start':lo,'stop':state['step'],'file':str(file)})
 (out/f'operators_{lo}.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=80))
 state['prof']=None;state['window']=None
 print('ARC_CAPTURE',file,flush=True)
def step(self,*x,**kw):
 n=state['step']
 if state['prof'] is not None and n==state['window'][1]:finish_capture()
 for lo,hi in windows:
  if n==lo:
   torch.cuda.synchronize();state['window']=(lo,hi);state['prof']=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,with_stack=False,profile_memory=False);state['prof'].start()
 closure=x[0] if x else kw['closure']
 def objective(*cx,**ck):
  with record_function('ARC::objective'):return closure(*cx,**ck)
 with record_function('ARC::optimizer/step'):result=original_step(self,objective)
 state['step']+=1
 return result
opt.step=step
# Phase timing uses existing algorithm synchronizations plus boundary synchronization.
mod=importlib.import_module('src.run_placement_nesterov')
scoped(mod,'fast_evaluator','evaluation')
scoped(importlib.import_module('src.param_scheduler').ParamScheduler,'step','scheduler')
for name in ['global_placement_main','detail_placement_main']:
 old=getattr(mod,name)
 def phase(*x,_old=old,_name=name,**kw):
  torch.cuda.synchronize();t=time.perf_counter()
  with record_function('ARC::phase/'+_name):result=_old(*x,**kw)
  torch.cuda.synchronize();phase_times.append({'phase':_name,'wall_seconds':time.perf_counter()-t});return result
 setattr(mod,name,phase)
metadata={'xplace':str(root),'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'args':args,'windows_requested':windows,'pid':os.getpid(),'source_hashes':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['main.py','src/run_placement_nesterov.py','src/core/electronic_density_layer.py','src/nesterov_optimizer.py']},'gpu_environment':subprocess.check_output(['nvidia-smi'],text=True),'shared_gpu':True}
(out/'metadata.json').write_text(json.dumps(metadata,indent=2));sys.argv=[str(root/'main.py'),*args]
try:
 main.main();metadata['success']=True
except BaseException as ex:
 metadata['success']=False;metadata['error']=repr(ex);raise
finally:
 finish_capture();metadata.update(optimizer_steps=state['step'],captures=captures,phase_times=phase_times,wall_seconds=time.perf_counter()-start);(out/'metadata.json').write_text(json.dumps(metadata,indent=2))
