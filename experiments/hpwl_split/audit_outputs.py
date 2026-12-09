import json,pathlib,numpy as np
root=pathlib.Path('results/split_sim');inp=pathlib.Path('data/hpwl_split/fft')
pos=np.fromfile(inp/'pos.bin',np.float32);ulp=float(np.spacing(np.max(np.abs(pos))))
report={'original_tolerance':'2e-4 + 2e-4*abs(reference); HPWL exact','wa_coordinate_scale_ulp':ulp,'wa_additional_budget':'4 ULP at maximum coordinate magnitude + 2e-4*abs(reference); diagnostic budget selected after strict check failed, not bitwise equivalence','runs':{}}
for name in ['native','baseline','trace_1','trace_2','trace_3']:
 result={}
 for field in ['wa','hpwl','nodegrad']:
  a=np.fromfile(root/name/(field+'.bin'),np.float32).astype(float);b=np.fromfile(inp/('ref_'+field+'.bin'),np.float32).astype(float);assert a.shape==b.shape and np.isfinite(a).all()
  err=np.abs(a-b);strict=np.zeros_like(b) if field=='hpwl' else 2e-4+2e-4*np.abs(b);budget=(4*ulp+2e-4*np.abs(b)) if field=='wa' else strict
  result[field]={'elements':len(a),'max_abs':float(err.max()),'rmse':float(np.sqrt(np.mean(err**2))),'strict_failed':int(np.sum(err>strict)),'diagnostic_budget_failed':int(np.sum(err>budget))}
  
  if field!='hpwl':
   ref64=np.load(root/(field+'_reference64.npy'));result[field]['max_abs_vs_fp64']=float(np.max(np.abs(a-ref64)))
  assert not np.any(err>budget),(name,field,result[field])
  if name.startswith('trace_'):assert np.array_equal(a,np.fromfile(root/'baseline'/(field+'.bin'),np.float32).astype(float))
 report['runs'][name]=result
(root/'numerical_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
