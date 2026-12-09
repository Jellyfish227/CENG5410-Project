import pathlib,json,struct,sys
import torch
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
m=json.loads((root/'manifest.json').read_text());r=next(x for x in m['records'] if x['kind']=='extension' and x['scope']=='wirelength');x=torch.load(root/r['file'],weights_only=False);args,kw=x['inputs']
print('CAPTURE',r['name'],[(tuple(t.shape),str(t.dtype)) if isinstance(t,torch.Tensor) else t for t in args],flush=True)
node_pos,pin2node,rel,node2pins,nodeends,pins,ends,mask,scale,gamma,det=args
pinpos=node_pos[pin2node]+rel
items={'pos':pinpos,'pins':pins,'ends':ends,'mask':mask,'scale':scale,'node2pins':node2pins,'nodeends':nodeends,'ref_wa':x['outputs'][0],'ref_nodegrad':x['outputs'][1],'ref_hpwl':x['outputs'][2]}
for n,t in items.items():(out/(n+'.bin')).write_bytes(t.contiguous().numpy().tobytes())
(out/'params.bin').write_bytes(struct.pack('<iiif',ends.numel(),pinpos.shape[0],nodeends.numel(),float(gamma)))
(out/'manifest.json').write_text(json.dumps({'source_record':r,'nets':ends.numel(),'pins':pinpos.shape[0],'nodes':nodeends.numel(),'gamma':float(gamma),'deterministic':det,'snapshot_iteration':m['iteration']},indent=2))
print('EXPORTED',out,flush=True)
