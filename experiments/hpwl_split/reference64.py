import numpy as np,pathlib,json
p=pathlib.Path('data/hpwl_split/fft');o=pathlib.Path('results/split_sim')
pos=np.fromfile(p/'pos.bin',np.float32).reshape(-1,2).astype(float);pins=np.fromfile(p/'pins.bin',np.int64);ends=np.fromfile(p/'ends.bin',np.int64);mask=np.fromfile(p/'mask.bin',np.uint8);ig=float(np.float32(1)/np.fromfile(p/'params.bin',np.float32)[3]);wa=np.zeros((len(ends),2));g=np.zeros_like(pos)
a=0
for i,b in enumerate(ends):
 if mask[i] and b>a:
  ids=pins[a:b];x=pos[ids];ep=np.exp((x-x.max(axis=0))*ig);en=np.exp((x.min(axis=0)-x)*ig);pp=ep/ep.sum(axis=0);pn=en/en.sum(axis=0);s=(x*pp).sum(axis=0);t=(x*pn).sum(axis=0);wa[i]=s-t;g[ids]=pp*(1+ig*(x-s))-pn*(1-ig*(x-t))
 a=b
np.save(o/'wa_reference64.npy',wa.reshape(-1))
npins=np.fromfile(p/'node2pins.bin',np.int64);ne=np.fromfile(p/'nodeends.bin',np.int64);ng=np.zeros((len(ne),2));a=0
for i,b in enumerate(ne):ng[i]=g[npins[a:b]].sum(axis=0);a=b
np.save(o/'nodegrad_reference64.npy',ng.reshape(-1))
for field,ref in [('wa',wa.reshape(-1)),('nodegrad',ng.reshape(-1))]:
 orig=np.fromfile(p/('ref_'+field+'.bin'),np.float32);print(field,'native vs float64 max_abs',np.abs(orig-ref).max())
