"""Recover address-register RAW edges from decoded PTX and recorded lane masks.
Used for earlier observer traces which omitted simulator ar1/ar2 inputs.
Never changes raw events or assumes producers before the observation window.
"""
import re
REG=re.compile(r'%(?:rd|r|f)\d+\b')
def recover(issues,labels,deps):
 writers={};known={(r['uid'],r['a']) for r in deps};extra=[]
 for uid,r in issues.items():
  text=labels.get(r['pc'],'').split(') ',1)[-1].rstrip(';');text=re.sub(r'^@!?%p\d+\s+','',text)
  op,_,args=text.partition(' ');operands=args.split(',');dest=set()
  if not op.startswith(('st.','bra','ret','exit')):dest=set(REG.findall(operands[0]))
  addresses={reg for mem in re.findall(r'\[([^]]+)\]',args) for reg in REG.findall(mem)}
  key=(r['kernel'],r['sm'],r['dyn']);lanes=[i for i in range(32) if r['mask']>>i&1]
  for reg in sorted(addresses):
   for producer in sorted({writers[(*key,reg,lane)] for lane in lanes if (*key,reg,lane) in writers}):
    if (uid,producer) not in known:
     extra.append({**r,'event':'DEP','a':producer,'b':0,'register':reg,'origin':'PTX_address_replay'});known.add((uid,producer))
  for reg in dest:
   for lane in lanes:writers[(*key,reg,lane)]=uid
 return extra
