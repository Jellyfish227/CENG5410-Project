// Observer-only tracing for the standalone HPWL experiment. Single-host-thread runs.
#ifndef ARC_TRACE_H
#define ARC_TRACE_H
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <tuple>
#include "../abstract_hardware_model.h"
namespace arc {
inline unsigned long long env(const char*n,unsigned long long d){const char*v=getenv(n);return v?strtoull(v,nullptr,10):d;}
struct Trace {
 FILE* f=nullptr;unsigned sm=env("ARC_TRACE_SM",0),warp=env("ARC_TRACE_WARP",0),kernel=env("ARC_TRACE_KERNEL",1);
 unsigned long long begin=env("ARC_TRACE_BEGIN",0),end=env("ARC_TRACE_END",1000000);
 std::map<unsigned,unsigned> kernels;
 std::map<std::tuple<unsigned,unsigned,unsigned,unsigned,unsigned>,unsigned> writers;
 Trace(){const char*p=getenv("ARC_TRACE_FILE");if(p){f=fopen(p,"w");if(!f){perror(p);abort();}fprintf(f,"# cycle event sm warp dyn uid pc mask a b kernel\n");}}
 ~Trace(){if(f)fclose(f);}
 bool select(unsigned s,unsigned w,unsigned k)const{return f&&s==sm&&w==warp&&k==kernel;}
 void row(unsigned long long c,const char*e,unsigned s,unsigned w,unsigned dyn,unsigned uid,unsigned long long pc,unsigned long long mask,unsigned long long a,unsigned long long b,unsigned k){if(select(s,w,k)&&c>=begin&&c<=end)fprintf(f,"%llu\t%s\t%u\t%u\t%u\t%u\t%llu\t%llu\t%llu\t%llu\t%u\n",c,e,s,w,dyn,uid,pc,mask,a,b,k);}
 void issue(unsigned long long c,unsigned s,unsigned k,const warp_inst_t&i,unsigned block,unsigned tid){
 if(!select(s,i.warp_id(),k))return;
 unsigned uid=i.get_uid(),dyn=i.dynamic_warp_id();kernels[uid]=k;auto mask=i.get_active_mask();
 row(c,"ISSUE",s,i.warp_id(),dyn,uid,i.pc,mask.to_ullong(),block,tid,k);
 std::set<unsigned> reads,writes;
 for(unsigned r:i.in)if(r)reads.insert(r);for(unsigned r:i.extra_in)if(r)reads.insert(r);
 if(i.ar1>0)reads.insert(i.ar1);if(i.ar2>0)reads.insert(i.ar2);
 for(unsigned r:i.out)if(r)writes.insert(r);for(unsigned r:i.extra_out)if(r)writes.insert(r);
 // Ordinary register RAW dataflow, per lane. Predicate/control edges are excluded.
 for(unsigned r:reads){std::set<unsigned> producers;for(unsigned l=0;l<32;l++)if(mask.test(l)){auto key=std::make_tuple(k,s,dyn,r,l);auto p=writers.find(key);if(p!=writers.end())producers.insert(p->second);}for(auto p:producers)row(c,"DEP",s,i.warp_id(),dyn,uid,i.pc,mask.to_ullong(),p,r,k);}
 for(unsigned r:writes)for(unsigned l=0;l<32;l++)if(mask.test(l))writers[std::make_tuple(k,s,dyn,r,l)]=uid;
 }
 void inst(unsigned long long c,const char*e,unsigned s,const warp_inst_t&i,unsigned long long a=0,unsigned long long b=0){if(!f)return;auto it=kernels.find(i.get_uid());if(it==kernels.end())return;row(c,e,s,i.warp_id(),i.dynamic_warp_id(),i.get_uid(),i.pc,i.get_active_mask().to_ullong(),a,b,it->second);}
};
inline Trace& trace(){static Trace t;return t;}
}
#endif
