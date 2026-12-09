#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define CK(x) do{auto err=(x);if(err!=cudaSuccess)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(err));}while(0)
// Same contiguous accessor layout and 32-bit indexing as PackedTensorAccessor32.
namespace torch {
template<class T>struct RestrictPtrTraits{using PtrType=T* __restrict__;};
template<class T,int N,template<class>class P>struct PackedTensorAccessor32;
template<class T,template<class>class P>struct PackedTensorAccessor32<T,1,P>{typename P<T>::PtrType data;int sizes[1],strides[1];__device__ T&operator[](int i)const{return data[i*strides[0]];}};
template<class T,template<class>class P>struct PackedTensorAccessor32<T,2,P>{typename P<T>::PtrType data;int sizes[2],strides[2];__device__ PackedTensorAccessor32<T,1,P>operator[](int i)const{return {data+i*strides[0],{sizes[1]},{strides[1]}};}};
}
#include "original_fused.cuh"
__global__ void split_bounds(const float*pos,const int64_t*pins,const int64_t*ends,const bool*mask,const float*scale,float*lo,float*hi,float*hpwl,int n){
 int j=blockIdx.x*blockDim.x+threadIdx.x,i=j>>1,c=j&1;
 if(i<n&&mask[i]){int64_t a=i?ends[i-1]:0,b=ends[i];if(a!=b){float l=pos[2*pins[a]+c],h=l;
 for(int64_t k=a+1;k<b;k++){float x=pos[2*pins[k]+c];l=min(x,l);h=max(x,h);}lo[j]=l;hi[j]=h;hpwl[j]=round((h-l)*scale[c]);}}
}
__global__ void split_wa(const float*pos,const int64_t*pins,const int64_t*ends,const bool*mask,const float*lo,const float*hi,float*ivp,float*ivn,float*sp,float*sn,float*wa,int n,float ig){
 int j=blockIdx.x*blockDim.x+threadIdx.x,i=j>>1,c=j&1;
 if(i<n&&mask[i]){int64_t a=i?ends[i-1]:0,b=ends[i];if(a!=b){float sxp=0,sxn=0,ep=0,en=0;
 for(int64_t k=a;k<b;k++){float x=pos[2*pins[k]+c];float p=exp((x-hi[j])*ig),q=exp((lo[j]-x)*ig);sxp+=x*p;sxn+=x*q;ep+=p;en+=q;}
 float ip=1/ep,in=1/en,s=sxp*ip,t=sxn*in;ivp[j]=ip;ivn[j]=in;sp[j]=s;sn[j]=t;wa[j]=s-t;}}
}
__global__ void split_gradient(const float*pos,const int64_t*pins,const int64_t*ends,const bool*mask,const float*lo,const float*hi,const float*ivp,const float*ivn,const float*sp,const float*sn,float*grad,int n,float ig){
 int j=blockIdx.x*blockDim.x+threadIdx.x,i=j>>1,c=j&1;
 if(i<n&&mask[i]){int64_t a=i?ends[i-1]:0,b=ends[i];if(a!=b){float ip=ivp[j],in=ivn[j];float xc=ig*ip,nc=-ig*in,gc=(1-ig*sp[j])*ip,gn=(1+ig*sn[j])*in;
 for(int64_t k=a;k<b;k++){int64_t p=pins[k];float x=pos[2*p+c];float ep=exp((x-hi[j])*ig),en=exp((lo[j]-x)*ig);grad[2*p+c]=(gc+xc*x)*ep-(gn+nc*x)*en;}}}
}
template<class T>std::vector<T>read(std::string p){std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error(p);auto bytes=f.tellg();if(bytes<0||bytes%sizeof(T))throw std::runtime_error("bad file "+p);std::vector<T>x(bytes/sizeof(T));f.seekg(0);f.read((char*)x.data(),bytes);return x;}
template<class T>T*device(const std::vector<T>&x){T*p;CK(cudaMalloc(&p,std::max(size_t(1),x.size()*sizeof(T))));CK(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
float*zero(int n){float*p;CK(cudaMalloc(&p,n*4));CK(cudaMemset(p,0,n*4));return p;}
std::vector<float>host(float*p,int n){std::vector<float>x(n);CK(cudaMemcpy(x.data(),p,n*4,cudaMemcpyDeviceToHost));return x;}
template<class T>auto a1(T*p,int n){return torch::PackedTensorAccessor32<T,1,torch::RestrictPtrTraits>{p,{n},{1}};}
template<class T>auto a2(T*p,int n){return torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits>{p,{n,2},{2,1}};}
struct Diff{double maxabs=0,maxscaled=0;int failed=0;};
Diff compare(const std::vector<float>&a,const std::vector<float>&b,double atol=2e-4,double rtol=2e-4){if(a.size()!=b.size())throw std::runtime_error("size mismatch");Diff d;for(int i=0;i<a.size();i++){double e=std::abs(double(a[i])-b[i]),tol=atol+rtol*std::abs(b[i]);d.maxabs=std::max(d.maxabs,e);d.maxscaled=std::max(d.maxscaled,e/tol);d.failed+=!std::isfinite(a[i])||e>tol;}return d;}
void printdiff(std::ofstream&f,std::string name,Diff d,bool comma=true){f<<'"'<<name<<"\":{\"max_abs\":"<<d.maxabs<<",\"max_scaled\":"<<d.maxscaled<<",\"failed\":"<<d.failed<<"}"<<(comma?",\n":"\n");if(d.failed)throw std::runtime_error(name+" mismatch");}
int main(int argc,char**argv){try{if(argc!=3)throw std::runtime_error("Usage: split_bench INPUT OUTPUT");std::string in=argv[1],out=argv[2];auto pos=read<float>(in+"/pos.bin"),scale=read<float>(in+"/scale.bin");auto pins=read<int64_t>(in+"/pins.bin"),ends=read<int64_t>(in+"/ends.bin"),np=read<int64_t>(in+"/node2pins.bin"),ne=read<int64_t>(in+"/nodeends.bin");auto mask=read<uint8_t>(in+"/mask.bin");auto params=read<float>(in+"/params.bin");float ig=1/params[3];int n=ends.size(),p=pos.size()/2,z=2*n;
 auto dp=device(pos),ds=device(scale);auto di=device(pins),de=device(ends);bool*dm=(bool*)device(mask);float*fw=zero(z),*fh=zero(z),*fg=zero(2*p),*sw=zero(z),*sh=zero(z),*sg=zero(2*p),*lo=zero(z),*hi=zero(z),*ip=zero(z),*im=zero(z),*sp=zero(z),*sn=zero(z);int blocks=(z+127)/128;cudaStream_t stream;CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 auto launch=[&](int kind){if(kind==0)wa_wirelength_masked_scale_hpwl_kernel<<<blocks,128,0,stream>>>(a2(dp,p),a1(di,pins.size()),a1(de,n),a1(dm,n),a1(ds,2),a2(fw,n),a2(fh,n),a2(fg,p),n,ig);if(kind==1||kind==4)split_bounds<<<blocks,128,0,stream>>>(dp,di,de,dm,ds,lo,hi,sh,n);if(kind==2||kind==4)split_wa<<<blocks,128,0,stream>>>(dp,di,de,dm,lo,hi,ip,im,sp,sn,sw,n,ig);if(kind==3||kind==4)split_gradient<<<blocks,128,0,stream>>>(dp,di,de,dm,lo,hi,ip,im,sp,sn,sg,n,ig);};
 launch(0);launch(4);CK(cudaGetLastError());CK(cudaDeviceSynchronize());auto fullw=host(fw,z),fullh=host(fh,z),fullg=host(fg,2*p);auto splitw=host(sw,z),splith=host(sh,z),splitg=host(sg,2*p);
 std::vector<float>nodegrad(ne.size()*2,0);int64_t start=0;for(int i=0;i<ne.size();i++){for(int c=0;c<2;c++)for(int64_t k=start;k<ne[i];k++)nodegrad[2*i+c]+=fullg[2*np[k]+c];start=ne[i];}
 std::ofstream check(out+"/correctness.json");check<<std::setprecision(12)<<"{\n";printdiff(check,"fused_vs_original_wa",compare(fullw,read<float>(in+"/ref_wa.bin")));printdiff(check,"fused_vs_original_hpwl",compare(fullh,read<float>(in+"/ref_hpwl.bin"),0,0));printdiff(check,"fused_vs_original_nodegrad",compare(nodegrad,read<float>(in+"/ref_nodegrad.bin")));printdiff(check,"split_vs_fused_wa",compare(splitw,fullw));printdiff(check,"split_vs_fused_hpwl",compare(splith,fullh,0,0));printdiff(check,"split_vs_fused_pingrad",compare(splitg,fullg),false);check<<"}\n";check.close();
 for(int t=0;t<50;t++)launch(t%5);CK(cudaDeviceSynchronize());cudaEvent_t begin,end;CK(cudaEventCreate(&begin));CK(cudaEventCreate(&end));cudaGraph_t graphs[5];cudaGraphExec_t executions[5];for(int k=0;k<5;k++){CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));for(int rep=0;rep<100;rep++)launch(k);CK(cudaStreamEndCapture(stream,&graphs[k]));CK(cudaGraphInstantiate(&executions[k],graphs[k],nullptr,nullptr,0));CK(cudaGraphLaunch(executions[k],stream));}CK(cudaStreamSynchronize(stream));std::mt19937 rng(42);std::vector<int>order={0,1,2,3,4};const char*names[]={"fused_original_body","bounds_and_hpwl","wa_wirelength","pin_gradient","split_sequence"};std::ofstream f(out+"/timings.csv");f<<"trial,variant,repetitions,us_per_call\n"<<std::setprecision(10);
 for(int trial=0;trial<15;trial++){std::shuffle(order.begin(),order.end(),rng);for(int k:order){CK(cudaEventRecord(begin,stream));CK(cudaGraphLaunch(executions[k],stream));CK(cudaEventRecord(end,stream));CK(cudaEventSynchronize(end));float ms;CK(cudaEventElapsedTime(&ms,begin,end));f<<trial<<','<<names[k]<<",100,"<<ms*10<<'\n';}}

 // Measure each phase in its real split-sequence context, with explicit event overhead control.
 std::vector<cudaEvent_t> phase_events(400);for(auto &e:phase_events)CK(cudaEventCreate(&e));cudaGraph_t pg;cudaGraphExec_t pe;
 CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
 for(int rep=0;rep<100;rep++){CK(cudaEventRecordWithFlags(phase_events[4*rep],stream,cudaEventRecordExternal));launch(1);CK(cudaEventRecordWithFlags(phase_events[4*rep+1],stream,cudaEventRecordExternal));launch(2);CK(cudaEventRecordWithFlags(phase_events[4*rep+2],stream,cudaEventRecordExternal));launch(3);CK(cudaEventRecordWithFlags(phase_events[4*rep+3],stream,cudaEventRecordExternal));}
 CK(cudaStreamEndCapture(stream,&pg));CK(cudaGraphInstantiate(&pe,pg,nullptr,nullptr,0));CK(cudaGraphLaunch(pe,stream));CK(cudaStreamSynchronize(stream));
 const char*phase_names[]={"sequence_bounds_hpwl","sequence_wa","sequence_gradient"};
 for(int trial=0;trial<15;trial++){CK(cudaEventRecord(begin,stream));CK(cudaGraphLaunch(pe,stream));CK(cudaEventRecord(end,stream));CK(cudaEventSynchronize(end));float ms;CK(cudaEventElapsedTime(&ms,begin,end));f<<trial<<",instrumented_split_sequence,100,"<<ms*10<<'\n';
 for(int phase=0;phase<3;phase++){double sum=0;for(int rep=0;rep<100;rep++){CK(cudaEventElapsedTime(&ms,phase_events[4*rep+phase],phase_events[4*rep+phase+1]));sum+=ms;}f<<trial<<','<<phase_names[phase]<<",100,"<<sum*10<<'\n';}}
 std::cout<<"SPLIT_CHECK PASS nets="<<n<<" pins="<<p<<" blocks="<<blocks<<"\n";return 0;
}catch(std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}
