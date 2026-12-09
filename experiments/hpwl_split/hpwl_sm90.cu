// Standalone adaptation of cuhk-eda/Xplace hpwl_cuda_kernel.cu (BSD-3-Clause).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <iomanip>
#define CUDA_OK(call) do { auto e=(call); if(e!=cudaSuccess) {std::cerr<<#call<<": "<<cudaGetErrorString(e)<<"\n"; return 2;} } while(0)
__global__ void hpwl_kernel(const float* pos,const int64_t* pins,const int64_t* ends,float* out,int nets){
 int index=blockIdx.x*blockDim.x+threadIdx.x, i=index>>1, c=index&1;
 if(i<nets){int64_t start=i?ends[i-1]:0,end=ends[i];out[2*i+c]=0;
 if(end!=start){int64_t p=pins[start];float lo=pos[2*p+c],hi=lo;
 for(int64_t j=start+1;j<end;j++){float x=pos[2*pins[j]+c];lo=min(x,lo);hi=max(x,hi);}out[2*i+c]=fabsf(hi-lo);}}
}
template<class T> std::vector<T> read(const std::string& path){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("Cannot read "+path);auto n=f.tellg();if(n<0||n%sizeof(T))throw std::runtime_error("Invalid array "+path);std::vector<T> a(n/sizeof(T));f.seekg(0);f.read((char*)a.data(),n);if(!f)throw std::runtime_error("Truncated "+path);return a;}
int main(int argc,char**argv){try{
 if(argc!=3){std::cerr<<"Usage: hpwl INPUT_DIR OUTPUT_DIR\n";return 2;}
 std::string d=argv[1],o=argv[2];auto p=read<float>(d+"/pin_pos.bin");auto ids=read<int64_t>(d+"/hyperedge_list.bin");auto ends=read<int64_t>(d+"/hyperedge_list_end.bin");
 if(p.size()%2||ends.empty()||ends.back()!=(int64_t)ids.size()||!std::is_sorted(ends.begin(),ends.end())||ends.front()<0)throw std::runtime_error("Invalid dimensions/offsets");
 for(auto id:ids)if(id<0||id>=(int64_t)p.size()/2)throw std::runtime_error("Invalid pin ID");for(float x:p)if(!std::isfinite(x))throw std::runtime_error("Nonfinite position");
 std::vector<float> ref(2*ends.size(),0),out(ref.size());int64_t start=0;
 for(size_t i=0;i<ends.size();i++){for(int c=0;c<2;c++){if(start==ends[i])continue;float lo=p[2*ids[start]+c],hi=lo;for(int64_t j=start+1;j<ends[i];j++){lo=std::min(lo,p[2*ids[j]+c]);hi=std::max(hi,p[2*ids[j]+c]);}ref[2*i+c]=std::fabs(hi-lo);}start=ends[i];}
 float *dp,*dout;int64_t *di,*de;
 CUDA_OK(cudaMalloc(&dp,std::max(size_t(1),p.size()*sizeof(float))));CUDA_OK(cudaMalloc(&di,std::max(size_t(1),ids.size()*sizeof(int64_t))));CUDA_OK(cudaMalloc(&de,ends.size()*8));CUDA_OK(cudaMalloc(&dout,out.size()*4));
 CUDA_OK(cudaMemcpy(dp,p.data(),p.size()*4,cudaMemcpyHostToDevice));CUDA_OK(cudaMemcpy(di,ids.data(),ids.size()*8,cudaMemcpyHostToDevice));CUDA_OK(cudaMemcpy(de,ends.data(),ends.size()*8,cudaMemcpyHostToDevice));
 hpwl_kernel<<<(ends.size()*2+63)/64,64>>>(dp,di,de,dout,ends.size());CUDA_OK(cudaGetLastError());CUDA_OK(cudaDeviceSynchronize());CUDA_OK(cudaMemcpy(out.data(),dout,out.size()*4,cudaMemcpyDeviceToHost));
 double total=0,maxerr=0;size_t fails=0;std::ofstream csv(o+"/per_net.csv");if(!csv)throw std::runtime_error("Output directory missing");csv<<"processing_index,x_span,y_span,cpu_x_span,cpu_y_span\n"<<std::setprecision(9);
 for(size_t i=0;i<out.size();i++){double err=std::fabs(double(out[i])-ref[i]);maxerr=std::max(maxerr,err);fails+=!std::isfinite(out[i])||err>1e-5+1e-6*std::fabs(ref[i]);total+=out[i];}
 for(size_t i=0;i<ends.size();i++)csv<<i<<","<<out[2*i]<<","<<out[2*i+1]<<","<<ref[2*i]<<","<<ref[2*i+1]<<"\n";
 std::ofstream s(o+"/correctness.json");s<<std::setprecision(17)<<"{\"nets\":"<<ends.size()<<",\"pins\":"<<p.size()/2<<",\"connections\":"<<ids.size()<<",\"total_hpwl\":"<<total<<",\"max_abs_error\":"<<maxerr<<",\"failed_components\":"<<fails<<"}\n";
 std::cout<<"HPWL_CHECK "<<(fails?"FAIL":"PASS")<<" nets="<<ends.size()<<" pins="<<p.size()/2<<" total="<<std::setprecision(17)<<total<<" max_abs_error="<<maxerr<<"\n";
 CUDA_OK(cudaFree(dp));CUDA_OK(cudaFree(di));CUDA_OK(cudaFree(de));CUDA_OK(cudaFree(dout));return fails?1:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 2;}}
