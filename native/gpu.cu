#include "stencil.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>

// One thread per x-contiguous element. No host field reads during the march.
namespace {
constexpr int threads=256;
__global__ void predict(Params c,State s,bool second,int nu,int nv) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nu) momentum<false>(c,s,i,second);
    if(i<nv) momentum<true>(c,s,i,second);
}
__global__ void rhs(Params c,State s,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size) divergence(c,s,i);
}
__global__ void diagonal(State s,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size) s[P][i]*=s[INV][i];
}
__global__ void project(Params c,State s,bool second,int nu,int nv) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nu) correct<false>(c,s,i,second);
    if(i<nv) correct<true>(c,s,i,second);
}
void check(cudaError_t e) {
    if(e!=cudaSuccess) {std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));throw int(e);}
}
void check(cublasStatus_t e) {
    if(e!=CUBLAS_STATUS_SUCCESS) throw 1000+int(e);
}
struct Resources {
    State s{}; cublasHandle_t handle{}; cudaEvent_t start{},stop{};
    ~Resources(){
        if(handle)cublasDestroy(handle);
        if(start)cudaEventDestroy(start);
        if(stop)cudaEventDestroy(stop);
        for(auto ptr:s.q)if(ptr)cudaFree(ptr);
    }
};
// Row-major Y*P*X^T is seen by cuBLAS as X*P^T*Y^T, x by y.
void transform(cublasHandle_t h,State s,int nx,int ny,int y,int x) {
    const double one=1.,zero=0.;
    check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,nx,ny,ny,&one,
                      s[P],nx,s[y],ny,&zero,s[TMP],nx));
    check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,nx,ny,nx,&one,
                      s[x],nx,s[TMP],nx,&zero,s[P],nx));
}
} // namespace

extern "C" int advance(const Params *params,double **host,double *timing) try {
    Resources r;
    const Params c=*params;
    const int x=c.nx,y=c.ny,n=x*y,nu=n+y,nv=n+x;
    const int counts[SLOTS]={x,y,nu,nv,x*x,y*y,x*x,y*y,n,nu,nv,n,nu,nv,nu,nv,n};
    const int faces=(std::max(nu,nv)+threads-1)/threads, cells=(n+threads-1)/threads;
    check(cublasCreate(&r.handle));check(cudaEventCreate(&r.start));check(cudaEventCreate(&r.stop));
    size_t bytes=0;
    for(int i=0;i<SLOTS;++i){
        size_t amount=sizeof(double)*counts[i];bytes+=amount;
        check(cudaMalloc(&r.s.q[i],amount));
        if(i<=V)check(cudaMemcpy(r.s.q[i],host[i],amount,cudaMemcpyHostToDevice));
    }
    const State s=r.s;
    check(cudaDeviceSynchronize());check(cudaEventRecord(r.start));
    for(int step=0;step<c.steps;++step) for(int stage=0;stage<2;++stage) {
        predict<<<faces,threads>>>(c,s,stage,nu,nv);
        rhs<<<cells,threads>>>(c,s,n);
        transform(r.handle,s,x,y,FY,FX);
        diagonal<<<cells,threads>>>(s,n);
        transform(r.handle,s,x,y,Y,X);
        project<<<faces,threads>>>(c,s,stage,nu,nv);
        check(cudaGetLastError());
    }
    check(cudaEventRecord(r.stop)); check(cudaEventSynchronize(r.stop));
    float ms=0; check(cudaEventElapsedTime(&ms,r.start,r.stop));
    timing[0]=ms*.001; timing[1]=-1.; timing[2]=double(bytes);
    for(int i=U;i<=VS;++i)
        check(cudaMemcpy(host[i],s.q[i],counts[i]*sizeof(double),cudaMemcpyDeviceToHost));
    return 0;
} catch(int error) {return error;} catch (...) {return -1;}
