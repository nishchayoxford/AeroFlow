#include "stencil.hpp"
#include <cblas.h>
#include <chrono>
#include <vector>
#include <algorithm>

using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}

// Two transforms per axis: forward projection into the mass-weighted basis,
// inverse of the modal eigenvalue sum, then back to physical space.
static void transform(State s,int nx,int ny,int y,int x) {
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,ny,nx,ny,1.,
                s[y],ny,s[P],nx,0.,s[TMP],nx);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,ny,nx,nx,1.,
                s[TMP],nx,s[x],nx,0.,s[P],nx);
}

extern "C" int advance(const Params *params,double **buffers,double *timing) try {
    const Params c=*params;
    const int size=c.nx*c.ny,nu=size+c.ny,nv=size+c.nx, nf=std::max(nu,nv);
    std::vector<double> a(nu),b(nv),work(size);
    State s{}; std::copy_n(buffers,A,s.q);
    s.q[A]=a.data();s.q[B]=b.data();s.q[TMP]=work.data();
    double pressure=0.;
    auto start=Clock::now();
    for(int n=0;n<c.steps;++n) for(int stage=0;stage<2;++stage) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for(int k=0;k<nf;++k) {
            if(k<nu) momentum<false>(c,s,k,stage);
            if(k<nv) momentum<true>(c,s,k,stage);
        }
        auto before=Clock::now();
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for(int k=0;k<size;++k) divergence(c,s,k);
        transform(s,c.nx,c.ny,FY,FX);
        for(int k=0;k<size;++k) s[P][k]*=s[INV][k];
        transform(s,c.nx,c.ny,Y,X);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for(int k=0;k<nf;++k) {
            if(k<nu) correct<false>(c,s,k,stage);
            if(k<nv) correct<true>(c,s,k,stage);
        }
        pressure+=elapsed(before);
    }
    timing[0]=elapsed(start);timing[1]=pressure;timing[2]=0.;return 0;
} catch (...) { return 1; }
