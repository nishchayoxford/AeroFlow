#pragma once
// Native side of aeroflow/native.py. Every point operation has a unique writer.
#ifdef __CUDACC__
#define POINT __host__ __device__ __forceinline__
#else
#define POINT inline
#endif

struct Params {
    int nx, ny, steps, kind;  // vortex, channel, cavity, foil
    double dt, nu, force, U, V, eta;
};
enum Slot { DX, DY, MU, MV, X, Y, FX, FY, INV, U, V, P, US, VS, A, B, TMP, SLOTS };
struct State {
    double *q[SLOTS];
    POINT double* operator[](int k) const { return q[k]; }
};

// Oriented control volume: i runs along the transported component and j across it.
// Transpose strides (not data) for y momentum. The high x face is an open half cell.
template<bool vertical>
POINT void momentum(Params c, State s, int id, bool second) {
    const int n=vertical?c.ny:c.nx, m=vertical?c.nx:c.ny;
    const int i=vertical?id/m:id%(n+1), j=vertical?id%m:id/(n+1);
    const int di=vertical?m:1, dj=vertical?1:n+1;
    const int wi=vertical?m+1:1, wj=vertical?1:n;
    const bool periodic=c.kind==0 || (!vertical && c.kind==1);
    const bool across=c.kind==0 || (vertical && c.kind==1);
    const bool open=c.kind==3 && !vertical && i==n;
    const double *h=s[vertical?DY:DX], *k=s[vertical?DX:DY];
    const double *q=s[second?(vertical?B:A):(vertical?V:U)];
    const double *w=s[second?(vertical?A:B):(vertical?U:V)];
    double *out=s[vertical?VS:US];
    const double center=q[id];
    if (!periodic && (i==0 || (i==n && !open))) {out[id]=center; return;}
    const int l=i?i-1:n-1, r=i==n?0:i;
    const double L=h[l], R=h[r], width=.5*(open?L:L+R);
    const double left=q[l*di+j*dj], right=open?center:q[(r+1)*di+j*dj];
    const double lo=vertical?c.V:c.U, hi=(!vertical && c.kind==2)?1.:lo;
    const double down=j?q[id-dj]:(across?q[id+(m-1)*dj]:2*lo-center);
    const double up=j<m-1?q[id+dj]:(across?q[id-(m-1)*dj]:
                              (vertical && c.kind==3?center:2*hi-center));
    const double db=.5*(k[j]+k[j?j-1:(across?m-1:0)]);
    const double dtp=.5*(k[j]+k[j<m-1?j+1:(across?0:m-1)]);
    const int wl=l*wi+j*wj, wr=r*wi+j*wj;
    const double south=open?w[wl]:(w[wl]*L+w[wr]*R)/(L+R);
    const double north=open?w[wl+wj]:(w[wl+wj]*L+w[wr+wj]*R)/(L+R);
    const double e=.5*(center+right), west=.5*(center+left);
    const double convection=(e*e-west*west)/width+
              .5*(north*(up+center)-south*(down+center))/k[j];
    const double diffusion=((right-center)/R-(center-left)/L)/width+
              ((up-center)/dtp-(center-down)/db)/k[j];
    const double penalty=s[vertical?MV:MU][id]*center/c.eta;
    out[id]=center+c.dt*(c.nu*diffusion-convection+(vertical?0.:c.force)-penalty);
}

POINT void divergence(Params c, State s, int id) {
    int j=id/c.nx,i=id%c.nx,k=id+j;
    s[P][id]=-((s[US][k+1]-s[US][k])/s[DX][i]+
               (s[VS][id+c.nx]-s[VS][id])/s[DY][j])/c.dt;
}

template<bool vertical>
POINT void correct(Params c, State s, int id, bool second) {
    int n=vertical?c.ny:c.nx;
    int i=vertical?id/c.nx:id%(n+1), j=vertical?id%c.nx:id/(n+1);
    int offset=vertical?j:j*n, stride=vertical?c.nx:1;
    const double *p=s[P]+offset, *h=s[vertical?DY:DX];
    double grad=0.;
    if(i>0 && i<n) grad=2*(p[i*stride]-p[(i-1)*stride])/(h[i]+h[i-1]);
    else if(c.kind==0 || (c.kind==1 && !vertical))
        grad=2*(p[0]-p[(n-1)*stride])/(h[0]+h[n-1]);
    else if(!vertical && i==n && c.kind==3) grad=-2*p[n-1]/h[n-1];
    double value=s[vertical?VS:US][id]-c.dt*grad;
    if(second) {
        double &old=s[vertical?V:U][id]; old=.5*(old+value);
    } else s[vertical?B:A][id]=value;
}
