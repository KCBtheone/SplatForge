// One thread per training ray. Read depth-sorted, unpadded tile memberships.
// Store the end of a ray and its transmittance instead of its event matrix.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace {
using at::Tensor;
constexpr int tile=8, batch=tile*tile;
struct alignas(16) Lobe {
    float x,y,qxx,qxy,qyy,opacity,length,gx,gy,nx,ny,nz,r,g,b,unused;
};
struct Replay { float trans; int exponent, last, middle; };
static_assert(sizeof(Lobe)==64 && sizeof(Replay)==16);

__device__ float weight_base(float t,int exponent) {
    return !exponent ? t : ldexpf(t,-exponent);
}

template<bool reverse,bool stats>
__global__ void integrate(const Lobe *lobes,const float3 *pixels,
                          const int *offset,const int *ids,int w,int h,
                          float near_z,float far_z,float rho2,float *maps,
                          Replay *records,const float *incoming,float *grad,
                          float *absolute,float *importance,float *strength,int *winner) {
    __shared__ Lobe group[batch];
    __shared__ int index[batch];
    int lane=threadIdx.x, block=blockIdx.x, columns=(w+tile-1)/tile;
    int u=block%columns*tile+lane%tile, v=block/columns*tile+lane/tile;
    bool valid=u<w && v<h;
    int pixel=v*w+u, begin=offset[block], end=offset[block+1];
    float3 pix=valid ? pixels[pixel] : make_float3(0.f,0.f,0.f);
    float cr=0,cg=0,cb=0,nx=0,ny=0,nz=0,opacity=0,zn=0,median=0;
    float best=0,tail=0,t=1;
    int top=-1,shift=0,last=begin,middle=-1;
    const float *d=nullptr;
    if (reverse && valid) {
        Replay r=records[pixel];
        t=r.trans; shift=r.exponent; last=r.last; middle=r.middle;
        d=incoming+pixel*9;
    }
    // Reversing the ray divides out each factor (1-alpha). Store a base-2
    // exponent on highly occluded rays so a subnormal product never destroys
    // the transmittance of earlier hits. No alpha threshold or top-k cut.
    for(int pass=0;pass<end-begin;pass+=batch) {
        int first=reverse ? max(begin,end-pass-batch) : begin+pass;
        int n=min(batch,end-begin-pass);
        __syncthreads();
        if (lane<n) {
            int id=ids[first+lane];index[lane]=id;group[lane]=lobes[id];
        }
        __syncthreads();
        if (!valid || (reverse ? first>=last : shift>=192)) continue;
        for(int j=0;j<n;++j) {
            int k=reverse ? n-1-j : j;
            int pos=first+k;
            if (reverse && pos>=last) continue;
            const Lobe &s=group[k];
            float x=pix.x-s.x,y=pix.y-s.y;
            float ix=s.qxx*x+s.qxy*y, iy=s.qxy*x+s.qyy*y;
            float q=ix*x+iy*y;
            if (q>rho2) continue;
            float z=(s.length+(x*s.gx+y*s.gy))*pix.z;
            if (!(z>near_z && z<far_z)) continue;
            float response=expf(-.5f*q);
            float a=fminf(.999f,response*s.opacity);
            int id=index[k];
            if (!reverse) {
                float hit=weight_base(t,shift)*a;
                if (stats) {
                    atomicAdd(importance+id,hit);
                    if (hit>best) { best=hit; top=id; }
                } else {
                    cr+=s.r*hit; cg+=s.g*hit; cb+=s.b*hit;
                    nx+=s.nx*hit; ny+=s.ny*hit; nz+=s.nz*hit;
                    zn+=z*hit;
                    opacity+=hit;
                    if (middle<0 && opacity>=.5f) { median=z; middle=pos; }
                }
                t*=1.f-a;
                last=pos+1;
                if (t<0x1p-64f) {
                    t*=0x1p64f;shift+=64;
                    if (shift>=192) break;  // Exact prefix underflows FP32.
                }
            } else {
                t/=1.f-a;
                if (shift>0 && t>=1.f) { t*=0x1p-64f;shift-=64; }
                float prefix=weight_base(t,shift), hit=prefix*a;
                float value=s.r*d[0]+s.g*d[1]+s.b*d[2]+d[3]+z*d[4]
                            +s.nx*d[5]+s.ny*d[6]+s.nz*d[7];
                float da=response*s.opacity<=.999f ? prefix*(value-tail) : 0.f;
                tail+=a*(value-tail);
                float dz=(hit*d[4]+(pos==middle ? d[8] : 0.f))*pix.z;
                float dq=da*a;
                float dx=dq*ix-dz*s.gx,dy=dq*iy-dz*s.gy;
                float *r=grad+16*id;
                atomicAdd(r,dx); atomicAdd(r+1,dy);
                atomicAdd(r+2,-.5f*dq*x*x); atomicAdd(r+3,-dq*x*y); atomicAdd(r+4,-.5f*dq*y*y);
                atomicAdd(r+5,da*response); atomicAdd(r+6,dz);
                atomicAdd(r+7,dz*x); atomicAdd(r+8,dz*y);
                atomicAdd(r+9,hit*d[5]);atomicAdd(r+10,hit*d[6]);atomicAdd(r+11,hit*d[7]);
                atomicAdd(r+12,hit*d[0]);atomicAdd(r+13,hit*d[1]);atomicAdd(r+14,hit*d[2]);
                atomicAdd(absolute+2*id,fabsf(dx)); atomicAdd(absolute+2*id+1,fabsf(dy));
            }
        }
    }
    if (!reverse && valid) {
        if (stats) {
            winner[pixel]=top;
            if (top>=0) atomicMax(reinterpret_cast<int*>(strength+top),__float_as_int(best));
        } else {
            float *r=maps+pixel*9;
            r[0]=cr;r[1]=cg;r[2]=cb;r[3]=opacity;r[4]=zn;
            r[5]=nx;r[6]=ny;r[7]=nz;r[8]=median;
            records[pixel]={t,shift,last,middle};
        }
    }
}

int check(Tensor a,Tensor p,Tensor offsets,Tensor ids,int w,int h) {
    TORCH_CHECK(w>0 && h>0 && a.is_cuda() && a.scalar_type()==at::kFloat && a.is_contiguous()
        && a.dim()==2 && a.size(1)==16 && a.size(0)>0,"MILo expects nonempty CUDA rows [N,16]");
    int blocks=((w+tile-1)/tile)*((h+tile-1)/tile);
    TORCH_CHECK(p.device()==a.device() && p.scalar_type()==at::kFloat && p.is_contiguous()
        && p.sizes()==at::IntArrayRef({h,w,3}),"invalid MILo pixel rays");
    TORCH_CHECK(offsets.device()==a.device() && ids.device()==a.device()
        && ids.is_contiguous() && offsets.is_contiguous()
        && ids.scalar_type()==at::kInt && offsets.scalar_type()==at::kInt
        && offsets.numel()==blocks+1 && ids.numel()<2147483647,"invalid MILo CSR");
    return blocks;
}

std::vector<Tensor> forward(Tensor a,Tensor p,Tensor offsets,Tensor ids,int w,int h,
                            float near_z,float far_z,float radius,bool stats) {
    c10::cuda::CUDAGuard guard(a.device());
    int blocks=check(a,p,offsets,ids,w,h);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto rows=reinterpret_cast<const Lobe*>(a.data_ptr<float>());
    auto pixels=reinterpret_cast<const float3*>(p.data_ptr<float>());
    if (stats) {
        auto importance=at::zeros({a.size(0)},a.options()),strength=at::zeros_like(importance);
        auto winner=at::empty({h,w},ids.options());
        integrate<false,true><<<blocks,batch,0,stream>>>(rows,pixels,offsets.data_ptr<int>(),ids.data_ptr<int>(),
            w,h,near_z,far_z,radius*radius,nullptr,nullptr,nullptr,nullptr,nullptr,
            importance.data_ptr<float>(),strength.data_ptr<float>(),winner.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {importance,strength,winner};
    }
    auto out=at::empty({h,w,9},a.options()),rec=at::empty({h,w,4},a.options());
    integrate<false,false><<<blocks,batch,0,stream>>>(rows,pixels,offsets.data_ptr<int>(),ids.data_ptr<int>(),
        w,h,near_z,far_z,radius*radius,out.data_ptr<float>(),reinterpret_cast<Replay*>(rec.data_ptr<float>()),
        nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out,rec};
}

std::vector<Tensor> backward(Tensor a,Tensor p,Tensor offsets,Tensor ids,int w,int h,
                              float near_z,float far_z,float radius,Tensor rec,Tensor incoming) {
    c10::cuda::CUDAGuard guard(a.device());
    int blocks=check(a,p,offsets,ids,w,h);
    TORCH_CHECK(rec.device()==a.device() && rec.is_contiguous() && rec.numel()==w*h*4
        && incoming.device()==a.device() && incoming.is_contiguous() && incoming.numel()==w*h*9,
        "invalid MILo ray replay");
    auto grad=at::zeros_like(a),absolute=at::zeros({a.size(0),2},a.options());
    integrate<true,false><<<blocks,batch,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Lobe*>(a.data_ptr<float>()),reinterpret_cast<const float3*>(p.data_ptr<float>()),
        offsets.data_ptr<int>(),ids.data_ptr<int>(),w,h,near_z,far_z,radius*radius,
        nullptr,reinterpret_cast<Replay*>(rec.data_ptr<float>()),incoming.data_ptr<float>(),
        grad.data_ptr<float>(),absolute.data_ptr<float>(),nullptr,nullptr,nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad,absolute};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("forward",&forward);
    m.def("backward",&backward);
}
