// Sparse queries share the same depth-sorted tile lists as MILo's image.
// One independent continuous ray per original pixel. Only accepted events
// up to the recorded exit participate in the analytical reverse traversal.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <climits>

namespace {
using at::Tensor;
struct alignas(16) Splat {
    float x,y,xx,xy,yy,opacity,range,u,v,unused[7];
};
static_assert(sizeof(Splat)==16*sizeof(float));
struct Query {
    const Splat *data;
    const float2 *pixels;
    const int *starts, *members;
    int count,w,h;
};

struct Event {
    float x,y,gx,gy,basis,alpha,d;
};

__device__ inline Event evaluate(const Splat& s, float2 p) {
    Event e;
    e.x=p.x-s.x; e.y=p.y-s.y;
    e.gx=s.xx*e.x+s.xy*e.y; e.gy=s.yy*e.y+s.xy*e.x;
    e.basis=expf(-.5f*(e.gx*e.x+e.gy*e.y));
    e.alpha=fminf(.99f,e.basis*s.opacity);
    e.d=s.range+s.u*e.x+s.v*e.y;
    return e;
}

__device__ inline int block_for(float2 p, int w, int h) {
    if (!(p.x>=0.f && p.y>=0.f && p.x<w && p.y<h)) return -1;
    return (int(p.y)/8)*((w+7)/8)+int(p.x)/8;
}

__global__ void query_range(Query q, float *mean, float *tail, int *end) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=q.count) return;
    float2 p=q.pixels[i];
    int tile=block_for(p,q.w,q.h);
    float total=0.f, trans=1.f;
    int last=0;
    if (tile>=0) {
        int stop=q.starts[tile+1];
        for (int j=q.starts[tile]; j<stop; ++j) {
            Event e=evaluate(q.data[q.members[j]],p);
            if (e.alpha<1.f/255.f) continue;
            float next=trans*(1.f-e.alpha);
            if (next<1.e-4f) break;
            total+=trans*e.alpha*e.d;
            trans=next;
            last=j+1;
        }
    }
    mean[i]=last ? total/(1.f-trans) : 0.f;
    tail[i]=trans;
    end[i]=last;
}

__global__ void differentiate_range(Query q, const float *mean, const float *tail,
                                    const int *end, const float *incoming,
                                    float *rows, float2 *coords) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=q.count || !end[i] || incoming[i]==0.f) return;
    float2 p=q.pixels[i];
    int tile=block_for(p,q.w,q.h);
    if (tile<0) return;
    int first=q.starts[tile];
    float trans=tail[i], residual=0.f, px=0.f, py=0.f;
    float scale=incoming[i]/(1.f-trans);
    for (int j=end[i]-1;j>=first;--j) {
        int k=q.members[j];
        const Splat& s=q.data[k];
        Event e=evaluate(s,p);
        if (e.alpha<1.f/255.f) continue;
        trans/=1.f-e.alpha;
        float f=scale*trans;
        float delta=e.d-mean[i];
        float ds=(e.basis*s.opacity<.99f) ? f*(delta-residual)*e.basis : 0.f;
        residual+=e.alpha*(delta-residual);
        float dr=f*e.alpha;
        float db=-ds*s.opacity;
        float dx=dr*s.u+db*e.gx, dy=dr*s.v+db*e.gy;
        px+=dx; py+=dy;
        float *g=rows+16*k;
        atomicAdd(g,-dx); atomicAdd(g+1,-dy);
        atomicAdd(g+2,.5f*db*e.x*e.x);
        atomicAdd(g+3,db*e.x*e.y);
        atomicAdd(g+4,.5f*db*e.y*e.y);
        atomicAdd(g+5,ds); atomicAdd(g+6,dr);
        atomicAdd(g+7,dr*e.x); atomicAdd(g+8,dr*e.y);
    }
    coords[i]=make_float2(px,py);
}

Query queries(Tensor data, Tensor uv, Tensor off, Tensor ids, int w, int h) {
    TORCH_CHECK(data.is_cuda() && data.dim()==2 && data.size(1)==16 && data.scalar_type()==at::kFloat
        && data.is_contiguous() && data.numel()<INT_MAX,"CUDA splats [N,16] required");
    TORCH_CHECK(uv.device()==data.device() && uv.dim()==2 && uv.size(1)==2 && uv.is_contiguous()
        && uv.scalar_type()==at::kFloat && uv.numel()<INT_MAX,"CUDA coordinates [M,2] required");
    TORCH_CHECK(w>0 && h>0 && off.device()==data.device() && ids.device()==data.device()
        && off.scalar_type()==at::kInt && ids.scalar_type()==at::kInt && off.is_contiguous()
        && ids.is_contiguous() && off.numel()==((w+7)/8)*((h+7)/8)+1 && ids.numel()<INT_MAX,
        "invalid continuous depth query tile lists");
    return {reinterpret_cast<const Splat*>(data.data_ptr<float>()),
            reinterpret_cast<const float2*>(uv.data_ptr<float>()),
            off.data_ptr<int>(),ids.data_ptr<int>(),int(uv.size(0)),w,h};
}

std::vector<Tensor> ranges(Tensor data, Tensor uv, Tensor off, Tensor ids, int w, int h) {
    auto q=queries(data,uv,off,ids,w,h);
    c10::cuda::CUDAGuard guard(data.device());
    auto mean=at::empty({q.count},data.options()),tail=at::empty_like(mean);
    auto ends=at::empty({q.count},ids.options());
    if (q.count) {
        query_range<<<(q.count+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
            q,mean.data_ptr<float>(),tail.data_ptr<float>(),ends.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {mean,tail,ends};
}

std::vector<Tensor> range_vjp(Tensor data, Tensor uv, Tensor off, Tensor ids, int w, int h,
                              Tensor mean, Tensor tail, Tensor ends, Tensor grad) {
    auto q=queries(data,uv,off,ids,w,h);
    c10::cuda::CUDAGuard guard(data.device());
    for (const auto& a : {mean,tail,ends,grad})
        TORCH_CHECK(a.device()==data.device() && a.is_contiguous() && a.numel()==q.count,
                    "invalid continuous depth replay");
    auto dr=at::zeros_like(data),du=at::zeros_like(uv);
    if (q.count) {
        differentiate_range<<<(q.count+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
            q,mean.data_ptr<float>(),tail.data_ptr<float>(),ends.data_ptr<int>(),
            grad.data_ptr<float>(),dr.data_ptr<float>(),reinterpret_cast<float2*>(du.data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dr,du};
}

// One warp per plane. An intensity's derivative needs only the scalar
// derivative along the relative translation, times its reference ray.
struct PlanePair {
    const float *a,*b,*pose,*k,*other;
    int w,h,cols,rows;
};
struct Tap {
    float a,b,x,y,slope;
    bool valid;
};
__device__ inline float bilerp(const float *base,int stride,float x,float y,float& dx,float& dy) {
    int u=int(x),v=int(y);
    const float *t=base+v*stride+u;
    float a=x-u,b=y-v;
    float upper=t[0]+(t[1]-t[0])*a, lower=t[stride]+(t[stride+1]-t[stride])*a;
    dx=(1.f-b)*(t[1]-t[0])+b*(t[stride+1]-t[stride]);
    dy=lower-upper;
    return upper+b*dy;
}
__device__ inline Tap tap(PlanePair v, float3 plane, int idx, int j) {
    Tap r={};
    if (j>=49) { r.valid=true; return r; }
    float u=idx%v.w+.5f*(j%7-3);
    float y=idx/v.w+.5f*(j/7-3);
    if (!(idx>=0 && idx<v.w*v.h && u>0 && y>0 && u<v.w-1 && y<v.h-1)) return r;
    r.x=(u+.5f-v.k[2])/v.k[0];
    r.y=(y+.5f-v.k[5])/v.k[4];
    float q=plane.x*r.x+plane.y*r.y+plane.z;
    const float *m=v.pose;
    float z=m[8]*r.x+m[9]*r.y+m[10]-m[11]*q;
    if (!(z>1.e-6f)) return r;
    float tx=(m[0]*r.x+m[1]*r.y+m[2]-m[3]*q)/z;
    float ty=(m[4]*r.x+m[5]*r.y+m[6]-m[7]*q)/z;
    float x1=v.other[0]*tx+v.other[2]-.5f;
    float y1=v.other[4]*ty+v.other[5]-.5f;
    if (!(x1>0 && y1>0 && x1<v.cols-1 && y1<v.rows-1)) return r;
    float dx,dy;
    r.a=bilerp(v.a,v.w,u,y,dx,dy);
    r.b=bilerp(v.b,v.cols,x1,y1,dx,dy);
    r.slope=(dx*v.other[0]*(tx*m[11]-m[3])+dy*v.other[4]*(ty*m[11]-m[7]))/z;
    r.valid=true;
    return r;
}
__device__ inline float reduce_sum(float value) {
    #pragma unroll
    for (int d=16;d>0;d>>=1) value+=__shfl_xor_sync(0xffffffff,value,d);
    return value;
}

__global__ void correlate(PlanePair v, int n, const float3 *planes, const int64_t *indices,
                          float *costs, float3 *derivatives) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=n) return;
    int lane=threadIdx.x%32;
    Tap l=tap(v,planes[i],int(indices[i]),lane);
    Tap r=tap(v,planes[i],int(indices[i]),lane+32);
    if (!__all_sync(0xffffffff,l.valid && r.valid)) return;
    float ca=reduce_sum(l.a+r.a)/49.f, cb=reduce_sum(l.b+r.b)/49.f;
    l.a-=ca; l.b-=cb;
    if (lane<17) {r.a-=ca; r.b-=cb;}
    float va=reduce_sum(l.a*l.a+r.a*r.a),vb=reduce_sum(l.b*l.b+r.b*r.b);
    if (!(va>5.e-6f && vb>5.e-6f)) return;
    float dot=reduce_sum(l.a*l.b+r.a*r.b);
    float inv=1.f/(va*vb+1.e-8f);
    float score=dot*dot*inv;
    float x=-2.f*dot*inv, y=2.f*va*score*inv;
    float left=x*l.a+y*l.b, right=x*r.a+y*r.b;
    float bias=reduce_sum(left+right)/49.f;
    left=(left-bias)*l.slope;
    right=(right-bias)*r.slope;
    float3 diff=make_float3(reduce_sum(l.x*left+r.x*right),reduce_sum(l.y*left+r.y*right),
                            reduce_sum(left+right));
    if (lane==0) {
        costs[i]=fmaxf(0.f,1.f-score);
        if (score<=1.f) derivatives[i]=diff;
    }
}

std::vector<Tensor> patches(Tensor planes, Tensor indices, Tensor a, Tensor b,
                            Tensor relative, Tensor k, Tensor other) {
    TORCH_CHECK(planes.is_cuda() && planes.dim()==2 && planes.size(1)==3 &&
        indices.device()==planes.device() && indices.scalar_type()==at::kLong &&
        indices.is_contiguous() && indices.numel()==planes.size(0),"invalid MILo plane queries");
    for (const auto& t : {planes,a,b,relative,k,other})
        TORCH_CHECK(t.device()==planes.device() && t.scalar_type()==at::kFloat && t.is_contiguous()
            && t.numel()<INT_MAX,"MILo patch data must be contiguous CUDA FP32");
    TORCH_CHECK(a.dim()==2 && b.dim()==2 && a.numel()>0 && b.numel()>0 &&
        relative.numel()==16 && k.numel()==9 && other.numel()==9,"invalid MILo camera pair");
    c10::cuda::CUDAGuard guard(planes.device());
    int n=planes.size(0);
    auto cost=at::ones({n},planes.options()),deriv=at::zeros_like(planes);
    if (n) {
        PlanePair v={a.data_ptr<float>(),b.data_ptr<float>(),relative.data_ptr<float>(),
                     k.data_ptr<float>(),other.data_ptr<float>(),int(a.size(1)),int(a.size(0)),
                     int(b.size(1)),int(b.size(0))};
        correlate<<<(n+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
            v,n,reinterpret_cast<const float3*>(planes.data_ptr<float>()),indices.data_ptr<int64_t>(),
            cost.data_ptr<float>(),reinterpret_cast<float3*>(deriv.data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {cost,deriv};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ranges", &ranges);
    m.def("range_vjp", &range_vjp);
    m.def("patches", &patches);
}
