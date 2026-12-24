// Independent GOF ordered ray integration. All coordinates are camera-local.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace {
using at::Tensor;
constexpr int side = 16;
constexpr int lanes = side * side;

__global__ void emit_keys(const int4 *boxes, const int64_t *ends, const int64_t *indices,
                          int n, int columns, int64_t *out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int i = indices[k];
    const int4 b = boxes[i];
    int64_t start = i ? ends[i-1] : 0;
    for (int y = b.y; y < b.w; ++y)
        for (int x = b.x; x < b.z; ++x)
            out[start++] = int64_t(y * columns + x) * n + k;
}

__device__ __forceinline__ float3 add(float3 a, float3 b) {
    return make_float3(a.x+b.x, a.y+b.y, a.z+b.z);
}
__device__ __forceinline__ float3 scale(float3 a, float s) {
    return make_float3(s*a.x, s*a.y, s*a.z);
}
__device__ __forceinline__ float dot(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

struct Row {
    float3 m;
    float opacity;
    float3 u[3];  // rows of camera-from-local inverse-scale factor
    float3 color;
    __device__ float3 local(float3 p) const {
        return add(scale(u[0], p.x), add(scale(u[1], p.y), scale(u[2], p.z)));
    }
    __device__ float3 world(float3 p) const {
        return make_float3(dot(u[0],p), dot(u[1],p), dot(u[2],p));
    }
};
static_assert(sizeof(Row) == 16 * sizeof(float), "wrong GOF row width");

// A ray x(t) = t r gives the polynomial a t^2 + 2 b t + c. Store
// the symmetric quadratic in diagonal / xy,yz,zx order, plus its linear
// and constant terms. Slot 2 remains the Gaussian's sort key.
struct Polynomial {
    float bx, by, depth, opacity;
    float3 diagonal, cross;
    float bz, constant, padding;
    float3 color;
};
static_assert(sizeof(Polynomial) == sizeof(Row), "wrong GOF polynomial width");

struct Event {
    float depth, alpha, response, denom, inv_norm;
    float3 v, q, delta, whitened, normal;
};

// Anchor at the centre's z-plane. A small residual is retained even when
// the distance to the camera is thousands of principal standard deviations.
__device__ __forceinline__ bool intersect(const Row &g, float3 ray, Event &e) {
    e.v = g.local(ray);
    e.denom = dot(e.v, e.v);
    float3 anchor = make_float3(g.m.x-g.m.z*ray.x, g.m.y-g.m.z*ray.y, 0.f);
    float dz = dot(g.local(anchor), e.v) / e.denom;
    e.depth = g.m.z + dz;
    if (e.depth <= .2f) return false;
    e.delta = add(anchor, scale(ray,-dz));
    e.whitened = g.local(e.delta);
    e.response = expf(-.5f * dot(e.whitened,e.whitened));
    e.alpha = fminf(.99f, g.opacity * e.response);
    if (e.alpha < 1.f/255.f) return false;
    e.q = g.world(e.v);
    e.inv_norm = rsqrtf(dot(e.q,e.q)+1e-7f);
    e.normal = scale(e.q, -e.inv_norm);
    return true;
}

__device__ __forceinline__ bool intersect(const Polynomial &p, float3 r, Event &e) {
    const float3 m = p.diagonal, u = p.cross;
    e.q = make_float3(m.x*r.x + u.x*r.y + u.z,
                      u.x*r.x + m.y*r.y + u.y,
                      u.z*r.x + u.y*r.y + m.z);
    e.denom = dot(e.q, r);
    const float b = p.bx*r.x + p.by*r.y + p.bz;
    // A positive quadratic with a*c-b^2 > 12*a has response below
    // exp(-6), even before opacity. Test this before the double division.
    // Recover the product residual and leave a conservative rounding band
    // when b^2 and a*c nearly cancel on distant, thin Gaussians.
    const float b2 = __fmul_rn(b,b);
    const float gap = __fmaf_rn(p.constant,e.denom,-b2) + __fmaf_rn(-b,b,b2);
    if (e.denom>0.f && p.opacity<=1.01f &&
        gap>12.f*e.denom + 2.e-12f*b2) return false;
    const double linear = b;
    const double peak = -linear / e.denom;
    e.depth = float(peak);
    if (!(e.depth > .2f)) return false;
    const float distance = fmaxf(0.f, float(p.constant + peak*linear));
    e.response = expf(-.5f*distance);
    e.alpha = fminf(.99f, p.opacity*e.response);
    if (e.alpha < 1.f/255.f) return false;
    e.inv_norm = rsqrtf(dot(e.q,e.q)+1.e-7f);
    e.normal = scale(e.q,-e.inv_norm);
    return true;
}

// An additive shift does not change pairwise squared distances. Accumulate
// 1-NDC to keep the small variance in focus for distant surfaces.
__device__ float reversed_ndc(float z) { return (.2f/99.8f) * (100.f/z - 1.f); }

__device__ void pull(const Row &g, const Event &e, float3 ray, const float *d,
                     float dz, float strength, float hit, float *result) {
    // q=U U^T ray. Its cotangent is shared by the normal and peak depth.
    float3 dn = make_float3(d[3], d[4], d[5]);
    float3 tangent = add(dn, scale(e.normal, -dot(dn,e.normal)));
    float3 dq = add(scale(tangent,-hit*e.inv_norm),scale(e.delta,dz/e.denom));
    float3 du = g.local(dq);
    float3 dm = add(scale(g.world(e.whitened), -strength), scale(e.q, dz/e.denom));
    atomicAdd(result,dm.x);
    atomicAdd(result+1,dm.y);
    atomicAdd(result+2,dm.z);
    // The precision derivative uses the stationary residual, so the
    // exponent has no gradient through the optimizing ray parameter.
    float3 p = scale(e.delta,-strength);
    #pragma unroll
    for (int i=0; i<3; ++i) {
        float3 row = add(scale(e.whitened, i==0?p.x:i==1?p.y:p.z),
                         add(scale(e.v, i==0?dq.x:i==1?dq.y:dq.z),
                             scale(du, i==0?ray.x:i==1?ray.y:1.f)));
        atomicAdd(result+4+3*i,row.x);
        atomicAdd(result+5+3*i,row.y);
        atomicAdd(result+6+3*i,row.z);
        atomicAdd(result+13+i,hit*d[i]);
    }
}

__device__ void pull(const Polynomial &p, const Event &e, float3 r, const float *d,
                     float dz, float strength, float hit, float *result) {
    const float3 dn = make_float3(d[3], d[4], d[5]);
    const float3 tangent = add(dn, scale(e.normal,-dot(dn,e.normal)));
    // The envelope derivative of the minimum w.r.t. (a, b, c) is
    // (t^2, 2t, 1). Depth contributes the derivative of -b/a as well.
    const float dc = -.5f*strength;
    const double b = p.bx*r.x + p.by*r.y + p.bz;
    const double t = -b / e.denom;
    const double inv = dz == 0.f ? 0. : double(dz)/e.denom;
    const float db = float(2.*dc*t - inv);
    const float da = float((dc*t - inv)*t);
    const float3 v = add(scale(tangent,-hit*e.inv_norm), scale(r,da));
    atomicAdd(result,db*r.x);
    atomicAdd(result+1,db*r.y);
    atomicAdd(result+10,db);
    atomicAdd(result+11,dc);
    atomicAdd(result+4,v.x*r.x);
    atomicAdd(result+5,v.y*r.y);
    atomicAdd(result+6,v.z);
    atomicAdd(result+7,v.x*r.y+v.y*r.x);
    atomicAdd(result+8,v.y+v.z*r.y);
    atomicAdd(result+9,v.z*r.x+v.x);
    #pragma unroll
    for (int i=0; i<3; ++i) atomicAdd(result+13+i,hit*d[i]);
}

template <bool reverse, class Splat>
__global__ void walk(const Splat *scene, const int *start, const int *ids, const float *focal,
                     int width, int height, float *output, float2 *memory, int2 *stop,
                     const float *screen, const float *adjoint, float *grad, float *stats) {
    __shared__ Splat page[lanes];
    __shared__ int labels[lanes];
    int lane = threadIdx.x;
    int tile = blockIdx.x;
    int columns = (width+side-1)/side;
    int x = (tile % columns) * side + lane % side;
    int y = (tile / columns) * side + lane / side;
    int pixel = y*width+x;
    bool inside = x < width && y < height;
    float3 ray = make_float3((x+.5f-.5f*width)/focal[0], (y+.5f-.5f*height)/focal[1], 1.f);
    int first = start[tile], end = start[tile+1];
    int2 last = make_int2(first,-1);
    float t=1.f, moment=0.f, second=0.f, err=0.f, half_z=0.f;
    float3 rgb=make_float3(0,0,0), n=make_float3(0,0,0);
    float coverage=0.f, tail=0.f;
    const float *d = nullptr;
    if (reverse && inside) {
        last = stop[pixel];
        t = memory[pixel].x;
        moment = memory[pixel].y;
        coverage = 1.f-t;
        d = adjoint + 9*pixel;
    }
    bool done = !inside || (reverse && last.x==first);
    for (int off=0; off<end-first; off+=lanes) {
        if (!__syncthreads_or(!done)) break;
        int size = min(lanes,end-first-off);
        int from = reverse ? end-1-off : first+off;
        if (lane < size) {
            int id = ids[from+(reverse?-lane:lane)];
            labels[lane] = id;
            page[lane] = scene[id];
        }
        __syncthreads();
        for (int k=0; k<size && !done; ++k) {
            int pos = from + (reverse?-k:k);
            if (reverse && pos>=last.x) continue;
            const Splat &g = page[k];
            Event e;
            if (!intersect(g,ray,e)) continue;
            float z = reversed_ndc(e.depth);
            if (!reverse) {
                float remain = t*(1.f-e.alpha);
                if (remain < .0001f) { done=true; break; }
                float hit = t*e.alpha;
                rgb = add(rgb,scale(g.color,hit));
                n = add(n,scale(e.normal,hit));
                err += hit*((1.f-t)*z*z + second - 2.f*z*moment);
                moment += hit*z;
                second += hit*z*z;
                last.x = pos+1;
                if (t>.5f) { half_z=e.depth; last.y=pos; }
                t=remain;
            } else {
                t /= (1.f-e.alpha);
                const float hit = t*e.alpha;
                float impact = d[7] + dot(g.color,make_float3(d[0],d[1],d[2]))
                                    + dot(e.normal,make_float3(d[3],d[4],d[5]));
                float da = t*(impact-tail);
                tail += e.alpha*(impact-tail);
                // GOF's training adjoint detaches distortion weights, and
                // differentiates the pair sum before opacity normalization.
                float dz = (pos==last.y ? d[6] : 0.f)
                           - d[8]*2.f*hit*(z*coverage-moment)*(20.f/99.8f)/(e.depth*e.depth);
                int id = labels[k];
                float strength = da * e.response * g.opacity;
                atomicAdd(grad+16*id+3, da*e.response);
                pull(g,e,ray,d,dz,strength,hit,grad+16*id);
                // Signed NDC gradient and per-hit absolute sum for growth.
                const float *s=screen+5*id;
                float dx=x-s[0], dy=y-s[1];
                float gx=strength*(dx*s[2]+dy*s[3])*(.5f*width);
                float gy=strength*(dx*s[3]+dy*s[4])*(.5f*height);
                atomicAdd(stats+3*id, gx);
                atomicAdd(stats+3*id+1, gy);
                atomicAdd(stats+3*id+2, fabsf(gx)+fabsf(gy));
            }
        }
    }
    if (!reverse && inside) {
        float *out=output+pixel*9;
        out[0]=rgb.x; out[1]=rgb.y; out[2]=rgb.z;
        out[3]=n.x; out[4]=n.y; out[5]=n.z;
        out[6]=half_z; out[7]=1.f-t; out[8]=err/((1.f-t)*(1.f-t)+1e-7f);
        memory[pixel]=make_float2(t,moment);
        stop[pixel]=last;
    }
}

void check(const Tensor &t,const Tensor &owner,at::ScalarType dtype,at::IntArrayRef size) {
    TORCH_CHECK(t.is_cuda() && t.device()==owner.device() && t.is_contiguous()
                && t.scalar_type()==dtype && t.sizes()==size, "invalid GOF argument ",t.sizes());
}

Tensor emit(Tensor boxes,Tensor ends,Tensor indices,int cols,int64_t total) {
    auto n=boxes.size(0);
    check(boxes,boxes,at::kInt,{n,4});
    check(ends,boxes,at::kLong,{n});
    check(indices,boxes,at::kLong,{n});
    c10::cuda::CUDAGuard device(boxes.device());
    auto keys=at::empty({total},indices.options());
    if (total) emit_keys<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const int4*>(boxes.data_ptr<int>()),ends.data_ptr<int64_t>(),
        indices.data_ptr<int64_t>(),n,cols,keys.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return keys;
}

// Process each principal direction as a rank-one quadratic. Only the
// projection of the camera origin and the inverse variance are needed.
__device__ inline float3 column(const float *a, int k) {
    return make_float3(a[k], a[k+3], a[k+6]);
}

__device__ inline float3 times_precision(float3 u, double w) {
    return make_float3(float(w*u.x),float(w*u.y),float(w*u.z));
}

__global__ void compose_polynomial(const float3 *centers, const float *axes,
                                   const float *sizes, const float *opacity,
                                   const float3 *rgb, int n, Polynomial *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n) return;
    Polynomial p = {};
    const float3 m=centers[i];
    p.depth=m.z; p.opacity=opacity[i]; p.color=rgb[i];
    double c=0.;
    #pragma unroll
    for (int k=0; k<3; ++k) {
        const float3 u=column(axes+9*i,k);
        const double s=sizes[3*i+k], w=1./(s*s+1.e-7);
        const float3 v=times_precision(u,w);
        const float h=-dot(m,u);
        p.diagonal.x+=u.x*v.x; p.diagonal.y+=u.y*v.y; p.diagonal.z+=u.z*v.z;
        p.cross.x+=u.y*v.x; p.cross.y+=u.z*v.y; p.cross.z+=u.z*v.x;
        p.bx+=h*v.x; p.by+=h*v.y; p.bz+=h*v.z;
        c+=w*(h*h);
    }
    p.constant=float(c);
    out[i]=p;
}

__device__ inline float3 apply_symmetric(const Polynomial &a, float3 u) {
    // Each stored off-diagonal represents both entries of a symmetric matrix.
    const float3 h=scale(a.cross,.5f);
    return make_float3(a.diagonal.x*u.x + h.x*u.y + h.z*u.z,
                       h.x*u.x + a.diagonal.y*u.y + h.y*u.z,
                       h.z*u.x + h.y*u.y + a.diagonal.z*u.z);
}

__global__ void pull_polynomial(const float3 *centers, const float *axes,
                               const float *sizes, const Polynomial *grad,
                               int n, float3 *dm, float *du, float *ds) {
    const int i=blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n) return;
    const Polynomial a=grad[i];
    const float3 m=centers[i], db=make_float3(a.bx,a.by,a.bz);
    float3 center_grad=make_float3(0,0,0);
    #pragma unroll
    for (int k=0; k<3; ++k) {
        const float3 u=column(axes+9*i,k);
        const double s=sizes[3*i+k], w=1./(s*s+1.e-7);
        const float3 v=times_precision(u,w);
        const float h=-dot(m,u);
        // c sums w*h*h. h also feeds the linear term h*v, with v=w*u.
        // Contract the symmetric adjoint before converting w back to scale.
        const float3 dv=add(apply_symmetric(a,u),scale(db,h));
        const float dw=dot(dv,u) + a.constant*h*h;
        const float dh=float(2.*w*h*a.constant + dot(db,v));
        const float3 direct=add(apply_symmetric(a,v),times_precision(dv,w));
        const float3 axis_grad=add(direct,scale(m,-dh));
        center_grad=add(center_grad,scale(u,-dh));
        du[9*i+k]=axis_grad.x;
        du[9*i+k+3]=axis_grad.y;
        du[9*i+k+6]=axis_grad.z;
        ds[3*i+k]=float((-2.f/sizes[3*i+k])*w*dw);
    }
    dm[i]=center_grad;
}

void check_projection(Tensor m, Tensor axes, Tensor sizes) {
    TORCH_CHECK(m.size(0)>0 && m.size(0)<INT_MAX/16, "invalid GOF population");
    check(m,m,at::kFloat,{m.size(0),3});
    check(axes,m,at::kFloat,{m.size(0),3,3});
    check(sizes,m,at::kFloat,{m.size(0),3});
}

Tensor coefficients(Tensor m,Tensor axes,Tensor sizes,Tensor opacity,Tensor rgb) {
    check_projection(m,axes,sizes);
    const int n=m.size(0);
    check(opacity,m,at::kFloat,{n});
    check(rgb,m,at::kFloat,{n,3});
    c10::cuda::CUDAGuard device(m.device());
    auto out=at::empty({n,16},m.options());
    compose_polynomial<<<(n+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float3*>(m.data_ptr<float>()),axes.data_ptr<float>(),
        sizes.data_ptr<float>(),opacity.data_ptr<float>(),
        reinterpret_cast<const float3*>(rgb.data_ptr<float>()),n,
        reinterpret_cast<Polynomial*>(out.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<Tensor> coefficient_adjoint(Tensor m,Tensor axes,Tensor sizes,Tensor grad) {
    check_projection(m,axes,sizes);
    const int n=m.size(0);
    check(grad,m,at::kFloat,{n,16});
    c10::cuda::CUDAGuard device(m.device());
    auto dm=at::empty_like(m), du=at::empty_like(axes), ds=at::empty_like(sizes);
    pull_polynomial<<<(n+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float3*>(m.data_ptr<float>()),axes.data_ptr<float>(),
        sizes.data_ptr<float>(),reinterpret_cast<const Polynomial*>(grad.data_ptr<float>()),n,
        reinterpret_cast<float3*>(dm.data_ptr<float>()),du.data_ptr<float>(),ds.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dm,du,ds};
}

void inputs(Tensor p,Tensor starts,Tensor ids,Tensor focal,int w,int h) {
    TORCH_CHECK(w>0 && h>0, "invalid GOF image size");
    check(p,p,at::kFloat,{p.size(0),16});
    check(starts,p,at::kInt,{((w+15)/16)*((h+15)/16)+1});
    check(ids,p,at::kInt,{ids.numel()});
    check(focal,p,at::kFloat,{2});
}

template <class Splat>
std::vector<Tensor> raster(Tensor p,Tensor starts,Tensor ids,Tensor focal,int w,int h) {
    inputs(p,starts,ids,focal,w,h);
    c10::cuda::CUDAGuard device(p.device());
    auto image=at::empty({h,w,9},p.options());
    auto memory=at::empty({h,w,2},p.options());
    auto limits=at::empty({h,w,2},ids.options());
    walk<false,Splat><<<starts.numel()-1,lanes,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Splat*>(p.data_ptr<float>()),starts.data_ptr<int>(),
        ids.data_ptr<int>(),focal.data_ptr<float>(),w,h,image.data_ptr<float>(),
        reinterpret_cast<float2*>(memory.data_ptr<float>()),
        reinterpret_cast<int2*>(limits.data_ptr<int>()),nullptr,nullptr,nullptr,nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {image,memory,limits};
}

template <class Splat>
std::vector<Tensor> reverse_walk(Tensor p,Tensor screen,Tensor starts,Tensor ids,
                                 Tensor focal,Tensor memory,Tensor limits,Tensor d) {
    int h=d.size(0),w=d.size(1);
    inputs(p,starts,ids,focal,w,h);
    check(screen,p,at::kFloat,{p.size(0),5});
    check(d,p,at::kFloat,{h,w,9});
    check(memory,p,at::kFloat,{h,w,2});
    check(limits,p,at::kInt,{h,w,2});
    c10::cuda::CUDAGuard device(p.device());
    auto gradient=at::zeros_like(p);
    auto stats=at::zeros({p.size(0),3},p.options());
    walk<true,Splat><<<starts.numel()-1,lanes,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Splat*>(p.data_ptr<float>()),starts.data_ptr<int>(),
        ids.data_ptr<int>(),focal.data_ptr<float>(),w,h,nullptr,
        reinterpret_cast<float2*>(memory.data_ptr<float>()),reinterpret_cast<int2*>(limits.data_ptr<int>()),
        screen.data_ptr<float>(),d.data_ptr<float>(),gradient.data_ptr<float>(),stats.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gradient,stats};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("emit",&emit);
    m.def("raster",&raster<Row>);
    m.def("reverse",&reverse_walk<Row>);
    m.def("raster_quadratic",&raster<Polynomial>);
    m.def("coefficients",&coefficients);
    m.def("coefficient_adjoint",&coefficient_adjoint);
    m.def("reverse_quadratic",&reverse_walk<Polynomial>);
}
