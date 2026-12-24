// MILo differentiable mesh, FP32 world coordinates. Incidence, signs and
// visibility are discrete. The zero crossings, depth, silhouettes and face
// normals retain their adjoints to the original pivots and raw SDFs.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace {
using at::Tensor;
using ZKey = unsigned long long;
constexpr int nt=256;
inline int blocks(int n) { return (n+nt-1)/nt; }
template<class T>
T *ptr(Tensor t) { return reinterpret_cast<T*>(t.data_ptr()); }
void check(Tensor a,Tensor ref,at::ScalarType kind,at::IntArrayRef dims) {
    TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.device()==ref.device()
        && a.scalar_type()==kind && a.sizes()==dims,"Invalid MILo buffer ",a.sizes());
}
__device__ float3 plus3(float3 u,float3 v) { return make_float3(u.x+v.x,u.y+v.y,u.z+v.z); }
__device__ float3 sub3(float3 u,float3 v) { return make_float3(u.x-v.x,u.y-v.y,u.z-v.z); }
__device__ float3 mul3(float3 u,float a) { return make_float3(u.x*a,u.y*a,u.z*a); }
__device__ float dot3(float3 u,float3 v) { return u.x*v.x+u.y*v.y+u.z*v.z; }
__device__ float3 cross3(float3 u,float3 v) {
    return make_float3(u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x);
}
__device__ void scatter(float3 *p,float3 g) {
    atomicAdd(&p->x,g.x);atomicAdd(&p->y,g.y);atomicAdd(&p->z,g.z);
}

__device__ int signature(int4 v,const float *s) {
    return int(s[v.x]<0) | (int(s[v.y]<0)<<1) | (int(s[v.z]<0)<<2) | (int(s[v.w]<0)<<3);
}

__global__ void count_surface(const int2 *edges,int ne,const int4 *cells,int nc,
                              const float *s,int *ve,int *ft) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<ne) {
        int2 e=edges[i];ve[i+1]=(s[e.x]<0)!=(s[e.y]<0);
    }
    if (i<nc) {
        int k=__popc(signature(cells[i],s));
        ft[i+1]=(k==0 || k==4) ? 0 : (k==2 ? 2 : 1);
    }
}

__global__ void cut_edges(const int2 *edges,int n,const int *offset,const float3 *p,const float *s,
                          float3 *vertices,int2 *pairs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || offset[i]==offset[i+1]) return;
    int k=offset[i];
    int2 e=edges[i];
    float t=s[e.x]/(s[e.x]-s[e.y]);
    vertices[k]=plus3(p[e.x],mul3(sub3(p[e.y],p[e.x]),t));
    pairs[k]=e;
}

__global__ void assemble_faces(const int4 *cells,int n,const int *offset,const int *ve,
                               const int *lookup,const int *cases,const float *s,const float3 *p,
                               const float3 *v,int3 *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || offset[i]==offset[i+1]) return;
    int4 cell=cells[i];
    int sign=signature(cell,s);
    const int *row=cases+6*sign;
    int ids[4]={cell.x,cell.y,cell.z,cell.w};
    // Inside-to-outside is any crossing edge, also when the tetrahedron
    // has inverted since the previous connectivity update.
    float3 toward=sub3(p[ids[__ffs(15^sign)-1]],p[ids[__ffs(sign)-1]]);
    for (int k=offset[i];k<offset[i+1];++k,row+=3) {
        int a=ve[lookup[6*i+row[0]]],b=ve[lookup[6*i+row[1]]],c=ve[lookup[6*i+row[2]]];
        float3 normal=cross3(sub3(v[b],v[a]),sub3(v[c],v[a]));
        out[k]=dot3(normal,toward)<0 ? make_int3(a,c,b) : make_int3(a,b,c);
    }
}

__global__ void edge_reverse(const int2 *pairs,int n,const float3 *p,const float *s,
                             const float3 *g,float3 *dp,float *ds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int a=pairs[i].x,b=pairs[i].y;
    float inv=1.f/(s[a]-s[b]), t=s[a]*inv;
    float h=dot3(g[i],sub3(p[b],p[a]))*inv;
    scatter(dp+a,mul3(g[i],1.f-t));
    scatter(dp+b,mul3(g[i],t));
    atomicAdd(ds+a,(1.f-t)*h);
    atomicAdd(ds+b,t*h);
}

std::vector<Tensor> march(Tensor p,Tensor s,Tensor cells,Tensor edges,Tensor lookup,Tensor cases) {
    c10::cuda::CUDAGuard guard(p.device());
    int ne=edges.size(0),nc=cells.size(0);
    check(p,p,at::kFloat,{p.size(0),3});check(s,p,at::kFloat,{p.size(0)});
    check(edges,p,at::kInt,{ne,2});check(cells,p,at::kInt,{nc,4});
    check(lookup,p,at::kInt,{nc,6});check(cases,p,at::kInt,{16,6});
    TORCH_CHECK(ne>0 && nc>0,"MILo has no topology");
    auto stream=at::cuda::getCurrentCUDAStream();
    auto v=at::zeros({ne+1},edges.options()),f=at::zeros({nc+1},edges.options());
    count_surface<<<blocks(std::max(ne,nc)),nt,0,stream>>>(ptr<int2>(edges),ne,ptr<int4>(cells),nc,
        ptr<float>(s),ptr<int>(v),ptr<int>(f));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto ve=at::cumsum(v,0,at::kInt),ft=at::cumsum(f,0,at::kInt);
    int nv=ve[ne].item<int>(),nf=ft[nc].item<int>();
    auto vertices=at::empty({nv,3},p.options());
    auto pairs=at::empty({nv,2},edges.options()),faces=at::empty({nf,3},edges.options());
    if (nv>0) cut_edges<<<blocks(ne),nt,0,stream>>>(ptr<int2>(edges),ne,ptr<int>(ve),
        ptr<float3>(p),ptr<float>(s),ptr<float3>(vertices),ptr<int2>(pairs));
    if (nf>0) assemble_faces<<<blocks(nc),nt,0,stream>>>(ptr<int4>(cells),nc,ptr<int>(ft),
        ptr<int>(ve),ptr<int>(lookup),ptr<int>(cases),ptr<float>(s),ptr<float3>(p),
        ptr<float3>(vertices),ptr<int3>(faces));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {vertices,faces,pairs};
}

std::vector<Tensor> interpolate_backward(Tensor p,Tensor s,Tensor pairs,Tensor grad) {
    c10::cuda::CUDAGuard guard(p.device());
    int n=pairs.size(0);
    check(p,p,at::kFloat,{p.size(0),3});check(s,p,at::kFloat,{p.size(0)});
    check(pairs,p,at::kInt,{n,2});check(grad,p,at::kFloat,{n,3});
    auto dp=at::zeros_like(p),ds=at::zeros_like(s);
    if (n>0) edge_reverse<<<blocks(n),nt,0,at::cuda::getCurrentCUDAStream()>>>(ptr<int2>(pairs),n,
        ptr<float3>(p),ptr<float>(s),ptr<float3>(grad),ptr<float3>(dp),ptr<float>(ds));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dp,ds};
}

// A homogeneous edge test avoids projecting vertices behind the eye.
// Camera pixels are top-down with centres at (x+.5, y+.5).
__device__ float2 relative(float3 a,const float *k,float u,float v) {
    return make_float2(k[0]*a.x+(k[2]-u)*a.z,k[4]*a.y+(k[5]-v)*a.z);
}
__device__ float orient(float2 a,float2 b) { return a.x*b.y-a.y*b.x; }
__device__ float3 weights(float3 a,float3 b,float3 c,const float *k,float u,float v) {
    float2 x=relative(a,k,u,v), y=relative(b,k,u,v), z=relative(c,k,u,v);
    return make_float3(orient(y,z),orient(z,x),orient(x,y));
}
__device__ int face(ZKey v) { return static_cast<int>(v&0xffffffffu); }
__device__ float depth(ZKey v) { return face(v)<0 ? 0.f : __uint_as_float(static_cast<unsigned>(v>>32)); }
__device__ void include_point(float4 &box,float3 p,const float *k) {
    float u=k[0]*p.x/p.z+k[2],v=k[4]*p.y/p.z+k[5];
    box.x=fminf(box.x,u);box.y=fminf(box.y,v);
    box.z=fmaxf(box.z,u);box.w=fmaxf(box.w,v);
}
__global__ void zpass(const float3 *view,const int3 *faces,int nf,const float *k,
                      int w,int h,float near_z,float far_z,ZKey *zbuf) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nf) return;
    int3 ids=faces[i];
    float3 a=view[ids.x],b=view[ids.y],c=view[ids.z];
    if (fmaxf(a.z,fmaxf(b.z,c.z))<near_z || fminf(a.z,fminf(b.z,c.z))>far_z) return;
    float4 box=make_float4(float(w),float(h),-1.f,-1.f);
    float3 corners[3]={a,b,c};
    #pragma unroll
    for(int j=0;j<3;++j) {
        float3 p=corners[j],q=corners[(j+1)%3];
        if (p.z>=near_z) include_point(box,p,k);
        if ((p.z<near_z)!=(q.z<near_z)) {
            float3 t=plus3(p,mul3(sub3(q,p),(near_z-p.z)/(q.z-p.z)));
            t.z=near_z;
            include_point(box,t,k);
        }
    }
    int x0=__float2int_ru(fmaxf(0.f,box.x-.5f)),y0=__float2int_ru(fmaxf(0.f,box.y-.5f));
    int x1=__float2int_rd(fminf(w-1.f,box.z-.5f)),y1=__float2int_rd(fminf(h-1.f,box.w-.5f));
    for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
        float3 r=weights(a,b,c,k,x+.5f,y+.5f);
        if (!((r.x>=0 && r.y>=0 && r.z>=0)||(r.x<=0 && r.y<=0 && r.z<=0))) continue;
        float sum=r.x+r.y+r.z;
        if (sum==0.f) continue;
        float z=(r.x*a.z+r.y*b.z+r.z*c.z)/sum;
        if (z>=near_z && z<=far_z) {
            ZKey key=(ZKey(__float_as_uint(z))<<32)|unsigned(i);
            atomicMin(zbuf+y*w+x,key);
        }
    }
}
__device__ bool contains(int3 f,int i) { return f.x==i || f.y==i || f.z==i; }

// Select the nearest projected visibility boundary between adjacent pixel
// centres. Exclude internal mesh edges shared with the visible neighbour.
// The front triangle may originate in either of the two pixels.
__device__ float transition(int pixel,int other,int w,const float3 *view,const float *k,
                            const int3 *faces,const ZKey *zbuf,int3 &link) {
    int i=face(zbuf[pixel]),j=face(zbuf[other]);
    if (i==j) return 0.f;
    bool local=j<0 || (i>=0 && depth(zbuf[pixel])<=depth(zbuf[other]));
    int front=local ? i : j, back=local ? j : i;
    int3 f=faces[front];
    int ids[3]={f.x,f.y,f.z};
    float u=float(pixel%w)+.5f,v=float(pixel/w)+.5f;
    float x=float(other%w)+.5f,y=float(other/w)+.5f;
    float start=local ? 1.f : 0.f;
    int a=-1,b=-1;
    #pragma unroll
    for(int h=0;h<3;++h) {
        int i0=ids[h],i1=ids[(h+1)%3];
        float3 p=view[i0],q=view[i1];
        float left=orient(relative(p,k,u,v),relative(q,k,u,v));
        float right=orient(relative(p,k,x,y),relative(q,k,x,y));
        if ((left>0 && right>0)||(left<0 && right<0)||left==right) continue;
        float t=left/(left-right);
        if (local ? t<start : t>start) { start=t;a=i0;b=i1; }
    }
    if (a<0 || start>=.5f || (back>=0 && contains(faces[back],a) && contains(faces[back],b))) return 0.f;
    link=make_int3(a,b,other);
    return .5f-start;
}
__global__ void antialias(const float3 *view,const int3 *faces,const float *k,int w,int h,
                          const ZKey *zbuf,float4 *out,int *labels,int3 *boundary) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=w*h) return;
    int x=p%w,y=p/w;
    int id=face(zbuf[p]);
    float3 n=make_float3(0.f,0.f,0.f);
    float z=depth(zbuf[p]);
    if (id>=0) {
        int3 f=faces[id];
        float3 a=view[f.x],b=view[f.y],c=view[f.z];
        n=cross3(sub3(b,a),sub3(c,a));
        n=mul3(n,rsqrtf(fmaxf(dot3(n,n),1.e-24f)));
    }
    float coverage=0.f;
    int3 link=make_int3(-1,-1,-1);
    int adjacent[4]={x>0?p-1:-1,x<w-1?p+1:-1,y>0?p-w:-1,y<h-1?p+w:-1};
    #pragma unroll
    for(int j=0;j<4;++j) if (adjacent[j]>=0) {
        int3 hit;
        float f=transition(p,adjacent[j],w,view,k,faces,zbuf,hit);
        if (f>coverage) { link=hit; coverage=f; }
    }
    if (coverage>0.f) z+=coverage*(depth(zbuf[link.z])-z);
    out[p]=make_float4(z,n.x,n.y,n.z);
    labels[p]=id;
    boundary[p]=link;
}

__device__ void edge_adjoint(float3 a,float3 b,const float *k,float u,float v,float d,
                             float3 &da,float3 &db) {
    float2 x=relative(a,k,u,v), y=relative(b,k,u,v);
    float dx=k[2]-u,dy=k[5]-v;
    da=plus3(da,mul3(make_float3(k[0]*y.y,-k[4]*y.x,dx*y.y-dy*y.x),d));
    db=plus3(db,mul3(make_float3(-k[0]*x.y,k[4]*x.x,dy*x.x-dx*x.y),d));
}

// For P = z ray, a vertex displacement contributes its barycentric
// coefficient times dot(normal,dV)/dot(normal,ray) to the hit depth.
__device__ void hit_adjoint(int p,int w,int id,const float3 *view,const float *k,
                            const int3 *faces,float dz,float3 dn,float3 *grad) {
    if (id<0) return;
    int3 f=faces[id];
    float3 a=view[f.x],b=view[f.y],c=view[f.z];
    float3 ab=sub3(b,a),ac=sub3(c,a),n=cross3(ab,ac);
    float u=p%w+.5f,v=p/w+.5f;
    float3 ray=make_float3((u-k[2])/k[0],(v-k[5])/k[4],1.f);
    float3 r=weights(a,b,c,k,u,v);
    float denom=dot3(n,ray);
    float3 grad_z=mul3(n,denom==0.f ? 0.f : dz/denom/(r.x+r.y+r.z));
    float inv=rsqrtf(fmaxf(dot3(n,n),1.e-24f));
    float3 unit=mul3(n,inv);
    float3 g=mul3(sub3(dn,mul3(unit,dot3(dn,unit))),inv);
    float3 db=cross3(ac,g),dc=cross3(g,ab);
    scatter(grad+f.x,sub3(mul3(grad_z,r.x),plus3(db,dc)));
    scatter(grad+f.y,plus3(mul3(grad_z,r.y),db));
    scatter(grad+f.z,plus3(mul3(grad_z,r.z),dc));
}
__global__ void image_reverse(const float3 *view,const int3 *faces,const float *k,int w,int h,
                              const ZKey *zbuf,const int3 *boundary,const float4 *adj,float3 *grad) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=w*h) return;
    float4 d=adj[p];
    if (d.x==0.f && d.y==0.f && d.z==0.f && d.w==0.f) return;
    int3 pair=boundary[p];
    float local=d.x;
    if (pair.z>=0 && d.x!=0.f) {
        int q=pair.z;
        float3 a=view[pair.x],b=view[pair.y];
        float u=p%w+.5f,v=p/w+.5f,x=q%w+.5f,y=q/w+.5f;
        float e=orient(relative(a,k,u,v),relative(b,k,u,v));
        float f=orient(relative(a,k,x,y),relative(b,k,x,y));
        float inv=1.f/(e-f), amount=.5f-e*inv;
        local-=amount*d.x;
        float dw=d.x*(depth(zbuf[q])-depth(zbuf[p]))*inv*inv;
        float3 da=make_float3(0,0,0),db=da;
        edge_adjoint(a,b,k,u,v,f*dw,da,db);
        edge_adjoint(a,b,k,x,y,-e*dw,da,db);
        scatter(grad+pair.x,da);scatter(grad+pair.y,db);
        hit_adjoint(q,w,face(zbuf[q]),view,k,faces,amount*d.x,make_float3(0,0,0),grad);
    }
    hit_adjoint(p,w,face(zbuf[p]),view,k,faces,local,make_float3(d.y,d.z,d.w),grad);
}

void image_check(Tensor p,Tensor f,Tensor k,int w,int h,float near_z,float far_z) {
    check(p,p,at::kFloat,{p.size(0),3});check(f,p,at::kInt,{f.size(0),3});
    check(k,p,at::kFloat,{3,3});
    TORCH_CHECK(p.size(0)>0 && f.size(0)>0 && w>0 && h>0 && near_z>0 && near_z<far_z,
                "MILo needs a non-empty surface and valid raster extents");
}
std::vector<Tensor> render(Tensor p,Tensor f,Tensor k,int w,int h,float near_z,float far_z) {
    c10::cuda::CUDAGuard guard(p.device());
    image_check(p,f,k,w,h,near_z,far_z);
    auto zbuf=at::full({h,w},int64_t(0x7fffffffffffffffLL),f.options().dtype(at::kLong));
    auto ids=at::empty({h,w},f.options()),edges=at::empty({h,w,3},f.options());
    auto image=at::empty({h,w,4},p.options());
    auto stream=at::cuda::getCurrentCUDAStream();
    zpass<<<blocks(f.size(0)),nt,0,stream>>>(ptr<float3>(p),ptr<int3>(f),f.size(0),
        ptr<float>(k),w,h,near_z,far_z,ptr<ZKey>(zbuf));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    antialias<<<blocks(w*h),nt,0,stream>>>(ptr<float3>(p),ptr<int3>(f),ptr<float>(k),w,h,
        ptr<ZKey>(zbuf),ptr<float4>(image),ptr<int>(ids),ptr<int3>(edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {image,ids,zbuf,edges};
}
Tensor render_backward(Tensor p,Tensor f,Tensor k,int w,int h,float near_z,float far_z,
                       Tensor zbuf,Tensor edges,Tensor grad) {
    c10::cuda::CUDAGuard guard(p.device());
    image_check(p,f,k,w,h,near_z,far_z);
    check(zbuf,p,at::kLong,{h,w});check(edges,p,at::kInt,{h,w,3});
    check(grad,p,at::kFloat,{h,w,4});
    auto result=at::zeros_like(p);
    image_reverse<<<blocks(w*h),nt,0,at::cuda::getCurrentCUDAStream()>>>(ptr<float3>(p),ptr<int3>(f),
        ptr<float>(k),w,h,ptr<ZKey>(zbuf),ptr<int3>(edges),ptr<float4>(grad),ptr<float3>(result));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("march",&march);
    m.def("interpolate_backward",&interpolate_backward);
    m.def("render",&render);
    m.def("render_backward",&render_backward);
}
