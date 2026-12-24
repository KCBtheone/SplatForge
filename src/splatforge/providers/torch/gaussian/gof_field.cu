// GOF level-set queries. A camera has a sparse list of contributing
// Gaussians per pixel. Share the list across all samples on an edge.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace {
using at::Tensor;

// Coordinates relative to the closest camera-parallel plane through the
// Gaussian. Keep the residual in its local frame, including at large depth.
__device__ __forceinline__ float response(const float *p, float x, float y,
                                           float limit, bool support) {
    float a = p[0]-x*p[2], b = p[1]-y*p[2];
    float u = x*p[4]+y*p[7]+p[10];
    float v = x*p[5]+y*p[8]+p[11];
    float w = x*p[6]+y*p[9]+p[12];
    float l = a*p[4]+b*p[7], m = a*p[5]+b*p[8], n = a*p[6]+b*p[9];
    float dz = (l*u + m*v + n*w)/(u*u + v*v + w*w);
    if (support && p[2]+dz<=.2f) return 0.f;
    if (!support) dz=fminf(dz,limit-p[2]);
    l-=dz*u; m-=dz*v; n-=dz*w;
    float prob=fminf(.99f,p[3]*expf(-.5f*(l*l + m*m + n*n)));
    return prob < 1.f/255.f ? 0.f : prob;
}

// Keep each visibility decision in one bit. Re-evaluating thresholded
// floating-point responses in a separate fill kernel can change the count.
// Each 16x16 tile needs eight warp ballots per Gaussian.
__global__ void support_walk(const float *rows,const int *tile_offsets,const int *ids,
                             const float *focal,int width,int height,int *counts,
                             unsigned *votes) {
    int tile=blockIdx.x, k=threadIdx.x;
    int cols=(width+15)/16;
    int px=(tile%cols)*16+k%16, py=(tile/cols)*16+k/16;
    bool valid=px<width && py<height;
    float x=px+.5f-width*.5f, y=py+.5f-height*.5f;
    const float fx=1.f/focal[0], fy=1.f/focal[1];
    int pixel=py*width+px;
    int head=0;
    float pass[5]={1.f,1.f,1.f,1.f,1.f};
    for (int j=tile_offsets[tile];j<tile_offsets[tile+1];++j) {
        int id=ids[j];
        const float *p=rows+16*id;
        bool accepted=false;
        #pragma unroll
        for (int b=0;b<5;b++) {
            float dx=b==4 ? 0.f : (b%2-.5f);
            float dy=b==4 ? 0.f : (b/2-.5f);
            float alpha=response(p,(x+dx)*fx,(y+dy)*fy,0.f,true);
            float t=pass[b]*(1.f-alpha);
            if (alpha>0.f && t>=1.e-4f) {
                pass[b]=t;
                accepted=true;
            }
        }
        unsigned bits=__ballot_sync(0xffffffffu,valid && accepted);
        if ((k&31)==0) votes[size_t(j)*8+(k>>5)]=bits;
        head+=accepted;
    }
    if (valid) counts[pixel]=head;
}

__global__ void compact_support(const int *tile_offsets,const int *ids,const unsigned *votes,
                                int width,int height,const int *starts,int *values,int *error) {
    int tile=blockIdx.x, k=threadIdx.x;
    int cols=(width+15)/16;
    int px=(tile%cols)*16+k%16, py=(tile/cols)*16+k/16;
    if (px>=width || py>=height) return;
    int pixel=py*width+px;
    int head=starts[pixel], end=starts[pixel+1];
    for (int j=tile_offsets[tile];j<tile_offsets[tile+1];++j) {
        if (votes[size_t(j)*8+(k>>5)] & (1u<<(k&31))) {
            if (head<end) values[head]=ids[j];
            ++head;
        }
    }
    if (head!=end) atomicExch(error,1);
}

__device__ float camera_component(const float *pose, float3 p) {
    return pose[0]*p.x+pose[1]*p.y+pose[2]*p.z+pose[3];
}

__global__ void query_field(const float3 *pos,int n,const float *pose,const float *focal,
                            int w,int h,const float *rows,const int *starts,const int *labels,
                            float *seen) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || seen[i]==1.f) return;
    float3 xyz=pos[i];
    float z=camera_component(pose+8,xyz);
    if (z<=.2f) return;
    float x=camera_component(pose,xyz)/(z+1.e-7f);
    float y=camera_component(pose+4,xyz)/(z+1.e-7f);
    float a=x*focal[0]+w*.5f, b=y*focal[1]+h*.5f;
    if (!(a>=0.f && a<w && b>=0.f && b<h)) return;
    int pixel=int(b)*w+int(a);
    int stop=starts[pixel+1];
    // The field is 1 - min_view opacity. Work in transmittance. Once the
    // current view cannot exceed a previous view, its suffix is irrelevant.
    float best=seen[i], t=1.f;
    for(int j=starts[pixel];j<stop && t>best;++j)
        t*=1.f-response(rows+16*labels[j],x,y,z,false);
    seen[i]=fmaxf(best,t);
}

void require(const Tensor &a, const Tensor &owner, at::ScalarType type, at::IntArrayRef size) {
    TORCH_CHECK(a.device()==owner.device() && a.is_cuda() && a.is_contiguous() &&
                a.scalar_type()==type && a.sizes()==size,"GOF field input shape or dtype ",a.sizes());
}

std::vector<Tensor> support(Tensor rows, Tensor offsets, Tensor indices, Tensor f, int w, int h) {
    c10::cuda::CUDAGuard guard(rows.device());
    int blocks=((w+15)/16)*((h+15)/16);
    require(rows,rows,at::kFloat,{rows.size(0),16});
    require(f,rows,at::kFloat,{2});
    require(offsets,rows,at::kInt,{blocks+1});
    require(indices,rows,at::kInt,{indices.numel()});
    auto counts=at::zeros({w*h+1},offsets.options());
    auto votes=at::empty({indices.numel(),8},offsets.options());
    auto *bits=reinterpret_cast<unsigned *>(votes.data_ptr<int>());
    auto stream=at::cuda::getCurrentCUDAStream();
    support_walk<<<blocks,256,0,stream>>>(rows.data_ptr<float>(),offsets.data_ptr<int>(),
        indices.data_ptr<int>(),f.data_ptr<float>(),w,h,counts.data_ptr<int>()+1,bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto scan=at::cumsum(counts,0,at::kLong);
    int64_t total=scan[w*h].item<int64_t>();
    TORCH_CHECK(total<2147483647LL,"GOF view exceeds 32-bit index range");
    auto starts=scan.to(at::kInt);
    auto ids=at::empty({total},offsets.options());
    compact_support<<<blocks,256,0,stream>>>(offsets.data_ptr<int>(),indices.data_ptr<int>(),
        bits,w,h,starts.data_ptr<int>(),ids.data_ptr<int>(),counts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(!counts[0].item<int>(),"inconsistent GOF pixel support");
    return {starts,ids};
}

void evaluate(Tensor xyz,Tensor pose,Tensor f,int w,int h,
              Tensor rows,Tensor starts,Tensor ids,Tensor seen) {
    c10::cuda::CUDAGuard guard(rows.device());
    auto n=xyz.size(0);
    require(xyz,rows,at::kFloat,{n,3});
    require(pose,rows,at::kFloat,{4,4});
    require(f,rows,at::kFloat,{2});
    require(rows,rows,at::kFloat,{rows.size(0),16});
    require(starts,rows,at::kInt,{w*h+1});
    require(ids,rows,at::kInt,{ids.numel()});
    require(seen,rows,at::kFloat,{n});
    if (n) query_field<<<(n+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<float3*>(xyz.data_ptr<float>()),n,pose.data_ptr<float>(),f.data_ptr<float>(),
        w,h,rows.data_ptr<float>(),starts.data_ptr<int>(),ids.data_ptr<int>(),seen.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("support",&support);
    m.def("evaluate",&evaluate);
}
