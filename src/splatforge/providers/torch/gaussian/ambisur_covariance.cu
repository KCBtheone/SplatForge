// Chain rule for a fixed camera. All gradients of the three returned
// covariance tensors are supported, including nonsymmetric cotangents.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

namespace {
using torch::Tensor;

template<int M, int K, int N, bool AT = false, bool BT = false>
__device__ __forceinline__ void product(const float *a, const float *b, float *c) {
    #pragma unroll
    for (int i=0; i<M; ++i) {
        #pragma unroll
        for (int j=0; j<N; ++j) {
            float sum = 0.f;
            #pragma unroll
            for (int k=0; k<K; ++k)
                sum = fmaf(a[AT ? k*M+i : i*K+k], b[BT ? j*K+k : k*N+j], sum);
            c[i*N+j] = sum;
        }
    }
}

__global__ void project_vjp(int n, const float *axes, const float *weighted,
                            const float *r, const float *j, const float *camera,
                            const float *left, const float *gw, const float *gc,
                            const float *gs, float *daxes, float *dweighted, float *dj) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= n) return;
    int a = row*9, b = row*6;
    float dl[6], first[6], second[6], dc[9], drc[9], dw[9];
    // S = L J^T, L = J C. Both occurrences of J contribute.
    product<2,2,3>(gs+row*4, j+b, dl);
    product<2,2,3,true>(gs+row*4, left+b, first);
    product<2,3,3,false,true>(dl, camera+a, second);
    #pragma unroll
    for (int i=0; i<6; ++i) dj[b+i] = first[i]+second[i];
    product<3,2,3,true>(j+b, dl, dc);
    #pragma unroll
    for (int i=0; i<9; ++i) dc[i] += gc[a+i];
    // C = R W R^T. R is a constant camera rotation.
    product<3,3,3>(dc, r, drc);
    product<3,3,3,true>(r, drc, dw);
    #pragma unroll
    for (int i=0; i<9; ++i) dw[i] += gw[a+i];
    // W = weighted axes^T. The two factors share quaternion inputs.
    product<3,3,3>(dw, axes+a, dweighted+a);
    product<3,3,3,true>(dw, weighted+a, daxes+a);
}

std::vector<Tensor> adjoint(Tensor axes, Tensor weighted, Tensor rotation, Tensor j,
                            Tensor camera, Tensor left, Tensor gw, Tensor gc, Tensor gs) {
    TORCH_CHECK(axes.is_cuda() && axes.dim()==3 && axes.size(1)==3 && axes.size(2)==3 &&
                axes.numel()<=INT_MAX,"expected CUDA [N,3,3] axes");
    int n = axes.size(0);
    for (const auto &x : {axes,weighted,rotation,j,camera,left,gw,gc,gs})
        TORCH_CHECK(x.device()==axes.device() && x.scalar_type()==at::kFloat &&
                    x.is_contiguous(),"expected contiguous FP32 inputs on one GPU");
    TORCH_CHECK(axes.sizes()==weighted.sizes() && axes.sizes()==camera.sizes() &&
                axes.sizes()==gw.sizes() && axes.sizes()==gc.sizes() &&
                rotation.sizes()==at::IntArrayRef({3,3}) &&
                j.sizes()==at::IntArrayRef({n,2,3}) && j.sizes()==left.sizes() &&
                gs.sizes()==at::IntArrayRef({n,2,2}),"incompatible covariance adjoint inputs");
    c10::cuda::CUDAGuard guard(axes.device());
    auto da=torch::empty_like(axes), db=torch::empty_like(weighted), dj=torch::empty_like(j);
    if (n) {
        project_vjp<<<(n+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
            n,axes.data_ptr<float>(),weighted.data_ptr<float>(),rotation.data_ptr<float>(),
            j.data_ptr<float>(),camera.data_ptr<float>(),left.data_ptr<float>(),
            gw.data_ptr<float>(),gc.data_ptr<float>(),gs.data_ptr<float>(),
            da.data_ptr<float>(),db.data_ptr<float>(),dj.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {da,db,dj};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("adjoint", &adjoint);
}
