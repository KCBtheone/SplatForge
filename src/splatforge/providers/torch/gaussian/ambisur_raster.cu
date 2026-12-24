// Ordered AmbiSuR planar rendering. The same CSR extent is visited in both passes.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

namespace {
using Tensor = torch::Tensor;
constexpr int kGroup = 16;
constexpr int kRow = 18;
constexpr int kImage = 11;

// Gaussian row: xy, full conic, opacity, RGB, normal, plane distance,
// detached-direction RGB, selection flag.
struct Scene {
    const float *rows, *pixels, *rays;
    const int64_t *offsets, *indices;
    int width, height, tile;
    float near_z, far_z, extent2;
    bool author;

    __device__ int pixel(int local) const {
        int columns = (width + tile - 1) / tile;
        int x = (blockIdx.x % columns) * tile + local % tile;
        int y = (blockIdx.x / columns) * tile + local / tile;
        return (x < width && y < height) ? y * width + x : -1;
    }

    __device__ int64_t anchor(int start, int group, int local) const {
        // Reserving one extra group per tile accounts for unaligned tile starts.
        return (int64_t(start / kGroup) + blockIdx.x + group) * tile * tile + local;
    }

    __device__ float response(const float *p, const float *uv, const float *ray,
                              float &depth) const {
        float x = uv[0] - p[0], y = uv[1] - p[1];
        float d2 = x * (x*p[2] + y*p[4]) + y * (x*p[3] + y*p[5]);
        if (d2 > extent2) return 0;
        if (author) {
            // The DTU training recipe clips centers, not individual plane hits.
            // The plane is reconstructed after accumulating normal and offset.
            depth = 0.f;
            return d2 >= 0.f ? expf(-0.5f*d2) : 0.f;
        }
        float den = ray[0]*p[10] + ray[1]*p[11] + ray[2]*p[12];
        if (fabsf(den) <= 1.e-8f) return 0;
        depth = p[13] / den;
        return depth > near_z && depth < far_z ? expf(-0.5f*d2) : 0.f;
    }
};

__device__ __forceinline__ float alpha(float raw, bool author) {
    if (author) return raw < 1.f/255.f ? 0.f : fminf(raw, 0.99f);
    return fminf(0.999f, fmaxf(0.f, raw));
}

__global__ void composite(Scene scene, float *image, float *prefix, int *crossing,
                          int *observed) {
    int start = scene.offsets[blockIdx.x], stop = scene.offsets[blockIdx.x + 1];
    for (int local = threadIdx.x; local < scene.tile*scene.tile; local += blockDim.x) {
        int pix = scene.pixel(local);
        if (pix < 0) continue;
        const float *uv = scene.pixels + 2*pix;
        const float *ray = scene.rays + 3*pix;
        float trans = 1, sum[kImage] = {}, mean[3] = {};
        int median_at = -1, end = stop;
        for (int i = start; i < stop; ++i) {
            if ((i-start) % kGroup == 0)
                prefix[scene.anchor(start, (i-start)/kGroup, local)] = trans;
            const float *g = scene.rows + scene.indices[i]*kRow;
            float z;
            float response = scene.response(g, uv, ray, z);
            if (response == 0) continue;
            float a = alpha(g[6]*response, scene.author), w = trans*a;
            if (scene.author) {
                if (a == 0) continue;
                if (trans * (1.f-a) < 1.e-4f) {
                    end = i;
                    break;
                }
                if (trans > 0.5f) atomicExch(observed + scene.indices[i], 1);
            }
            trans *= 1.f-a;
            if (w == 0) continue;
            sum[3] += w;
            // Online weighted scatter avoids cancellation on nearly uniform colors.
            float ratio = w/sum[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                sum[c] += w*g[7+c];
                sum[4+c] += w*g[10+c];
                float d = g[14+c] - mean[c];
                mean[c] += ratio*d;
                sum[9] += w*d*(g[14+c]-mean[c]);
            }
            sum[7] += w*g[13];
            sum[8] += w*g[17];
            if (median_at < 0 && sum[3] >= 0.5f) {
                median_at = i;
                sum[10] = z;
            }
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float diff = mean[c] - sum[c];
            sum[9] += sum[3]*diff*diff;
        }
        crossing[pix] = scene.author ? end : median_at;
        #pragma unroll
        for (int c = 0; c < kImage; ++c) image[pix*kImage+c] = sum[c];
    }
}

// Row layout begins with xy, inverse covariance and opacity in both adjoints.
// Only the main observation contributes to densification.
__device__ __forceinline__ void footprint_vjp(
        const float *g, const float *uv, float a, float response, float da,
        float *v, float *absolute) {
    float x = uv[0]-g[0], y = uv[1]-g[1], k = 0.5f*da*a;
    float dx = k*(2*g[2]*x + (g[3]+g[4])*y);
    float dy = k*(2*g[5]*y + (g[3]+g[4])*x);
    atomicAdd(v, dx);
    atomicAdd(v+1, dy);
    if (absolute) {
        atomicAdd(absolute, fabsf(dx));
        atomicAdd(absolute+1, fabsf(dy));
    }
    atomicAdd(v+2, -k*x*x);
    atomicAdd(v+3, -k*x*y);
    atomicAdd(v+4, -k*x*y);
    atomicAdd(v+5, -k*y*y);
    atomicAdd(v+6, da*response);
}

template<bool Isolated>
__global__ void pullback(Scene scene, const float *image, const float *prefix,
                         const int *crossing, const float *grad, float *out,
                         float *absolute, const float *plane_grad, float *plane_out) {
    int start = scene.offsets[blockIdx.x], stop = scene.offsets[blockIdx.x+1];
    for (int local = threadIdx.x; local < scene.tile*scene.tile; local += blockDim.x) {
        int pix = scene.pixel(local);
        if (pix < 0) continue;
        const float *uv = scene.pixels + 2*pix;
        const float *ray = scene.rays + 3*pix;
        const float *b = grad + pix*kImage;
        const float *rgb = image + pix*kImage;
        int middle = scene.author ? -1 : crossing[pix];
        int end = scene.author ? crossing[pix] : stop;
        float suffix = 0;
        float plane_suffix = 0;
        // Replay each short prefix in forward order. Reverse transmittance by
        // division would lose the gradient when multiple opaque layers overlap.
        for (int group = (end-start+kGroup-1)/kGroup-1; group >= 0; --group) {
            int base = start + group*kGroup;
            float trans = prefix[scene.anchor(start, group, local)];
            float t[kGroup], response[kGroup];
            #pragma unroll
            for (int j = 0; j < kGroup; ++j) {
                t[j] = trans;
                response[j] = 0;
                if (base+j < end) {
                    const float *g = scene.rows + scene.indices[base+j]*kRow;
                    float z;
                    response[j] = scene.response(g, uv, ray, z);
                    float a = alpha(g[6]*response[j], scene.author);
                    if (scene.author && a == 0.f) response[j] = 0.f;
                    trans *= 1.f - a;
                }
            }
            #pragma unroll
            for (int j = kGroup-1; j >= 0; --j) {
                if (!response[j]) continue;
                int64_t id = scene.indices[base+j];
                const float *g = scene.rows + id*kRow;
                float *v = out + id*kRow;
                float raw = g[6]*response[j], a = alpha(raw, scene.author), w = t[j]*a;
                bool differentiable = raw >= 0.f && raw <= (scene.author ? 0.99f : 0.999f);
                float pay = b[3] + b[7]*g[13] + b[8]*g[17];
                #pragma unroll
                for (int c = 0; c < 3; ++c)
                    pay += b[c]*g[7+c] + b[4+c]*g[10+c];
                float da = t[j]*(pay-suffix);
                suffix = a*pay + (1.f-a)*suffix;
                if (differentiable && da != 0.f)
                    footprint_vjp(g, uv, a, response[j], da, v, absolute + 2*id);
                if (Isolated) {
                    // All occluders affect transmittance. Restrict the destination
                    // rows only after updating the independent depth suffix.
                    const float *p = plane_grad + pix*4;
                    float cost = p[3]*g[13];
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) cost += p[c]*g[10+c];
                    float da_plane = t[j]*(cost-plane_suffix);
                    plane_suffix = a*cost + (1.f-a)*plane_suffix;
                    if (scene.author || g[17] != 0.f) {
                        float *q = plane_out + 11*id;
                        if (differentiable && da_plane != 0.f)
                            footprint_vjp(g, uv, a, response[j], da_plane, q, nullptr);
                        if (w != 0.f) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) atomicAdd(q+7+c, w*p[c]);
                        }
                    }
                }
                if (w == 0) continue;
                float dz = 0, dn = 0;
                if (middle == base+j && b[10] != 0.f) {
                    float den = ray[0]*g[10] + ray[1]*g[11] + ray[2]*g[12];
                    dz = b[10]/den;
                    dn = -dz*g[13]/den;
                }
                atomicAdd(v+13, w*b[7] + dz);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    atomicAdd(v+7+c, w*b[c]);
                    atomicAdd(v+10+c, w*b[4+c]+dn*ray[c]);
                    // Ray consistency detaches both composite color and weight.
                    if (b[9] != 0.f)
                        atomicAdd(v+14+c, 2.f*b[9]*w*(g[14+c]-rgb[c]));
                }
            }
        }
    }
}

Scene scene_from(const Tensor &rows, const Tensor &pixels, const Tensor &rays,
                 const Tensor &offsets, const Tensor &indices,
                 int tile, double near_z, double far_z, double extent2, bool author) {
    TORCH_CHECK(rows.is_cuda() && rows.dim() == 2 && rows.size(1) == kRow,
                "Expected CUDA Gaussian rows [N,18]");
    TORCH_CHECK(tile > 0 && tile <= 32 && near_z > 0 && far_z > near_z && extent2 > 0,
                "Invalid AmbiSuR tile or clipping bounds");
    TORCH_CHECK(rays.dim() == 3 && rays.size(2) == 3 && rays.numel() > 0
                && rays.numel()/3 < INT_MAX/kImage, "Invalid camera grid");
    int width = rays.size(1), height = rays.size(0);
    TORCH_CHECK(pixels.sizes() == at::IntArrayRef({height, width, 2}),
                "Pixel centers must share the camera grid");
    for (const auto &x : {rows, pixels, rays}) {
        TORCH_CHECK(x.device() == rows.device() && x.is_contiguous()
                    && x.scalar_type() == at::kFloat, "Expected contiguous float32 CUDA inputs");
    }
    for (const auto &x : {offsets, indices}) {
        TORCH_CHECK(x.device() == rows.device() && x.is_contiguous() && x.dim() == 1
                    && x.scalar_type() == at::kLong, "Expected CUDA int64 tile lists");
    }
    int columns = (width+tile-1)/tile, lines = (height+tile-1)/tile;
    TORCH_CHECK(offsets.numel() == columns*lines+1 && indices.numel() < INT_MAX-kGroup,
                "Tile lists do not match the image");
    return {rows.data_ptr<float>(), pixels.data_ptr<float>(), rays.data_ptr<float>(),
            offsets.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), width, height,
            tile, float(near_z), float(far_z), float(extent2), author};
}

std::vector<Tensor> forward(Tensor rows, Tensor pixels, Tensor rays, Tensor offsets,
                            Tensor indices, int tile, double near_z, double far_z, double extent2,
                            bool author) {
    const Scene s = scene_from(rows, pixels, rays, offsets, indices, tile, near_z, far_z, extent2, author);
    c10::cuda::CUDAGuard guard(rows.device());
    int tiles = offsets.numel()-1;
    auto image = torch::empty({s.height, s.width, kImage}, rows.options());
    auto anchor = torch::empty({indices.numel()/kGroup+tiles, tile*tile}, rows.options());
    auto median = torch::empty({s.height, s.width}, rows.options().dtype(at::kInt));
    auto observed = torch::zeros({author ? rows.size(0) : 0}, rows.options().dtype(at::kInt));
    composite<<<tiles, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        s, image.data_ptr<float>(), anchor.data_ptr<float>(), median.data_ptr<int>(),
        observed.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {image, anchor, median, observed};
}

std::vector<Tensor> backward(Tensor rows, Tensor pixels, Tensor rays, Tensor offsets,
                             Tensor indices, Tensor image, Tensor prefix, Tensor crossing,
                             Tensor grad, int tile, double near_z, double far_z, double extent2,
                             bool author, c10::optional<Tensor> plane_grad) {
    const Scene s = scene_from(rows, pixels, rays, offsets, indices, tile, near_z, far_z, extent2, author);
    c10::cuda::CUDAGuard guard(rows.device());
    int tiles = offsets.numel()-1;
    for (const auto &x : {image, prefix, crossing, grad}) {
        TORCH_CHECK(x.device() == rows.device() && x.is_contiguous(),
                    "Saved raster tensors must be contiguous and on the same GPU");
    }
    TORCH_CHECK(image.sizes() == at::IntArrayRef({s.height, s.width, kImage})
                && grad.sizes() == image.sizes()
                && crossing.numel() == s.height*s.width
                && prefix.numel() == (indices.numel()/kGroup+tiles)*tile*tile,
                "Unexpected AmbiSuR adjoint layout");
    auto values = torch::zeros_like(rows);
    auto absolute = torch::zeros({rows.size(0), 2}, rows.options());
    if (plane_grad.has_value()) {
        const auto &p = *plane_grad;
        TORCH_CHECK(p.device() == rows.device() && p.scalar_type() == at::kFloat &&
                    p.is_contiguous() && p.sizes() == at::IntArrayRef({s.height, s.width, 4}),
                    "Expected contiguous isolated plane gradients on the same pixel grid");
        auto planes = torch::zeros({rows.size(0), 11}, rows.options());
        pullback<true><<<tiles, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            s, image.data_ptr<float>(), prefix.data_ptr<float>(), crossing.data_ptr<int>(),
            grad.data_ptr<float>(), values.data_ptr<float>(), absolute.data_ptr<float>(),
            p.data_ptr<float>(), planes.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {values, absolute, planes};
    }
    pullback<false><<<tiles, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        s, image.data_ptr<float>(), prefix.data_ptr<float>(), crossing.data_ptr<int>(),
        grad.data_ptr<float>(), values.data_ptr<float>(), absolute.data_ptr<float>(),
        nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {values, absolute};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward);
    module.def("backward", &backward);
}
