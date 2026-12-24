// DTU 7x7 plane-induced grayscale correlation. One warp owns a patch.
// Only the reference plane varies. Cameras and both images are fixed inputs.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

namespace {
using torch::Tensor;

__device__ __forceinline__ float total(float v) {
    #pragma unroll
    for (int bit=16;bit;bit>>=1)
        v += __shfl_xor_sync(0xffffffff, v, bit);
    return v;
}

struct Image {
    const float* values;
    int height, width;

    __device__ float at(int x, int y) const {
        if (unsigned(x)>=unsigned(width) || unsigned(y)>=unsigned(height)) return 0.f;
        return values[y*width+x];
    }

    // Match align_corners=True and zeros outside the image. Round through
    // the normalized coordinate as in the dense grid, including at borders.
    __device__ float sample(float x, float y, float &gx, float &gy) const {
        float sx = 2.f/(width-1), sy = 2.f/(height-1);
        x = ((x*sx-1.f)+1.f)*.5f*(width-1);
        y = ((y*sy-1.f)+1.f)*.5f*(height-1);
        gx = gy = 0.f;
        if (!(x>=-1.f && x<width && y>=-1.f && y<height)) return 0.f;
        int u = __float2int_rd(x), v = __float2int_rd(y);
        float l=(u+1)-x, t=(v+1)-y, r=x-u, b=y-v;
        float a00=at(u,v), a10=at(u+1,v), a01=at(u,v+1), a11=at(u+1,v+1);
        gx = ((a10-a00)*t+(a11-a01)*b) * (.5f*(width-1)) * sx;
        gy = ((a01-a00)*l+(a11-a10)*r) * (.5f*(height-1)) * sy;
        float value = a00*(l*t);
        value = fmaf(a10,r*t,value);
        value = fmaf(a01,l*b,value);
        return fmaf(a11,r*b,value);
    }
};

struct Pair {
    Image reference, neighbor;
    const float *pose, *k, *other;
};

struct Match {
    float a,b;
    float3 slope;
};

__device__ __forceinline__ Match pixel(Pair pair, float2 center, const float* h, int slot) {
    if (slot>=49) return {};
    float u=2.f*center.x+(slot/7-3), v=2.f*center.y+(slot%7-3);
    float rx=(.5f*u-pair.k[2])/pair.k[0], ry=(.5f*v-pair.k[5])/pair.k[4];
    float proj[3];
    #pragma unroll
    for (int d=0;d<3;++d)
        proj[d]=fmaf(ry,h[3*d+1],rx*h[3*d])+h[3*d+2];
    float w=proj[2]+1.e-10f;
    float x=proj[0]/w, y=proj[1]/w;
    float tx=2.f*(pair.other[0]*x+pair.other[2]);
    float ty=2.f*(pair.other[4]*y+pair.other[5]);
    float dx,dy;
    Match m;
    m.a=pair.reference.sample(u,v,dx,dy);
    m.b=pair.neighbor.sample(tx,ty,dx,dy);
    // dB/dq for q = n/d. The homogeneous location is R ray - t (q dot ray).
    float px=2.f*pair.other[0]*dx, py=2.f*pair.other[4]*dy;
    float sx=px/w, sy=py/w, sz=-(px*x+py*y)/w;
    float slope=-(pair.pose[3]*sx+pair.pose[7]*sy+pair.pose[11]*sz);
    m.slope=make_float3(rx*slope, ry*slope, slope);
    return m;
}

__global__ void evaluate(Pair pair, const float2* centers, const float* plane, int count,
                         float* values, float* derivative) {
    int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (id>=count) return;
    int lane=threadIdx.x%32;
    float h[9];
    #pragma unroll
    for (int i=0;i<9;++i) {
        int row=i/3, col=i%3;
        h[i]=pair.pose[4*row+col]-pair.pose[4*row+3]*plane[3*id+col];
    }
    Match a=pixel(pair,centers[id],h,lane);
    Match b=pixel(pair,centers[id],h,lane+32);
    float m=total(a.a+b.a)/49.f, n=total(a.b+b.b)/49.f;
    a.a-=m; a.b-=n;
    if (lane<17) {b.a-=m; b.b-=n;}
    float aa=total(a.a*a.a+b.a*b.a), bb=total(a.b*a.b+b.b*b.b);
    float ab=total(a.a*a.b+b.a*b.b);
    float den=aa*bb+1.e-8f;
    float cost=1.f-(ab*ab)/den;
    float dc=-2.f*ab/den;
    float dv=2.f*(ab*ab/den)/den*aa;
    float da=dc*a.a+dv*a.b, db=dc*b.a+dv*b.b;
    float avg=total(da+db)/49.f;
    da-=avg; db-=avg;
    float gx=total(da*a.slope.x+db*b.slope.x);
    float gy=total(da*a.slope.y+db*b.slope.y);
    float gz=total(da*a.slope.z+db*b.slope.z);
    if (lane==0) {
        bool active=(cost>=0.f && cost<=2.f);
        values[id]=cost<0.f?0.f:(cost>2.f?2.f:cost);
        derivative[3*id]=active?gx:0.f;
        derivative[3*id+1]=active?gy:0.f;
        derivative[3*id+2]=active?gz:0.f;
    }
}

std::vector<Tensor> match(Tensor centers, Tensor plane, Tensor left, Tensor right,
                          Tensor pose, Tensor k, Tensor other) {
    TORCH_CHECK(centers.is_cuda(),"CUDA plane matcher requires CUDA centers");
    for (const Tensor& a : {centers,plane,left,right,pose,k,other}) {
        TORCH_CHECK(a.device()==centers.device() && a.scalar_type()==at::kFloat &&
                    a.is_contiguous() && a.numel()<=INT_MAX, "expected same-device contiguous FP32 data");
    }
    TORCH_CHECK(centers.dim()==2 && centers.size(1)==2 &&
                plane.sizes()==at::IntArrayRef({centers.size(0),3}),"invalid patch centers or planes");
    TORCH_CHECK(k.sizes()==at::IntArrayRef({3,3}) && k.sizes()==other.sizes() &&
                pose.sizes()==at::IntArrayRef({4,4}),"invalid camera matrices");
    TORCH_CHECK(left.dim()==2 && right.dim()==2 && left.size(0)>1 && left.size(1)>1 &&
                right.size(0)>1 && right.size(1)>1,"expected two grayscale images");
    c10::cuda::CUDAGuard guard(centers.device());
    int count=centers.size(0);
    Tensor cost=torch::empty({count},centers.options()), derivative=torch::empty_like(plane);
    Pair inputs={{left.data_ptr<float>(),int(left.size(0)),int(left.size(1))},
                 {right.data_ptr<float>(),int(right.size(0)),int(right.size(1))},
                 pose.data_ptr<float>(),k.data_ptr<float>(),other.data_ptr<float>()};
    if (count) {
        evaluate<<<(count+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
            inputs,reinterpret_cast<const float2*>(centers.data_ptr<float>()),plane.data_ptr<float>(),
            count,cost.data_ptr<float>(),derivative.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {cost,derivative};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,module) {
    module.def("match",&match);
}
