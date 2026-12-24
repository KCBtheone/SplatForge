// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

struct QuadricArc {
    float radius2, radius, slope, length, bend, inverse_x, inverse_y;
    float fraction_x, fraction_y, variance;
};

__device__ QuadricArc quadric_arc(float x, float y, const float* axes) {
    QuadricArc arc{};
    const float x2 = x * x, y2 = y * y;
    arc.radius2 = static_cast<float>(double(x2 + y2) + 1e-7);
    arc.radius = sqrtf(arc.radius2);
    arc.fraction_x = __fdiv_rn(x2, arc.radius2);
    arc.fraction_y = __fdiv_rn(y2, arc.radius2);
    const float sx = fmaxf(fabsf(axes[0]), 1e-8f);
    const float sy = fmaxf(fabsf(axes[1]), 1e-8f);
    arc.inverse_x = copysignf(__frcp_rn(sx * sx), axes[0]);
    arc.inverse_y = copysignf(__frcp_rn(sy * sy), axes[1]);
    const float directional_bend = fmaf(
        arc.inverse_x, arc.fraction_x, arc.inverse_y * arc.fraction_y);
    arc.bend = axes[2] * directional_bend;
    const float precision = fmaf(
        fabsf(arc.inverse_x), arc.fraction_x, fabsf(arc.inverse_y) * arc.fraction_y);
    arc.variance = __fdividef(1.0f, precision);
    const float tangent = (2 * arc.bend) * arc.radius;
    arc.slope = sqrtf(fmaf(tangent, tangent, 1.0f));
    if (arc.bend != 0.0f) {
        const float integrated = __logf(arc.slope + tangent) * __frcp_rn(4 * arc.bend);
        arc.length = static_cast<float>(double(integrated) + 0.5 * arc.radius * arc.slope);
    }
    return arc;
}

extern "C" __global__ void quadric_footprint_forward(
    const float* position, const float* axes, int count, float* cost, bool* valid
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const QuadricArc arc = quadric_arc(position[2LL * i], position[2LL * i + 1], axes + 3LL * i);
    valid[i] = arc.bend != 0 && isfinite(arc.length);
    cost[i] = valid[i] ? __fdividef(arc.length * arc.length, arc.variance) : 0.0f;
}

__device__ void quadric_arc_adjoint(float x, float y, const float* scale, float dcost,
                                      float* gp, float* gs) {
    const QuadricArc arc = quadric_arc(x, y, scale);
    if (arc.bend == 0 || !isfinite(arc.length)) {
        gp[0] = gp[1] = gs[0] = gs[1] = gs[2] = 0.0f;
        return;
    }
    const float grad_length = (2 * dcost * arc.length) / arc.variance;
    const float grad_precision = dcost * arc.length * arc.length;
    const float grad_tangent = grad_length * arc.slope / (2 * arc.bend);
    const float grad_bend = fmaf(2 * grad_tangent, arc.radius, -(grad_length * arc.length / arc.bend));
    const float gx = __fdividef(x * x, arc.radius2);
    const float gy = __fdividef(y * y, arc.radius2);
    const float grad_fraction_x = fmaf(grad_bend * scale[2], arc.inverse_x, grad_precision * fabsf(arc.inverse_x));
    const float grad_fraction_y = fmaf(grad_bend * scale[2], arc.inverse_y, grad_precision * fabsf(arc.inverse_y));
    const float grad_radius = fmaf(2 * arc.bend, grad_tangent,
        -(2 * (grad_fraction_x * gx + grad_fraction_y * gy) / arc.radius));
    const float factor = grad_radius / arc.radius;
    gp[0] = x * (factor + 2 * grad_fraction_x / arc.radius2);
    gp[1] = y * (factor + 2 * grad_fraction_y / arc.radius2);
    gs[0] = -2 * grad_fraction_x * gx / copysignf(fmaxf(fabsf(scale[0]), 1e-8f), scale[0]);
    gs[1] = -2 * grad_fraction_y * gy / copysignf(fmaxf(fabsf(scale[1]), 1e-8f), scale[1]);
    gs[2] = grad_bend * fmaf(arc.inverse_x, gx, arc.inverse_y * gy);
}

extern "C" __global__ void quadric_footprint_backward(
    const float* position, const float* axes, const float* grad, int count,
    float* grad_position, float* grad_axes
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float* gp = grad_position + 2LL * i;
    float* gs = grad_axes + 3LL * i;
    if (grad[i] == 0) {
        gp[0] = gp[1] = gs[0] = gs[1] = gs[2] = 0.0f;
        return;
    }
    const float* scale = axes + 3LL * i;
    const float x = position[2LL * i], y = position[2LL * i + 1];
    quadric_arc_adjoint(x, y, scale, grad[i], gp, gs);
}

template <typename T>
__global__ void stochastic_median_forward(
    const T* peaks, const T* inverse_width, const T* alpha, const T* anchor,
    const T* transmittance, int rays, int layers, T* depth
) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    depth[ray] = 0;
    if (transmittance[ray] > T(.45)) return;
    constexpr int divisions = 8;
    T near = fmax(T(0), anchor[ray] - T(.4));
    T far = fmax(T(0), anchor[ray] + T(.4));
    T samples[divisions + 1];
    const long long offset = static_cast<long long>(ray) * layers;
    for (int level = 0; level < 5; ++level) {
        const T step = (far - near) / T(divisions);
        const int begin = (level == 0) ? 0 : 1;
        const int end = (level == 0) ? divisions + 1 : divisions;
        for (int bin = begin; bin < end; ++bin) samples[bin] = 1;
        for (int layer = 0; layer < layers; ++layer) {
            const long long index = offset + layer;
            const T a = alpha[index];
            if (a == 0) continue;
            const T mean = peaks[index];
            const T inv = inverse_width[index];
            for (int bin = begin; bin < end; ++bin) {
                const T query = fma(T(bin), step, near);
                const T delta = (query - mean) * inv;
                const T window = inv > 0 ? exp(T(-.5) * delta * delta) : T(0);
                const T vacancy = fma(-a, window, T(1));
                samples[bin] *= (query > mean ? T(1) - a : vacancy) / sqrt(vacancy);
            }
        }
        if (level == 0 && (samples[0] < T(.5) || samples[divisions] > T(.5))) return;
        int bracket = 0;
        for (int bin = 1; bin < divisions; ++bin) {
            if (samples[bin] >= T(.5)) bracket = bin;
        }
        far = fma(T(bracket + 1), step, near);
        near = fma(T(bracket), step, near);
        const T near_sample = samples[bracket];
        const T far_sample = samples[bracket + 1];
        samples[0] = near_sample;
        samples[divisions] = far_sample;
    }
    const T change = samples[0] - samples[divisions];
    const T weight = change > 0 ? fmin(T(1), fmax(T(0), (samples[0] - T(.5)) / change)) : T(0);
    depth[ray] = fma(weight, far, (T(1) - weight) * near);
}

template <typename T, int Capacity>
struct DepthQueue {
    const T* keys;
    int indices[Capacity];
    int size = 0;

    __device__ bool precedes(int a, int b) const {
        return keys[a] < keys[b] || (keys[a] == keys[b] && a < b);
    }

    __device__ void push(int index) {
        int slot = size++;
        while (slot > 0) {
            const int parent = (slot - 1) / 2;
            if (!precedes(index, indices[parent])) break;
            indices[slot] = indices[parent];
            slot = parent;
        }
        indices[slot] = index;
    }

    __device__ int pop() {
        const int result = indices[0];
        const int carry = indices[--size];
        int slot = 0;
        for (int child = 1; child < size; child = 2 * slot + 1) {
            if (child + 1 < size && precedes(indices[child + 1], indices[child])) ++child;
            if (!precedes(indices[child], carry)) break;
            indices[slot] = indices[child];
            slot = child;
        }
        indices[slot] = carry;
        return result;
    }
};

template <typename T>
__global__ void solid_blend_order(
    const T* depth, const T* alpha, const long long* arrival,
    const T* depth_4x4, const T* depth_2x2, int width, int first_ray,
    int rays, int layers, long long* order
) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    const int pixel = first_ray + ray;
    const int x = pixel % width, y = pixel / width;
    const long long offset = static_cast<long long>(ray) * layers;
    const T* hit_alpha = alpha + offset;
    long long* output = order + offset;
    DepthQueue<T, 64> outer{depth_4x4 + ((y / 4) * 4 + x / 4) * layers};
    DepthQueue<T, 8> middle{depth_2x2 + ((y / 2) * 8 + x / 2) * layers};
    DepthQueue<T, 4> inner{depth + offset};

    int written = 0;
    auto visit = [&](int index) {
        if (inner.size == 4) output[written++] = inner.pop();
        if (hit_alpha[index] > 0) inner.push(index);
    };

    // The 4x4 stage admits 32 candidates at a time and emits groups
    // of 16. Inside the 2x2 stage each group of four is merged with
    // the retained four before advancing individual pixel queues.
    for (int first = 0; first < layers; first += 32) {
        const int last = min(first + 32, layers);
        for (int i = first; i < last; ++i) outer.push(int(arrival[i]));
        while (outer.size > 32 || (last == layers && outer.size > 0)) {
            int count = min(outer.size, 16);
            while (count > 0) {
                const int group = min(count, 4);
                count -= group;
                for (int i = 0; i < group; ++i) middle.push(outer.pop());
                if (middle.size > 4) {
                    for (int i = 0; i < 4; ++i) visit(middle.pop());
                }
            }
        }
    }
    while (middle.size) visit(middle.pop());
    while (inner.size) output[written++] = inner.pop();
    for (int i = 0; i < layers; ++i) {
        if (hit_alpha[i] <= 0) output[written++] = i;
    }
}

template <typename T>
__global__ void solid_field_forward(
    const T* peak, const T* quadratic, const T* linear, const T* constant,
    const T* opacity, const T* accepted, const T* before, const long long* selected,
    int rays, int layers, T* depth, T* samples, T* occupancy
) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    const long long start = static_cast<long long>(ray) * layers;
    const int surface = int(selected[ray]);
    T crossing = 0;
    if (surface >= 0) {
        const long long hit = start + surface;
        crossing = peak[hit];
        const T transmittance = before[hit];
        if (transmittance * (T(1) - accepted[hit]) < T(.5)) {
            const T amplitude = opacity[hit];
            const T required = static_cast<T>(T(1) / amplitude
                - 0.5 / static_cast<double>(transmittance * amplitude));
            const T shifted = constant[hit] + 2 * log(fmax(required, T(1e-20)));
            const T b = linear[hit];
            const T a = quadratic[hit];
            const T discriminant = fma(-4 * a, shifted, b * b);
            crossing = ((-b - sqrt(fabs(discriminant) + T(1e-9))) / 2) / a;
        }
    }
    depth[ray] = crossing;

    T front = 0, remaining_front = 1;
    T back = 0, remaining_back = 1;
    for (int layer = 0; layer < layers; ++layer) {
        const long long hit = start + layer;
        T a = accepted[hit];
        if (a > 0 && crossing < peak[hit]) {
            const T cost = fma(quadratic[hit] * crossing, crossing, linear[hit] * crossing) + constant[hit];
            a = fmin(T(.99), opacity[hit] * exp(T(-.5) * fmax(T(0), cost)));
        }
        samples[hit] = a;
        if (layer <= surface) {
            front = fma(a, remaining_front, front);
            remaining_front *= T(1) - a;
        } else {
            back = fma(a, remaining_back, back);
            remaining_back *= T(1) - a;
        }
    }
    occupancy[ray] = fma(remaining_front, back, front);
}

template <typename T>
__global__ void surface_forward(
    const T* alpha, const T* depth, const T* color, const T* normal,
    const T* background, int rays, int layers, int round_transmittance, T* accepted_alpha,
    T* transmittance, T* weights, T* maps, int* accepted_count) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    const long long first = static_cast<long long>(ray) * layers;
    double uncapped = 1;
    double remaining = 1;
    double mass = 0;
    double depth_sum = 0;
    double rgb[3] = {};
    double normals[3] = {};
    int count = 0;
    for (int layer = 0; layer < layers; ++layer) {
        const long long hit = first + layer;
        const T raw = alpha[hit];
        uncapped *= T(1) - raw;
        if (round_transmittance) uncapped = static_cast<T>(uncapped);
        const bool accepted = static_cast<T>(uncapped) >= T(1e-4);
        const T a = accepted ? raw : T(0);
        if (accepted) count = layer + 1;
        const T weight = static_cast<T>(remaining) * a;
        remaining *= T(1) - a;
        if (round_transmittance) remaining = static_cast<T>(remaining);
        accepted_alpha[hit] = a;
        weights[hit] = weight;
        transmittance[hit] = remaining;
        mass += weight;
        depth_sum += weight * depth[hit];
        for (int c = 0; c < 3; ++c) {
            rgb[c] += weight * color[3 * hit + c];
            normals[c] += weight * normal[3 * hit + c];
        }
    }
    const long long out = static_cast<long long>(ray) * 8;
    const T tail = static_cast<T>(remaining);
    for (int c = 0; c < 3; ++c) {
        maps[out + c] = static_cast<T>(rgb[c]) + tail * background[c];
        maps[out + 3 + c] = normals[c];
    }
    const T total = static_cast<T>(mass);
    maps[out + 6] = total;
    maps[out + 7] = static_cast<T>(depth_sum) / (total >= T(1e-8) ? total : T(1e-8));
    accepted_count[ray] = count;
}

template <typename T>
__global__ void surface_backward(
    const T* depth, const T* color, const T* normal, const T* background,
    const T* alpha, const T* transmittance, const T* weights, const T* maps,
    const int* accepted_count, const T* alpha_grad, const T* transmittance_grad,
    const T* weight_grad, const T* map_grad, int rays, int layers,
    T* grad_input_alpha, T* grad_depth, T* grad_color, T* grad_normal) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    const long long first = static_cast<long long>(ray) * layers;
    const long long out = static_cast<long long>(ray) * 8;
    const T mass = maps[out + 6];
    const T depth_grad = map_grad[out + 7] / (mass >= T(1e-8) ? mass : T(1e-8));
    const T mass_grad = map_grad[out + 6] -
        (mass >= T(1e-8) ? maps[out + 7] * depth_grad : T(0));
    T remaining_grad = 0;
    for (int c = 0; c < 3; ++c) remaining_grad += map_grad[out + c] * background[c];
    for (int layer = layers - 1; layer >= 0; --layer) {
        const long long hit = first + layer;
        const T weight = weights[hit];
        T g_weight = weight_grad[hit] + mass_grad + depth_grad * depth[hit];
        for (int c = 0; c < 3; ++c) {
            const long long channel = 3 * hit + c;
            g_weight += map_grad[out + c] * color[channel] +
                map_grad[out + 3 + c] * normal[channel];
            grad_color[channel] = weight * map_grad[out + c];
            grad_normal[channel] = weight * map_grad[out + 3 + c];
        }
        grad_depth[hit] = weight * depth_grad;
        const T previous = layer ? transmittance[hit - 1] : T(1);
        remaining_grad += transmittance_grad[hit];
        grad_input_alpha[hit] = layer < accepted_count[ray] ?
            alpha_grad[hit] + previous * (g_weight - remaining_grad) : T(0);
        remaining_grad = alpha[hit] * g_weight + (T(1) - alpha[hit]) * remaining_grad;
    }
}

template <typename T>
__device__ T log_vacancy(T alpha);

template <>
__device__ float log_vacancy(float alpha) {
    return log1pf(-alpha);
}

template <>
__device__ double log_vacancy(double alpha) {
    return log1p(-alpha);
}

template <typename T>
__global__ void pixel_forward(
    const long long* offsets, const T* alpha, const T* color, const T* depth,
    int pixels, T* transmittance, T* maps) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels) return;
    double log_remaining = 0;
    double rgb[3] = {};
    double mass = 0;
    double depth_sum = 0;
    for (long long hit = offsets[pixel]; hit < offsets[pixel + 1]; ++hit) {
        const T remaining = static_cast<T>(exp(log_remaining));
        transmittance[hit] = remaining;
        const T weight = remaining * alpha[hit];
        for (int c = 0; c < 3; ++c) rgb[c] += weight * color[3 * hit + c];
        depth_sum += weight * depth[hit];
        mass += weight;
        log_remaining += log_vacancy(alpha[hit]);
    }
    const long long out = static_cast<long long>(pixel) * 5;
    for (int c = 0; c < 3; ++c) maps[out + c] = rgb[c];
    maps[out + 3] = mass;
    maps[out + 4] = depth_sum;
}

template <typename T>
__global__ void pixel_backward(
    const long long* offsets, const T* alpha, const T* color, const T* depth,
    const T* transmittance, const T* map_grad, int pixels, T* grad_alpha,
    T* grad_color, T* grad_depth) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels) return;
    const long long out = static_cast<long long>(pixel) * 5;
    double tail_weight_grad = 0;
    for (long long hit = offsets[pixel + 1]; hit > offsets[pixel];) {
        --hit;
        const T weight = alpha[hit] * transmittance[hit];
        T g_weight = map_grad[out + 3] + depth[hit] * map_grad[out + 4];
        for (int c = 0; c < 3; ++c) {
            g_weight += color[3 * hit + c] * map_grad[out + c];
            grad_color[3 * hit + c] = weight * map_grad[out + c];
        }
        grad_depth[hit] = weight * map_grad[out + 4];
        grad_alpha[hit] = transmittance[hit] * g_weight -
            static_cast<T>(tail_weight_grad) / (T(1) - alpha[hit]);
        tail_weight_grad += weight * g_weight;
    }
}

template <typename T>
__global__ void bound_forward(
    const T* vertices, const long long* faces, const T* weights, int count,
    int samples, T* output) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= count) return;
    const long long face = static_cast<long long>(sample / samples) * 3;
    const int barycentric = (sample % samples) * 3;
    for (int c = 0; c < 3; ++c) {
        T value = 0;
        for (int j = 0; j < 3; ++j) {
            value += vertices[3 * faces[face + j] + c] * weights[barycentric + j];
        }
        output[3LL * sample + c] = value;
    }
}

template <typename T>
__global__ void bound_backward(
    const T* vertices, const long long* faces, const T* weights, const T* output_grad,
    int count, int samples, bool needs_vertices, bool needs_weights,
    T* grad_vertices, T* grad_weights) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= count) return;
    const long long face = static_cast<long long>(sample / samples) * 3;
    const int barycentric = (sample % samples) * 3;
    for (int j = 0; j < 3; ++j) {
        const long long vertex = 3 * faces[face + j];
        T g_weight = 0;
        for (int c = 0; c < 3; ++c) {
            const T g = output_grad[3LL * sample + c];
            if (needs_vertices) atomicAdd(&grad_vertices[vertex + c], weights[barycentric + j] * g);
            if (needs_weights) g_weight += vertices[vertex + c] * g;
        }
        if (needs_weights) atomicAdd(&grad_weights[barycentric + j], g_weight);
    }
}

template <typename T>
__device__ void grid_position(const T* point, T scale, unsigned* base, T* fraction) {
    for (int k = 0; k < 3; ++k) {
        const T coordinate = point[k] * scale + T(0.5);
        const T lower = floor(coordinate);
        base[k] = static_cast<unsigned>(static_cast<long long>(lower));
        fraction[k] = coordinate - lower;
    }
}

template <typename T>
__device__ unsigned grid_corner(
    int corner, const unsigned* base, const T* fraction,
    unsigned resolution, unsigned entries, T* weights, T* signs) {
    unsigned coordinate[3];
    for (int k = 0; k < 3; ++k) {
        const unsigned offset = (corner >> (2 - k)) & 1;
        coordinate[k] = base[k] + offset;
        weights[k] = offset ? fraction[k] : T(1) - fraction[k];
        signs[k] = offset ? T(1) : T(-1);
    }
    const unsigned index = resolution ?
        coordinate[0] + resolution * (coordinate[1] + resolution * coordinate[2]) :
        coordinate[0] ^ (coordinate[1] * 2654435761u) ^ (coordinate[2] * 805459861u);
    return index % entries;
}

template <typename T>
__global__ void grid_forward(
    const T* points, const T* table, int count, int channels, T scale,
    unsigned resolution, unsigned entries, T* output) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= count) return;
    unsigned base[3];
    T fraction[3];
    grid_position(points + 3LL * point, scale, base, fraction);
    T result[4] = {};
    for (int corner = 0; corner < 8; ++corner) {
        T weights[3], signs[3];
        const long long entry = static_cast<long long>(
            grid_corner(corner, base, fraction, resolution, entries, weights, signs)) * channels;
        const T weight = (weights[0] * weights[1]) * weights[2];
        for (int c = 0; c < channels; ++c) result[c] += table[entry + c] * weight;
    }
    for (int c = 0; c < channels; ++c) {
        output[static_cast<long long>(point) * channels + c] = result[c];
    }
}

template <typename T>
__global__ void grid_backward(
    const T* points, const T* table, const T* output_grad, int count, int channels,
    T scale, unsigned resolution, unsigned entries, bool needs_points, bool needs_table,
    T* grad_points, T* grad_table) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= count) return;
    unsigned base[3];
    T fraction[3];
    grid_position(points + 3LL * point, scale, base, fraction);
    const long long out = static_cast<long long>(point) * channels;
    T result[3] = {};
    for (int corner = 0; corner < 8; ++corner) {
        T weights[3], signs[3];
        const long long entry = static_cast<long long>(
            grid_corner(corner, base, fraction, resolution, entries, weights, signs)) * channels;
        const T weight = (weights[0] * weights[1]) * weights[2];
        T g_weight = 0;
        for (int c = 0; c < channels; ++c) {
            const T grad = output_grad[out + c];
            if (needs_points) g_weight += grad * table[entry + c];
            if (needs_table) atomicAdd(&grad_table[entry + c], grad * weight);
        }
        if (needs_points) {
            result[0] += g_weight * signs[0] * weights[1] * weights[2];
            result[1] += g_weight * weights[0] * signs[1] * weights[2];
            result[2] += g_weight * weights[0] * weights[1] * signs[2];
        }
    }
    if (needs_points) {
        for (int k = 0; k < 3; ++k) grad_points[3LL * point + k] = scale * result[k];
    }
}

template <typename T>
__global__ void grid_double_backward(
    const T* points, const T* table, const T* output_grad,
    const T* adjoint_points, const T* adjoint_table, int count, int channels,
    T scale, unsigned resolution, unsigned entries,
    T* grad_points, T* grad_table, T* grad_output) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= count) return;
    const long long xyz = 3LL * point;
    const long long out = static_cast<long long>(point) * channels;
    unsigned base[3];
    T fraction[3];
    grid_position(points + xyz, scale, base, fraction);
    T point_result[3] = {};
    T output_result[4] = {};
    for (int corner = 0; corner < 8; ++corner) {
        T weights[3], signs[3];
        const long long entry = static_cast<long long>(
            grid_corner(corner, base, fraction, resolution, entries, weights, signs)) * channels;
        const T weight = (weights[0] * weights[1]) * weights[2];
        const T dw[3] = {
            scale * signs[0] * weights[1] * weights[2],
            scale * weights[0] * signs[1] * weights[2],
            scale * weights[0] * weights[1] * signs[2],
        };
        T directional = 0;
        if (adjoint_points) {
            for (int axis = 0; axis < 3; ++axis) {
                directional += adjoint_points[xyz + axis] * dw[axis];
            }
        }
        T value_contraction = 0;
        T table_contraction = 0;
        for (int c = 0; c < channels; ++c) {
            const T grad = output_grad[out + c];
            const T value = table[entry + c];
            const T table_adjoint = adjoint_table ? adjoint_table[entry + c] : T(0);
            if (grad_output) output_result[c] += value * directional + table_adjoint * weight;
            if (grad_table && adjoint_points) atomicAdd(&grad_table[entry + c], grad * directional);
            if (grad_points) {
                value_contraction += grad * value;
                table_contraction += grad * table_adjoint;
            }
        }
        if (grad_points) {
            for (int axis = 0; axis < 3; ++axis) {
                point_result[axis] += table_contraction * dw[axis];
            }
            if (adjoint_points) {
                // Trilinear weights have only mixed second derivatives inside a cell.
                const T mixed01 = scale * scale * signs[0] * signs[1] * weights[2];
                const T mixed02 = scale * scale * signs[0] * weights[1] * signs[2];
                const T mixed12 = scale * scale * weights[0] * signs[1] * signs[2];
                const T* u = adjoint_points + xyz;
                point_result[0] += value_contraction * (mixed01 * u[1] + mixed02 * u[2]);
                point_result[1] += value_contraction * (mixed01 * u[0] + mixed12 * u[2]);
                point_result[2] += value_contraction * (mixed02 * u[0] + mixed12 * u[1]);
            }
        }
    }
    if (grad_points) {
        for (int axis = 0; axis < 3; ++axis) grad_points[xyz + axis] = point_result[axis];
    }
    if (grad_output) {
        for (int c = 0; c < channels; ++c) grad_output[out + c] = output_result[c];
    }
}

__device__ double chart_weight(double x, double y, double z, double radius) {
    const double q = sqrt(x * x + y * y + z * z) / radius;
    const double tail = fmax(1.0 - q, 0.0);
    const double squared = tail * tail;
    return squared * squared * (1.0 + 4.0 * q);
}

__device__ void bernstein(double x, double* basis) {
    const double a = 1.0 - x;
    basis[0] = a * a * a;
    basis[1] = 3.0 * x * a * a;
    basis[2] = 3.0 * x * x * a;
    basis[3] = x * x * x;
}

extern "C" __global__ void chart_basis(
    const double* points, const double* centers, const double* frames,
    const double* heights, int count, int charts, double radius,
    double* coverage, double* values) {
    const long long point = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (point >= count) return;
    const double* p = points + 3 * point;
    double total = 0.0;
    for (int chart = 0; chart < charts; ++chart) {
        const double* c = centers + 3LL * chart;
        total += chart_weight(p[0] - c[0], p[1] - c[1], p[2] - c[2], radius);
    }
    coverage[point] = total;
    if (total < 1e-14) return;

    for (int chart = 0; chart < charts; ++chart) {
        const double* c = centers + 3LL * chart;
        const double* frame = frames + 9LL * chart;
        const double* height = heights + 16LL * chart;
        const double x = p[0] - c[0], y = p[1] - c[1], z = p[2] - c[2];
        const double u = x * frame[0] + y * frame[3] + z * frame[6];
        const double v = x * frame[1] + y * frame[4] + z * frame[7];
        const double normal = x * frame[2] + y * frame[5] + z * frame[8];
        const double weight = chart_weight(x, y, z, radius) / total;
        double row[4], column[4], patch[16];
        bernstein(0.5 + u / (2.0 * radius), row);
        bernstein(0.5 + v / (2.0 * radius), column);
        double fitted = 0.0;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                const int k = 4 * i + j;
                patch[k] = row[i] * column[j];
                fitted += patch[k] * height[k];
            }
        }
        const double residual = (normal - fitted) / radius;
        double* out = values + 32 * (point * charts + chart);
        for (int k = 0; k < 16; ++k) {
            out[k] = patch[k] * weight;
            out[16 + k] = out[k] * residual;
        }
    }
}

__device__ void control_jacobian(
    const double* gradient, const double* delta, int controls, double* jacobian) {
    double jac[9] = {};
    for (int control = 0; control < controls; ++control) {
        for (int y = 0; y < 3; ++y) {
            const double change = delta[3LL * control + y];
            for (int x = 0; x < 3; ++x) {
                jac[3 * y + x] += gradient[3LL * control + x] * change;
            }
        }
    }
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            const int term = 3 * y + x;
            jacobian[term] = jac[term] + (x == y);
        }
    }
}

extern "C" __global__ void apply_controls(
    const double* centers, const double* influence, const double* gradient,
    const double* support, const double* delta, int count, int probes, int controls,
    double* moved, double* jacobian, double* support_jacobian) {
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    // The operator stores probe gradients at separate points around the centers.
    if (index < count) {
        const long long offset = index * controls;
        double translation[3] = {};
        for (int control = 0; control < controls; ++control) {
            for (int axis = 0; axis < 3; ++axis) {
                translation[axis] += influence[offset + control] * delta[3LL * control + axis];
            }
        }
        for (int axis = 0; axis < 3; ++axis) {
            moved[3 * index + axis] = centers[3 * index + axis] + translation[axis];
        }
        control_jacobian(gradient + 3 * offset, delta, controls, jacobian + 9 * index);
    } else if (index - count < probes) {
        const long long probe = index - count;
        control_jacobian(
            support + 3 * probe * controls, delta, controls, support_jacobian + 9 * probe);
    }
}

// Perspective tangent disks. One thread traverses the depth-ordered list
// of a pixel's tile. A reverse traversal uses O(1) saved state per pixel.
namespace sf_disk {
struct Pixel {
    int tile, index;
    float x, y, rx, ry;
    __device__ Pixel(int w, int h, const float* k) {
        int slot = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = (w + 15) / 16;
        tile = slot / 256;
        int col = 16 * (tile % stride) + (slot % 16);
        int row = 16 * (tile / stride) + ((slot / 16) % 16);
        index = col < w && row < h ? row * w + col : -1;
        x = col + .5f;
        y = row + .5f;
        rx = (x - k[2]) / k[0];
        ry = (y - k[5]) / k[4];
    }
};

struct Hit {
    float a, b, d, e, inv, u, v, z, response, alpha;
    bool filtered;
    __device__ bool sample(const Pixel& p, const float* r, float near_plane) {
        // Solve C + (u U + v V) = z (rx, ry, 1) after eliminating z.
        a = r[0] - p.rx * r[2];
        b = r[3] - p.rx * r[5];
        d = r[1] - p.ry * r[2];
        e = r[4] - p.ry * r[5];
        float det = a*e - b*d;
        if (fabsf(det) < 1.e-22f) return false;
        inv = 1.f / det;
        float hx = p.rx * r[8] - r[6], hy = p.ry * r[8] - r[7];
        u = (e*hx - b*hy)*inv;
        v = (a*hy - d*hx)*inv;
        z = r[8] + u*r[2] + v*r[5];
        if (z < near_plane || !isfinite(z)) return false;
        float dx = p.x - r[9], dy = p.y - r[10];
        float screen = 2.f*(dx*dx + dy*dy), local = u*u + v*v;
        filtered = screen < local;
        float cost = filtered ? screen : local;
        if (cost > 11.09f) return false;  // Even unit opacity would be below 1/255.
        response = expf(-.5f*cost);
        alpha = fminf(.99f, r[17]*response);
        return alpha >= 1.f/255.f;
    }
};
}  // namespace sf_disk

__global__ void disk_forward(
    const float* rows, const float* k, const int* offsets, const int* ids,
    int width, int height, float near_plane, float depth_scale,
    float* image, float* moments, int* stop) {
    sf_disk::Pixel p(width, height, k);
    if (p.index < 0) return;
    float t = 1.f, m1 = 0, m2 = 0, vals[10] = {};
    int last = -1, median = -1;
    for (int j = offsets[p.tile]; j < offsets[p.tile + 1]; ++j) {
        const float* r = rows + 18*ids[j];
        sf_disk::Hit h;
        if (!h.sample(p, r, near_plane)) continue;
        float after = t*(1.f - h.alpha);
        if (after < 1.e-4f) break;
        float w = t*h.alpha;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            vals[c] += w*r[14+c];
            vals[5+c] += w*r[11+c];
        }
        vals[3] += w;
        vals[4] += w*h.z;
        if (t > .5f) {
            vals[8] = h.z;
            median = j;
        }
        // Removing the constant term in the depth map leaves variance invariant.
        float m = depth_scale / h.z;
        m1 += w*m;
        m2 += w*m*m;
        t = after;
        last = j;
    }
    vals[9] = vals[3]*m2 - m1*m1;
    #pragma unroll
    for (int c = 0; c < 10; ++c) image[10*p.index+c] = vals[c];
    moments[3*p.index] = t;
    moments[3*p.index+1] = m1;
    moments[3*p.index+2] = m2;
    stop[2*p.index] = last;
    stop[2*p.index+1] = median;
}

__global__ void disk_backward(
    const float* rows, const float* k, const int* offsets, const int* ids,
    int width, int height, float near_plane, float depth_scale,
    const float* image, const float* moments, const int* stop,
    const float* upstream, float* grad) {
    sf_disk::Pixel p(width, height, k);
    if (p.index < 0) return;
    const float* g = upstream + 10*p.index;
    const float* state = moments + 3*p.index;
    float t = state[0], m1 = state[1], m2 = state[2];
    float mass = image[10*p.index+3], tail = 0.f;
    int median = stop[2*p.index+1];
    for (int j = stop[2*p.index]; j >= offsets[p.tile]; --j) {
        const float* r = rows + 18*ids[j];
        sf_disk::Hit h;
        if (!h.sample(p, r, near_plane)) continue;
        float* dr = grad + 18*ids[j];
        t /= 1.f - h.alpha;
        float w = t*h.alpha, m = depth_scale/h.z;
        float dw = g[3] + h.z*g[4] + g[9]*(m2 + m*(mass*m - 2.f*m1));
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            dw += g[c]*r[14+c] + g[5+c]*r[11+c];
            atomicAdd(dr+14+c, w*g[c]);
            atomicAdd(dr+11+c, w*g[5+c]);
        }
        float da = t*(dw - tail);
        tail += h.alpha*(dw - tail);
        float dz = w*g[4] - 2.f*w*g[9]*(m/h.z)*(mass*m - m1);
        if (j == median) dz += g[8];
        atomicAdd(dr+17, da*h.response);
        float dc = -.5f*da*r[17]*h.response;
        float sx = 0, sy = 0;
        if (h.filtered) {
            // The low-pass depth adjoint treats (u,v) as fixed.
            atomicAdd(dr+9, 4.f*dc*(r[9]-p.x));
            atomicAdd(dr+10, 4.f*dc*(r[10]-p.y));
        } else {
            // Implicit adjoint of the 2x2 intersection solve.
            float gu = 2.f*h.u*dc + r[2]*dz;
            float gv = 2.f*h.v*dc + r[5]*dz;
            sx = (h.e*gu - h.d*gv)*h.inv;
            sy = (h.a*gv - h.b*gu)*h.inv;
        }
        float dcenter[3] = {-sx, -sy, dz+p.rx*sx+p.ry*sy};
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            atomicAdd(dr+6+c, dcenter[c]);
            atomicAdd(dr+c, h.u*dcenter[c]);
            atomicAdd(dr+3+c, h.v*dcenter[c]);
        }
    }
}

// Quadratic patches. Positions and rotations are transformed into camera
// coordinates once. Axial signs are preserved for saddle support.
namespace sf_patch {
// Match the FP32 tensor path at a grazing root. The rounded product
// is observable when the two quadratic terms nearly cancel.
__device__ float rounded_mad(float a, float b, float c) { return __fadd_rn(__fmul_rn(a,b),c); }

constexpr int pitch = 23;
struct Line {
    float dx, dy, dz;
    float a, b, c, disc;
    __device__ Line(const float* r, float x, float y) {
        dx = sf_patch::rounded_mad(x,r[3],y*r[6]) + r[9];
        dy = sf_patch::rounded_mad(x,r[4],y*r[7]) + r[10];
        dz = sf_patch::rounded_mad(x,r[5],y*r[8]) + r[11];
        const float u = r[20], v = r[21], w = r[22];
        a = sf_patch::rounded_mad(u*dx,dx,v*dy*dy);
        b = sf_patch::rounded_mad(-w,dz,2.f*sf_patch::rounded_mad(u*r[0],dx,v*r[1]*dy));
        c = sf_patch::rounded_mad(-w,r[2],sf_patch::rounded_mad(u*r[0],r[0],v*r[1]*r[1]));
        disc = float(double(b)*b - 4.*a*c);
    }
    __device__ bool intersect(const float* r, float max_cost, float& depth,
                              float& response, int& side) const {
        if (a == 0 || !(disc >= 0.f)) return false;
        float half_inv = __frcp_rn(2.f*a), delta = sqrtf(disc)*half_inv;
        double center = -double(b)*half_inv;
        side = a > 0 ? -1 : 1;
        #pragma unroll
        for (int i=0; i<2; ++i,side=-side) {
            depth = float(center + double(side*delta));
            const float px = sf_patch::rounded_mad(depth,dx,r[0]), py = sf_patch::rounded_mad(depth,dy,r[1]);
            // The integrated length is bounded below by half the radius.
            if (fabsf(r[20])*px*px + fabsf(r[21])*py*py > 4.01f*max_cost) continue;
            const QuadricArc arc = quadric_arc(px,py,r+12);
            if (arc.bend == 0 || !isfinite(arc.length)) continue;
            float cost = __fdividef(arc.length*arc.length,arc.variance);
            if (cost <= max_cost) {
                response = expf(-.5f*cost);
                return true;
            }
        }
        return false;
    }
};

__device__ void differentiate(const float* r, float* dr, const Line& line,
        float x, float y, int side, float depth, float response, float da, float zd,
        const float* normal, float inverse_length, float weight, const float* g) {
    float hit[2] = {sf_patch::rounded_mad(depth,line.dx,r[0]),sf_patch::rounded_mad(depth,line.dy,r[1])};
    float dpos[2], ds[3];
    quadric_arc_adjoint(hit[0],hit[1],r+12,-.5f*da*r[15]*response,dpos,ds);

    float gn[3], dot = 0.f;
    #pragma unroll
    for (int c=0;c<3;++c) {
        gn[c] = weight*(r[3+c]*g[5] + r[6+c]*g[6] + r[9+c]*g[7]);
        dot += gn[c]*normal[c];
    }
    #pragma unroll
    for (int c=0;c<3;++c) {
        gn[c] = inverse_length*(gn[c] - dot*normal[c]);
    }
    // The normal and the arc depend on signed axes. The author adjoint
    // treats those axes as constant only in the quadratic root solve.
    dpos[0] += 2.f*gn[0]*r[20];
    dpos[1] += 2.f*gn[1]*r[21];
    ds[0] -= 4.f*gn[0]*hit[0]*r[20]/r[12];
    ds[1] -= 4.f*gn[1]*hit[1]*r[21]/r[13];
    ds[2] += gn[2]*r[22]*r[22];
    zd += dpos[0]*line.dx + dpos[1]*line.dy;
    float slope = line.disc > 0 ? side/sqrtf(line.disc) : 0.f;
    float inv = __frcp_rn(2.f*line.a);
    float qa = float(2.f*(zd*inv)*(-double(depth) - double(line.c)*slope));
    float qb = float(double(zd)*(double(line.b)*slope - 1.)*inv);
    float qc = -zd*slope;
    float go[3] = {dpos[0] + 2.f*r[20]*sf_patch::rounded_mad(qb,line.dx,qc*r[0]),
                   dpos[1] + 2.f*r[21]*sf_patch::rounded_mad(qb,line.dy,qc*r[1]), -qc*r[22]};
    float gd[3] = {dpos[0]*depth + 2.f*r[20]*sf_patch::rounded_mad(qb,r[0],qa*line.dx),
                   dpos[1]*depth + 2.f*r[21]*sf_patch::rounded_mad(qb,r[1],qa*line.dy), -qb*r[22]};
    #pragma unroll
    for (int c=0;c<3;++c) {
        atomicAdd(dr+c,go[c]);
        atomicAdd(dr+3+c,x*gd[c]+weight*g[5]*normal[c]);
        atomicAdd(dr+6+c,y*gd[c]+weight*g[6]*normal[c]);
        atomicAdd(dr+9+c,gd[c]+weight*g[7]*normal[c]);
        atomicAdd(dr+12+c,ds[c]);
        atomicAdd(dr+16+c,weight*g[c]);
    }
    atomicAdd(dr+15,da*response);
}

struct Queue {
    int code[8], size;
    float z[8], response[8];
    __device__ void clear() {
        size=0;
        #pragma unroll
        for(int i=0;i<8;++i) { z[i]=3.40282346e38f; code[i]=0; response[i]=0.f; }
    }
    __device__ void insert(float d, int location, float power) {
        // Stable insertion in a fixed-size register queue.
        #pragma unroll
        for(int i=0;i<8;++i) {
            if (d<z[i]) {
                float old_z=z[i], old_power=response[i];
                int old_id=code[i];
                z[i]=d; code[i]=location; response[i]=power;
                d=old_z; location=old_id; power=old_power;
            }
        }
        ++size;
    }
    __device__ void advance() {
        #pragma unroll
        for(int i=0;i<7;++i) { z[i]=z[i+1]; code[i]=code[i+1]; response[i]=response[i+1]; }
        --size;
        z[7]=3.40282346e38f;
    }
};
} // namespace sf_patch

__global__ void patch_keys(
        const float* rows, const float* k, const float* bounds,
        const int* rect, const int* ends, int n, int columns, float max_cost,
        long long* keys, int* indices) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int start=i==0?0:ends[i-1];
    if (start==ends[i]) return;
    const float* r=rows+sf_patch::pitch*i;
    const float* b=bounds+4*i;
    const int* box=rect+4*i;
    for(int v=box[1];v<box[3];++v) {
        for(int u=box[0];u<box[2];++u) {
            // Use a representative ray per patch per tile to establish arrival order.
            float px=fminf(16*u+15,fmaxf(16*u,(b[0]+b[2])*.5f));
            float py=fminf(16*v+15,fmaxf(16*v,(b[1]+b[3])*.5f));
            sf_patch::Line line(r,(px-k[2])/k[0],(py-k[5])/k[4]);
            float depth, response;
            int side;
            bool found=line.intersect(r,max_cost,depth,response,side);
            float key_depth=found?fmaxf(0.f,depth):r[19];
            keys[start]=(static_cast<long long>(v*columns+u)<<32) | __float_as_uint(key_depth);
            indices[start++]=i;
        }
    }
}

// Both passes replay the same local queue. The adjoint recovers the
// remaining contributions from the saved image and the blended prefix.
template<bool Backward>
__global__ void patch_pixels(
        const float* rows, const float* k, const int* offsets, const int* indices,
        int width, int height, float max_cost, float* image, int* median,
        const float* upstream, float* gradients) {
    sf_disk::Pixel p(width,height,k);
    if(p.index<0) return;
    sf_patch::Queue q;
    q.clear();
    float* out=image+12*p.index;
    const float* g=Backward?upstream+12*p.index:nullptr;
    float acc[8]={}, t=1.f, m1=0.f, m2=0.f, median_z=0.f, curvature=0.f;
    int mid=-1;
    int end=offsets[p.tile+1];
    for(int j=offsets[p.tile];j<end || q.size;++j) {
        if(q.size==8 || j>=end) {
            float depth=q.z[0], response=q.response[0];
            int code=q.code[0], index=abs(code)-1;
            q.advance();
            const float* r=rows+index*sf_patch::pitch;
            float alpha=fminf(.99f,response*r[15]), after=t*(1.f-alpha);
            if (after<.0001f) break;
            sf_patch::Line ray(r,p.rx,p.ry);
            float nx=2.f*r[20]*sf_patch::rounded_mad(depth,ray.dx,r[0]);
            float ny=2.f*r[21]*sf_patch::rounded_mad(depth,ray.dy,r[1]);
            float nz=-r[22];
            float inverse_length=(nx*ray.dx+ny*ray.dy+nz*ray.dz>0?-1.f:1.f)
                                /sqrtf(nx*nx+ny*ny+nz*nz+1.e-6f);
            float n[3]={nx*inverse_length,ny*inverse_length,nz*inverse_length};
            float w=t*alpha, m=(20.f/99.8f)/depth;
            int scan=min(j,end);
            if(!Backward) {
                if(t>.5f) { median_z=depth; mid=scan; }
                float den=1.f+(nx*nx+ny*ny)*r[14]*r[14];
                curvature+=w*(4.f*r[20]*r[21]*r[14]*r[14])/(den*den);
                m1+=w*m;
                m2+=w*m*m;
            }
            float f[8]={r[16],r[17],r[18],1.f,depth,
                        r[3]*n[0]+r[4]*n[1]+r[5]*n[2],
                        r[6]*n[0]+r[7]*n[1]+r[8]*n[2],
                        r[9]*n[0]+r[10]*n[1]+r[11]*n[2]};
            float da=0;
            #pragma unroll
            for(int c=0;c<8;++c) {
                acc[c]+=w*f[c];
                if(Backward) da+=g[c]*(t*f[c]-(out[c]-acc[c])/(1.f-alpha));
            }
            if(Backward) {
                float zd=w*g[4]-2.f*w*g[9]*m/depth*(out[3]*m-out[11]);
                if(scan==median[p.index]) zd+=g[8];
                sf_patch::differentiate(r,gradients+index*sf_patch::pitch,ray,
                    p.rx,p.ry,code>0?1:-1,depth,response,da,zd,n,inverse_length,w,g);
            }
            t=after;
        }
        if(j<end) {
            int index=indices[j];
            const float* r=rows+sf_patch::pitch*index;
            if(r[15]<1.f/255.f) continue;
            sf_patch::Line ray(r,p.rx,p.ry);
            float z, power;
            int side;
            if(ray.intersect(r,max_cost,z,power,side) && z>0 && r[15]*power>=1.f/255.f)
                q.insert(z,side*(index+1),power);
        }
    }
    if(!Backward) {
        #pragma unroll
        for(int c=0;c<8;++c) out[c]=acc[c];
        out[8]=median_z;
        out[9]=acc[3]*m2-m1*m1;
        out[10]=curvature;
        out[11]=m1;
        median[p.index]=mid;
    }
}

// Stochastic solids. Rectangular supports are refined twice before per-ray
// compositing. Warp merges keep a half-full queue across successive groups.
namespace sf_solid {
constexpr int pitch=22;
struct Ray {
    float x, y;
    __device__ Ray(float px, float py, const float* k) :
        x((px-k[2])/k[0]), y((py-k[5])/k[4]) {}
    __device__ float project(float a, float b, float c) const {
        return (a*x+b*y)+c;
    }
    __device__ float sort_distance(const float* r) const {
        float v=project(project(r[0],r[1],r[2]),project(r[1],r[3],r[4]),project(r[2],r[4],r[5]));
        return -project(r[6],r[7],r[8])*sqrtf(1.f+x*x+y*y)/fmaxf(v,1.e-5f);
    }
};
__device__ unsigned int rank(float depth) {
    return __float_as_uint(depth) ^ (__float_as_int(depth)<0 ? 0xffffffffu : 0x80000000u);
}
using Key=unsigned long long;
template<int Width>
__device__ Key merge(Key value, int lane, int stride, bool ascending) {
    for(int delta=stride;delta>0;delta>>=1) {
        Key other=__shfl_xor_sync(0xffffffffu,value,delta,Width);
        bool lower=((lane & delta)==0)==ascending;
        if(lower ? other<value : other>value) value=other;
    }
    return value;
}
template<int Width>
__device__ Key sort_group(Key value, int lane) {
    #pragma unroll
    for(int size=2;size<=Width;size*=2)
        value=merge<Width>(value,lane,size/2,(lane&size)==0);
    return value;
}
} // namespace sf_solid

__global__ void solid_keys(const float* rows,const float* k,const int* rect,
        const int* ends,int n,int columns,long long* keys,int* ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int slot=i?ends[i-1]:0;
    if(slot==ends[i]) return;
    const float* r=rows+sf_solid::pitch*i;
    const int* box=rect+4*i;
    for(int y=box[1];y<box[3];++y) {
        for(int x=box[0];x<box[2];++x) {
            float lx=16*x, ly=16*y;
            bool ox=r[14]<lx || r[14]>lx+15, oy=r[15]<ly || r[15]>ly+15;
            float px=r[14],py=r[15];
            if(ox||oy) {
                float ex=px<lx?lx:lx+15, ey=py<ly?ly:ly+15;
                float tx=px-r[17]*(py-ey)/fmaxf(r[18],1.e-12f);
                float ty=py-r[17]*(px-ex)/fmaxf(r[16],1.e-12f);
                px=oy?fmaxf(lx,fminf(lx+15,tx)):ex;
                py=ox?fmaxf(ly,fminf(ly+15,ty)):ey;
            }
            float distance=sf_solid::Ray(px,py,k).sort_distance(r);
            keys[slot]=(static_cast<long long>(y*columns+x)<<32)|sf_solid::rank(fmaxf(-8.f,distance));
            ids[slot++]=i;
        }
    }
}

template<int Cell>
__global__ void solid_refine(const float* rows,const float* k,const int* offsets,
        const int* ids,int columns,int* result) {
    constexpr int dim=16/Cell, count=dim*dim;
    constexpr int width=Cell==4?32:4;
    int tid=blockDim.x*blockIdx.x+threadIdx.x;
    int lane=tid%width, group=tid/width;
    int tile=group/count, index=group%count;
    int x=index%dim,y=index/dim;
    int first=offsets[tile], n=offsets[tile+1]-first;
    if(!n) return;
    int parent=(y/2)*4+x/2;
    int source=Cell==4?first:first*16+parent*n;
    int base=first*count+index*n;
    sf_solid::Ray ray(16*(tile%columns)+Cell*x+.5f*Cell,16*(tile/columns)+Cell*y+.5f*Cell,k);
    sf_solid::Key keep=~0ull;
    for(int step=0;step<n;step+=width) {
        int j=step+lane;
        sf_solid::Key incoming=~0ull;
        if(j<n) {
            int id=ids[source+j];
            float depth=ray.sort_distance(rows+sf_solid::pitch*id);
            incoming=(static_cast<sf_solid::Key>(sf_solid::rank(depth))<<32)|unsigned(id);
        }
        incoming=sf_solid::sort_group<width>(incoming,lane);
        if(step==0) {
            keep=incoming;
        } else {
            incoming=__shfl_xor_sync(0xffffffffu,incoming,width-1,width);
            sf_solid::Key low=keep<incoming?keep:incoming;
            sf_solid::Key high=keep<incoming?incoming:keep;
            low=sf_solid::merge<width>(low,lane,width/2,true);
            keep=sf_solid::merge<width>(high,lane,width/2,true);
            result[base+step-width+lane]=int(low);
        }
    }
    int tail=((n-1)/width)*width+lane;
    if(tail<n) result[base+tail]=int(keep);
}

namespace sf_solid {
struct Quadratic {
    float px,py,pz,a,b,t;
    __device__ Quadratic(const Ray& ray,const float* r) {
        px=ray.project(r[0],r[1],r[2]);
        py=ray.project(r[1],r[3],r[4]);
        pz=ray.project(r[2],r[4],r[5]);
        a=fmaxf(1.e-12f,ray.project(px,py,pz));
        b=ray.project(r[6],r[7],r[8]);
        t=-b/a;
    }
    __device__ float response(const float* r) const {
        return expf(-.5f*fmaxf(0.f,r[9]+b*t));
    }
    __device__ float front(float z,const float* r,float peak) const {
        return z<t?expf(-.5f*fmaxf(0.f,r[9]+fmaf(a*z,z,2.f*b*z))):peak;
    }
};

struct Window {
    int id[4], size;
    float z[4], value[4];
    __device__ void clear() {
        size=0;
        #pragma unroll
        for(int i=0;i<4;++i) { z[i]=3.40282346e38f; id[i]=2147483647; value[i]=0; }
    }
    __device__ void insert(int j,float depth,float peak) {
        #pragma unroll
        for(int i=0;i<4;++i) {
            if(depth<z[i] || (depth==z[i] && j<id[i])) {
                float old=z[i], val=value[i];
                int previous=id[i];
                z[i]=depth; id[i]=j; value[i]=peak;
                depth=old; j=previous; peak=val;
            }
        }
        ++size;
    }
    __device__ void pop() {
        #pragma unroll
        for(int i=0;i<3;++i) { z[i]=z[i+1]; id[i]=id[i+1]; value[i]=value[i+1]; }
        --size;
        z[3]=3.40282346e38f; id[3]=2147483647;
    }
};
} // namespace sf_solid

// Pass 0 finds the first half-transmittance surface. Pass 1 evaluates the
// field there. Pass 2 accumulates the adjoints of the blended quantities.
template<int Pass>
__global__ void solid_pixels(const float* rows,const float* k,const int* offsets,
        const int* ids,int width,int height,float near_plane,float ndc,
        float* image,int* selected,const float* upstream,float* grad,float* votes) {
    sf_disk::Pixel p(width,height,k);
    if(p.index<0) return;
    sf_solid::Ray ray(p.x,p.y,k);
    int start=offsets[p.tile], n=offsets[p.tile+1]-start;
    int cell=((p.index/width)%16)/2*8+((p.index%width)%16)/2;
    int first=start*64+cell*n;
    sf_solid::Window win;
    win.clear();
    float* out=image+11*p.index;
    const float* g=Pass==2?upstream+11*p.index:nullptr;
    float trans=1.f, vacancy=1.f, m1=0.f, m2=0.f;
    float acc[7]={}, surface=Pass==0?0.f:out[7];
    int median=-1;
    for(int j=0;j<n || win.size;++j) {
        if(win.size==4 || j>=n) {
            int id=win.id[0];
            const float* r=rows+sf_solid::pitch*id;
            float z=win.z[0], power=win.value[0];
            win.pop();
            float alpha=fminf(.99f,r[10]*power);
            float after=trans*(1.f-alpha);
            if(after<1.e-4f) break;
            sf_solid::Quadratic h(ray,r);
            if(Pass==1) {
                vacancy*=1.f-fminf(.99f,r[10]*h.front(surface,r,power));
            } else {
                float il=-1.f/sqrtf(h.px*h.px+h.py*h.py+h.pz*h.pz+1.e-7f);
                float f[7]={r[11],r[12],r[13],1.f,h.px*il,h.py*il,h.pz*il};
                float da=0.f;
                float w=trans*alpha, m=ndc/z;
                #pragma unroll
                for(int c=0;c<7;++c) {
                    acc[c]=fmaf(w,f[c],acc[c]);
                    if(Pass==2) da+=g[c]*(trans*f[c]-(out[c]-acc[c])/(1.f-alpha));
                }
                if(Pass==0) {
                    m1+=w*m;
                    m2+=w*m*m;
                    if(trans>.5f) {
                        median=id;
                        surface=z;
                        if(after<.5f) {
                            float target=float(double(1.f/r[10]) - .5/double(trans*r[10]));
                            float edge=r[9]+2.f*logf(fmaxf(1.e-20f,target));
                            float disc=fmaf(-4.f*h.a,edge,4.f*h.b*h.b);
                            surface=(-h.b-.5f*sqrtf(fabsf(disc)+1.e-9f))/h.a;
                        }
                    }
                } else {
                    float* dr=grad+sf_solid::pitch*id;
                    float dz=-2.f*w*g[8]*m/z*(out[3]*m-out[9]);
                    if(id==selected[p.index]) dz+=g[7];
                    float ca=0.f,cb=0.f,cc=0.f,opacity=0.f;
                    if(g[10]!=0.f) {
                        float fp=h.front(surface,r,power), hit=fminf(.99f,r[10]*fp);
                        float df=g[10]*(1.f-out[10]-vacancy*hit)/(1.f-hit);
                        vacancy*=1.f-hit;
                        if(surface<z) {
                            opacity=df*fp;
                            cc=-.5f*opacity*r[10];
                            ca=surface*surface*cc;
                            cb=2.f*surface*cc;
                        } else {
                            da+=df;
                        }
                    }
                    float response_grad=da*r[10]*power;
                    float cost_grad=-.5f*response_grad;
                    ca+=z*(z*cost_grad-dz/h.a);
                    cb+=2.f*z*cost_grad-dz/h.a;
                    cc+=cost_grad;
                    float dot=g[4]*f[4]+g[5]*f[5]+g[6]*f[6];
                    float u=w*il*(g[4]-f[4]*dot)+ca*ray.x;
                    float v=w*il*(g[5]-f[5]*dot)+ca*ray.y;
                    float l=w*il*(g[6]-f[6]*dot)+ca;
                    atomicAdd(dr,u*ray.x);
                    atomicAdd(dr+1,u*ray.y+v*ray.x);
                    atomicAdd(dr+2,u+l*ray.x);
                    atomicAdd(dr+3,v*ray.y);
                    atomicAdd(dr+4,v+l*ray.y);
                    atomicAdd(dr+5,l);
                    atomicAdd(dr+6,cb*ray.x);
                    atomicAdd(dr+7,cb*ray.y);
                    atomicAdd(dr+8,cb);
                    atomicAdd(dr+9,cc);
                    atomicAdd(dr+10,power*da+opacity);
                    #pragma unroll
                    for(int c=0;c<3;++c) atomicAdd(dr+11+c,w*g[c]);
                    // Separate NDC statistics. These votes do not affect the
                    // 3D center's physical derivative through the polynomial.
                    float dx=(p.x-.5f)-r[14], dy=(p.y-.5f)-r[15];
                    float gx=.5f*width*response_grad*(r[19]*dx+r[20]*dy);
                    float gy=.5f*height*response_grad*(r[20]*dx+r[21]*dy);
                    atomicAdd(votes+3*id,gx);
                    atomicAdd(votes+3*id+1,gy);
                    atomicAdd(votes+3*id+2,fabsf(gx)+fabsf(gy));
                }
            }
            trans=after;
        }
        if(j<n) {
            int id=ids[first+j];
            const float* r=rows+sf_solid::pitch*id;
            sf_solid::Quadratic h(ray,r);
            if(h.t>=near_plane) {
                float value=h.response(r);
                if(r[10]*value>=1.f/255.f) win.insert(id,h.t,value);
            }
        }
    }
    if(Pass==0) {
        #pragma unroll
        for(int c=0;c<7;++c) out[c]=acc[c];
        out[7]=surface;
        out[8]=m2*acc[3]-m1*m1;
        out[9]=m1;
        out[10]=0;
        selected[p.index]=median;
    }
    if(Pass==1) out[10]=1.f-vacancy;
}

// Stochastic solids. The same sorted tile spans support regular pixels
// and differentiable ray queries projected from another camera.
namespace sf_stochastic {
constexpr int stride = 16;
constexpr int channels = 11;
struct Profile {
    float x, y, shape, a;
    __device__ Profile(const float* r, float2 q) {
        x=(q.x-r[0])/r[2];
        y=fmaf(-r[3],x,q.y-r[1])/r[4];
        shape=expf(-.5f*(x*x+y*y));
        a=fminf(.99f, r[9]*shape);
    }
    __device__ float range(const float* r) const {
        return r[7]+x*r[5]+y*r[6];
    }
};
__device__ float mapped(float t, float len, float near_z, float factor) {
    return factor/fmaxf(near_z,t/len);
}
} // namespace sf_stochastic

__global__ void stochastic_keys(const float* rows,const int* rect,const int* end,
        int count,int cols,long long* keys,int* ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int slot=i?end[i-1]:0;
    if(slot==end[i]) return;
    const int* b=rect+4*i;
    unsigned dist=__float_as_uint(rows[i*sf_stochastic::stride+7]);
    for(int y=b[1];y<b[3];++y) {
        for(int x=b[0];x<b[2];++x,++slot) {
            keys[slot]=(static_cast<long long>(y*cols+x)<<32)|dist;
            ids[slot]=i;
        }
    }
}

template<bool Emit, bool Query>
__global__ void stochastic_hits(const float* rows,const int* offsets,const int* ids,
        const float2* rays,const int* tiles,int n,float near_z,float factor,
        int* counts,const int* ends,float4* hit,float* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float2 q=rays[i];
    int cell=tiles[i], m=0;
    int cursor=Emit && i?ends[i-1]:0;
    float len=sqrtf(1.f+q.x*q.x+q.y*q.y);
    float trans=1.f, acc[9]={}, anchor=0.f;
    for(int j=offsets[cell];j<offsets[cell+1];++j) {
        int id=ids[j];
        const float* r=rows+sf_stochastic::stride*id;
        sf_stochastic::Profile p(r,q);
        if(p.a<1.f/255.f) continue;
        float next=trans*(1.f-p.a);
        if(next<1.e-4f) break;
        if(Emit) {
            float t=p.range(r);
            hit[cursor+m]=make_float4(t,r[8],p.a,__int_as_float(id));
            if(trans>.5f) anchor=t;
            if(!Query) {
                float w=trans*p.a;
                #pragma unroll
                for(int c=0;c<3;++c) {
                    acc[c]=fmaf(w,r[10+c],acc[c]);
                    acc[4+c]=fmaf(w,r[13+c],acc[4+c]);
                }
                float z=sf_stochastic::mapped(t,len,near_z,factor);
                acc[7]+=w*z;
                acc[8]+=w*z*z;
            }
        }
        trans=next;
        ++m;
    }
    if(!Emit) {
        counts[i]=m;
    } else {
        float* o=output+sf_stochastic::channels*i;
        acc[3]=1.f-trans;
        #pragma unroll
        for(int c=0;c<9;++c) o[c]=acc[c];
        o[9]=0.f;
        o[10]=trans<=.45f?anchor:0.f;
    }
}

// The symmetric vacancy on either side of a radial peak is continuous.
// Preserve the two endpoints across refinements to evaluate 37 samples.
__global__ void stochastic_root(const float4* hit,const int* ends,int n,float* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float* o=output+sf_stochastic::channels*i;
    float anchor=o[10];
    o[10]=0.f;
    if(anchor<=0.f) return;
    int b=i?ends[i-1]:0,e=ends[i];
    float lo=fmaxf(0.f,anchor-.4f), hi=anchor+.4f, left=1.f, right=0.f;
    for(int stage=0;stage<5;++stage) {
        float h=(hi-lo)*.125f;
        float v[9];
        #pragma unroll
        for(int j=0;j<9;++j) v[j]=1.f;
        for(int k=b;k<e;++k) {
            float4 a=hit[k];
            #pragma unroll
            for(int j=0;j<9;++j) {
                if(stage && (j==0 || j==8)) continue;
                float d=fmaf(h,float(j),lo)-a.x;
                float x=d*a.y;
                float attenuation=fmaf(-a.z,expf(-.5f*x*x),1.f);
                v[j]*=(d>0.f ? 1.f-a.z : attenuation)*rsqrtf(attenuation);
            }
        }
        if(stage==0) {
            if(v[0]<.5f || v[8]>.5f) return;
        } else {
            v[0]=left; v[8]=right;
        }
        int slot=0;
        #pragma unroll
        for(int j=1;j<8;++j) if(v[j]>=.5f) slot=j;
        left=v[slot]; right=v[slot+1];
        hi=fmaf(h,float(slot+1),lo);
        lo=fmaf(h,float(slot),lo);
    }
    float w=fminf(1.f,fmaxf(0.f,(left-.5f)/fmaxf(1.e-12f,left-right)));
    float t=(1.f-w)*lo+w*hi;
    float slope=0.f;
    for(int k=b;k<e;++k) {
        float4 a=hit[k];
        float x=(t-a.x)*a.y, f=a.z*expf(-.5f*x*x);
        slope+=f*fabsf(x)*a.y/(1.f-f);
    }
    o[9]=t;
    o[10]=1.f/fmaxf(1.e-7f,.25f*slope);
}

template<bool Query>
__global__ void stochastic_adjoint(const float* rows,const float2* rays,const int* ends,
        const float4* hit,const float* values,const float* upstream,int n,
        float near_z,float factor,const float* intr,int width,int height,
        float* grad,float2* ray_grad,float* votes) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float2 q=rays[i];
    float len=sqrtf(1.f+q.x*q.x+q.y*q.y);
    const float* g=upstream+i*sf_stochastic::channels;
    const float* o=values+i*sf_stochastic::channels;
    float du=0.f,dv=0.f;
    float trans=1.f,acc[9]={};
    float drange=o[9]>0.f?g[9]*o[10]:0.f;
    if(Query && !drange) { ray_grad[i]=make_float2(0,0);return; }
    for(int k=i?ends[i-1]:0;k<ends[i];++k) {
        float4 a=hit[k];
        int id=__float_as_int(a.w);
        const float* r=rows+sf_stochastic::stride*id;
        float* dr=grad+sf_stochastic::stride*id;
        sf_stochastic::Profile p(r,q);
        float da=0.f, dt=0.f, dw=0.f;
        if(!Query) {
            float z=sf_stochastic::mapped(a.x,len,near_z,factor);
            float f[9]={r[10],r[11],r[12],1.f,r[13],r[14],r[15],z,z*z};
            float w=trans*a.z;
            #pragma unroll
            for(int c=0;c<9;++c) {
                acc[c]=fmaf(w,f[c],acc[c]);
                da+=g[c]*(trans*f[c]-(o[c]-acc[c])/(1.f-a.z));
            }
            if(a.x>near_z*len) dt=-w*z*(g[7]+2.f*z*g[8])/a.x;
            #pragma unroll
            for(int c=0;c<3;++c) {
                atomicAdd(dr+10+c,w*g[c]);
                atomicAdd(dr+13+c,w*g[c+4]);
            }
            trans*=1.f-a.z;
        }
        if(drange) {
            float delta=o[9]-a.x;
            float x=delta*a.y, h=expf(-.5f*x*x), f=a.z*h;
            float common=(delta>0.f?.25f:-.25f)*drange/(1.f-f);
            da+=common*h-(delta>0.f?.5f*drange/(1.f-a.z):0.f);
            float d=common*f*x;
            dt+=d*a.y;
            dw=-d*delta;
        }
        float decay=da*r[9]*p.shape;
        float gy=(dt*r[6]-decay*p.y)/r[4];
        float gx=(dt*r[5]-decay*p.x-r[3]*gy)/r[2];
        atomicAdd(dr,-gx); atomicAdd(dr+1,-gy);
        atomicAdd(dr+2,-gx*p.x); atomicAdd(dr+3,-gy*p.x); atomicAdd(dr+4,-gy*p.y);
        atomicAdd(dr+5,dt*p.x); atomicAdd(dr+6,dt*p.y);
        atomicAdd(dr+7,dt); atomicAdd(dr+8,dw);
        atomicAdd(dr+9,da*p.shape);
        if(Query) {
            du+=gx; dv+=gy;
        } else {
            float x=-gx*.5f*width/intr[0],y=-gy*.5f*height/intr[4];
            atomicAdd(votes+3*id,x); atomicAdd(votes+3*id+1,y);
            atomicAdd(votes+3*id+2,fabsf(x)+fabsf(y));
        }
    }
    if(Query) ray_grad[i]=make_float2(du,dv);
}

// NCC for the 7-by-7 half-pixel patch. Accumulate derivatives with
// respect to the three plane coefficients, without saving 49 warps.
namespace sf_stochastic {
struct Sample {
    float value, du, dv;
    __device__ Sample(const float* image,int pitch,float x,float y) {
        int col=int(x), row=int(y);
        float a=x-col,b=y-row;
        const float* p=image+row*pitch+col;
        float top=fmaf(a,p[1]-p[0],p[0]);
        float bottom=fmaf(a,p[pitch+1]-p[pitch],p[pitch]);
        dv=bottom-top;
        du=(1.f-b)*(p[1]-p[0])+b*(p[pitch+1]-p[pitch]);
        value=fmaf(b,dv,top);
    }
};
} // namespace sf_stochastic

__global__ void stochastic_ncc(const float* planes,const float2* pixels,int n,
        const float* first,const float* second,const float* K,const float* L,
        const float* motion,int sw,int sh,int tw,int th,float* result) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float2 origin=pixels[i];
    if(!(origin.x>1.5f && origin.y>1.5f && origin.x<sw-2.5f && origin.y<sh-2.5f)) return;
    const float* v=planes+3*i;
    float sa=0.f,sb=0.f,aa=0.f,bb=0.f,ab=0.f;
    float db[3]={},dbb[3]={},dab[3]={};
    float a0=0.f,b0=0.f;
    for(int k=0;k<49;++k) {
        float u=origin.x+.5f*(k%7-3), y=origin.y+.5f*(k/7-3);
        float ray[3]={(u-K[2])/K[0],(y-K[5])/K[4],1.f};
        float inverse_z=v[0]*ray[0]+v[1]*ray[1]+v[2];
        float p[3];
        #pragma unroll
        for(int c=0;c<3;++c) {
            const float* r=motion+4*c;
            p[c]=r[0]*ray[0]+r[1]*ray[1]+r[2]+r[3]*inverse_z;
        }
        if(fabsf(p[2])<=1.e-10f) return;
        float iz=1.f/p[2],x1=p[0]*iz,y1=p[1]*iz;
        float uu=fmaf(x1,L[0],L[2]),vv=fmaf(y1,L[4],L[5]);
        if(!(uu>1.5f && vv>1.5f && uu<tw-2.5f && vv<th-2.5f)) return;
        sf_stochastic::Sample ref(first,sw,u,y),dst(second,tw,uu,vv);
        // Offsetting both patches by a constant reduces cancellation on gray surfaces.
        if(k==0) { a0=ref.value; b0=dst.value; }
        float a=ref.value-a0,b=dst.value-b0;
        sa+=a;sb+=b;aa+=a*a;bb+=b*b;ab+=a*b;
        float slope=iz*(dst.du*L[0]*(motion[3]-x1*motion[11])+
                        dst.dv*L[4]*(motion[7]-y1*motion[11]));
        #pragma unroll
        for(int c=0;c<3;++c) {
            float dg=slope*ray[c];
            db[c]+=dg; dbb[c]+=b*dg; dab[c]+=a*dg;
        }
    }
    float va=aa-sa*sa/49.f,vb=bb-sb*sb/49.f,cov=ab-sa*sb/49.f;
    if(!(va>5.e-6f && vb>5.e-6f)) return;
    float d=va*vb+1.e-8f;
    float score=cov*cov/d;
    float* dst=result+5*i;
    dst[0]=score;
    dst[1]=1.f;
    #pragma unroll
    for(int c=0;c<3;++c)
        dst[2+c]=2.f*(cov*(dab[c]-sa*db[c]/49.f)-score*va*(dbb[c]-sb*db[c]/49.f))/d;
}

// Project the local covariance into two image coordinates and one radial
// coordinate. Work in the square-root factors to retain thin minor axes.
namespace sf_cond {
struct V {
    float x,y,z;
    __device__ V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    __device__ V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    __device__ V operator*(V b) const {return {x*b.x,y*b.y,z*b.z};}
    __device__ V operator/(V b) const {return {x/b.x,y/b.y,z/b.z};}
    __device__ V operator*(float b) const {return {x*b,y*b,z*b};}
    __device__ V operator/(float b) const {return {x/b,y/b,z/b};}
    __device__ float dot(V b) const {return fmaf(z,b.z,fmaf(y,b.y,x*b.x));}
    __device__ V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    __device__ float length() const {return sqrtf(dot(*this));}
    __device__ V tangent(V g) const {return g-(*this)*dot(g);}
};

struct Frame {
    V a,b,c;
    __device__ V product(V t) const {return {a.dot(t),b.dot(t),c.dot(t)};}
    __device__ V pull(V t) const {return a*t.x + b*t.y + c*t.z;}
};
__device__ Frame camera_axes(float4 q,const V* view) {
    float w=q.x,x=q.y,y=q.z,z=q.w;
    Frame world={{1.f-2.f*(y*y+z*z),2.f*(x*y-w*z),2.f*(x*z+w*y)},
                 {2.f*(x*y+w*z),1.f-2.f*(x*x+z*z),2.f*(y*z-w*x)},
                 {2.f*(x*z-w*y),2.f*(y*z+w*x),1.f-2.f*(x*x+y*y)}};
    return {world.pull(view[0]),world.pull(view[1]),world.pull(view[2])};
}

__device__ float4 quaternion_grad(float4 q,const V* view,Frame grad) {
    V r=grad.pull({view[0].x,view[1].x,view[2].x});
    V s=grad.pull({view[0].y,view[1].y,view[2].y});
    V t=grad.pull({view[0].z,view[1].z,view[2].z});
    float w=q.x,x=q.y,y=q.z,z=q.w;
    return make_float4(2.f*(x*(t.y-s.z)+y*(r.z-t.x)+z*(s.x-r.y)),
        2.f*(w*(t.y-s.z)+y*(r.y+s.x)+z*(r.z+t.x)-2.f*x*(s.y+t.z)),
        2.f*(w*(r.z-t.x)+x*(r.y+s.x)+z*(s.z+t.y)-2.f*y*(r.x+t.z)),
        2.f*(w*(s.x-r.y)+y*(s.z+t.y)+x*(r.z+t.x)-2.f*z*(r.x+s.y)));
}
} // namespace sf_cond

template<bool Back>
__global__ void stochastic_project(const sf_cond::V* center,const float4* quaternion,
        const sf_cond::V* scales,const sf_cond::V* view,const float* limits,float near_z,
        int n,float* output,const float* upstream,sf_cond::V* dc,float4* dq,sf_cond::V* ds) {
    using namespace sf_cond;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    V c=center[i],s=scales[i];
    float4 q=quaternion[i];
    Frame b=camera_axes(q,view);
    float z=fmaxf(near_z,c.z),u=c.x/z,v=c.y/z;
    V ray={fminf(limits[0],fmaxf(-limits[0],u)),fminf(limits[1],fmaxf(-limits[1],v)),1.f};
    float length=ray.length(),radius=c.length();
    V dir=ray/length;
    V hu=(b.a-b.c*ray.x)/z,hv=(b.b-b.c*ray.y)/z;
    V a=hu*s,d=hv*s,j=b.pull(dir),radial=j*s;
    float width=a.length();
    V x=a/width, wedge=x.cross(d);
    float height=wedge.length();
    V axis=wedge/height,y=axis.cross(x);
    V local=(j*(-1.f))/(s*s), gradient=b.product(local);
    float gl=fmaxf(1.e-12f,gradient.length());
    V normal=gradient/gl;
    V k=b.pull(ray), t=k/s;
    float r2=ray.dot(ray),precision=t.dot(t)/r2;
    if(!Back) {
        float* r=output+i*12;
        r[0]=u;r[1]=v;r[2]=width;r[3]=d.dot(x);r[4]=height;
        r[5]=radial.dot(x);r[6]=radial.dot(y);
        r[7]=radius;r[8]=precision;r[9]=normal.x;r[10]=normal.y;r[11]=normal.z;
        return;
    }
    const float* g=upstream+i*12;
    // Reverse the orthogonalization, then the two projected basis rows.
    V dy=radial*g[6],dx=d*g[3]+radial*g[5]+dy.cross(axis);
    V dwedge=axis*g[4]+axis.tangent(x.cross(dy))/height;
    dx=dx+d.cross(dwedge);
    V dd=x*g[3]+dwedge.cross(x), da=x*g[2]+x.tangent(dx)/width;
    V dsu=da*s, dsv=dd*s;
    V dscale=hu*da+hv*dd;
    V drow0=dsu/z, drow1=dsv/z;
    V drow2=drow0*(-ray.x)+drow1*(-ray.y);
    float dz=-(dsu.dot(hu)+dsv.dot(hv))/z;
    // The normal and axial-precision adjoints intentionally follow the
    // training profile's detached scale and fixed numerator direction.
    V unit=j/s;
    float training_scale=local.length()/unit.dot(unit);
    V dn=normal.tangent({g[9],g[10],g[11]})*(training_scale/gl);
    V dl=b.pull(dn),dr=x*g[5]+y*g[6];
    V dj=dr*s-dl/(s*s);
    V dk=t*(2.f*g[8]/r2)/s;
    dscale=dscale+dr*j-(dl*local*2.f+dk*k)/s;
    V dray=dir.tangent(b.product(dj))/length-ray*(2.f*g[8]*precision/r2);
    V dh=local*dn.x+dj*dir.x+dk*ray.x;
    V dv=local*dn.y+dj*dir.y+dk*ray.y;
    V db=local*dn.z+dj*dir.z+dk;
    dq[i]=quaternion_grad(q,view,{drow0+dh,drow1+dv,drow2+db});
    ds[i]=dscale;
    float du=g[0]+(fabsf(u)<=limits[0]?dray.x-drow0.dot(b.c):0.f);
    float dyuv=g[1]+(fabsf(v)<=limits[1]?dray.y-drow1.dot(b.c):0.f);
    dz-=(du*u+dyuv*v)/z;
    V dcenter={du/z,dyuv/z,c.z>=near_z?dz:0.f};
    dc[i]=dcenter+c*(g[7]/fmaxf(1.e-12f,radius));
}

// Surface-bound EWA. The row's sort key is camera-space center z.
// Center, conic and attributes receive a constant-storage reverse pass.
// When a full warp writes a single splat, reduce its contribution before
// touching global memory. Partial warps and silhouettes keep direct scatters.
__device__ __forceinline__ void scaffold_scatter(float* address, float value, bool pool) {
    if(pool) {
        #pragma unroll
        for(int delta=16;delta>0;delta/=2)
            value += __shfl_down_sync(0xffffffffu,value,delta);
        if(threadIdx.x%32==0) atomicAdd(address,value);
    } else atomicAdd(address,value);
}

template<bool Back, bool Sparse=false>
__global__ void bound_ewa_pixels(const float* rows,const int* offsets,const int* ids,
        const float* k,int width,int height,float* maps,int* chosen,const float* upstream,float* grad) {
    sf_disk::Pixel pixel(width,height,k);
    if(pixel.index<0) return;
    float* image=maps+10*pixel.index;
    const float* g=Back?upstream+10*pixel.index:nullptr;
    bool geometry=!(Back && Sparse) || g[4]!=0.f || g[5]!=0.f || g[6]!=0.f ||
                  g[7]!=0.f || g[8]!=0.f || g[9]!=0.f;
    float trans=1.f, sum[9]={}, median=0.f;
    int selected=-1;
    for(int j=offsets[pixel.tile];j<offsets[pixel.tile+1];++j) {
        int i=ids[j];
        const float* r=rows+16*i;
        float x=r[0]-pixel.x,y=r[1]-pixel.y;
        float sx=r[2]*x+r[3]*y, sy=r[3]*x+r[4]*y;
        float d2=x*sx+y*sy;
        if(d2<0.f) continue;
        float density=expf(-.5f*d2);
        float a=fminf(.99f,r[5]*density);
        if(a<1.f/255.f) continue;
        float next=trans*(1.f-a);
        if(next<1.e-4f) break;
        float w=trans*a,z=r[7];
        float f[9]={r[8],r[9],r[10],1.f,r[11],r[12],r[13],z,z*z};
        if(!Back && trans>.5f) {median=z;selected=i;}
        float da=0.f;
        #pragma unroll
        for(int c=0;c<9;++c) {
            if(Sparse && c>=4 && !geometry) continue;
            sum[c]=fmaf(w,f[c],sum[c]);
            if(Back) da+=g[c]*(trans*f[c]-(image[c]-sum[c])/(1.f-a));
        }
        if(Back) {
            float* dr=grad+16*i;
            float scale=-da*r[5]*density;
            bool pool=false;
            if(Sparse && __activemask()==0xffffffffu) {
                int first=__shfl_sync(0xffffffffu,i,0);
                pool=__all_sync(0xffffffffu,first==i);
            }
            scaffold_scatter(dr,scale*sx,pool);
            scaffold_scatter(dr+1,scale*sy,pool);
            scaffold_scatter(dr+2,.5f*scale*x*x,pool);
            scaffold_scatter(dr+3,scale*x*y,pool);
            scaffold_scatter(dr+4,.5f*scale*y*y,pool);
            scaffold_scatter(dr+5,da*density,pool);
            #pragma unroll
            for(int c=0;c<3;++c) scaffold_scatter(dr+8+c,w*g[c],pool);
            if(geometry) {
                atomicAdd(dr+7,w*(g[7]+2.f*z*g[8])+(i==chosen[pixel.index]?g[9]:0.f));
                #pragma unroll
                for(int c=0;c<3;++c) atomicAdd(dr+11+c,w*g[c+4]);
            }
        }
        trans=next;
    }
    if(!Back) {
        #pragma unroll
        for(int c=0;c<9;++c) image[c]=sum[c];
        image[9]=median;
        chosen[pixel.index]=selected;
    }
}

// Zero-padded separable SSIM for float HWC images. Filter moments once in
// each axis, then exploit symmetry to apply the transpose to three adjoints.
template<int Pass>
__global__ void sf_photo(const float *x,const float *y,const float *w,
                         int rows,int cols,const float *input,float *out,float *deriv) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int size=rows*cols*3;
    if(i>=size) return;
    const int channels=Pass<2 ? 5 : 3;
    constexpr bool horizontal=Pass==0 || Pass==2;
    int pos=horizontal ? (i/3)%cols : i/(cols*3);
    int len=horizontal ? cols : rows;
    float m[channels]={};
    #pragma unroll
    for(int k=-5;k<=5;++k) {
        if((unsigned)(pos+k)>=(unsigned)len) continue;
        int j=i+(horizontal ? 3 : 3*cols)*k;
        float t=w[k+5];
        if(Pass==0) {
            float a=x[j],b=y[j];
            m[0]+=t*a; m[1]+=t*b; m[2]+=t*(a*a);
            m[3]+=t*(b*b); m[4]+=t*(a*b);
        } else {
            #pragma unroll
            for(int c=0;c<channels;++c) m[c]+=t*input[j+c*size];
        }
    }
    if(Pass==1) {
        float a=m[0],b=m[1];
        float p=2.f*a*b+.0001f, q=2.f*(m[4]-a*b)+.0009f;
        float r=a*a+b*b+.0001f, s=(m[2]-a*a)+(m[3]-b*b)+.0009f;
        float norm=1.f/(r*s);
        float value=p*q*norm;
        out[i]=value;
        deriv[i]=2.f*(b*(q-p)*norm+a*value*(1.f/s-1.f/r));
        deriv[i+size]=-2.f*value/s;
        deriv[i+2*size]=2.f*p*norm;
    } else if(Pass==3) {
        out[i]=(m[0]+x[i]*m[1]+y[i]*m[2])*(-deriv[0]/size);
    } else {
        #pragma unroll
        for(int c=0;c<channels;++c) out[i+c*size]=m[c];
    }
}

// Test the closest point of a screen tile in the ellipse metric. If the
// center is outside the rectangle, the segment towards the center must
// leave through at least one of the two nearer edges. Check both.
__global__ void scaffold_clip_tiles(const float* rows,int cols,int count,
                                     long long* keys,const int* ids) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count) return;
    int tile=keys[j]>>32;
    const float* r=rows+16*ids[j];
    float a=r[2], b=r[3], c=r[4];
    float xmin=r[0]-(16*(tile%cols)+15.5f), xmax=xmin+15.f;
    float ymin=r[1]-(16*(tile/cols)+15.5f), ymax=ymin+15.f;
    float x=fminf(xmax,fmaxf(0.f,xmin));
    float y=fminf(ymax,fmaxf(0.f,ymin));
    float u=fminf(xmax,fmaxf(xmin,-b*y/a));
    float v=fminf(ymax,fmaxf(ymin,-b*x/c));
    float d0=x*(a*x+b*v)+v*(b*x+c*v);
    float d1=u*(a*u+b*y)+y*(b*u+c*y);
    float bound=2.f*logf(255.f*r[5]);
    // Retain uncertain boundary cases, including elongated near-singular conics.
    float mx=fmaxf(fabsf(xmin),fabsf(xmax)), my=fmaxf(fabsf(ymin),fabsf(ymax));
    float guard=1.e-4f+1.e-5f*(a*mx*mx+c*my*my+2.f*fabsf(b)*mx*my);
    if(a>0.f && c>0.f && a*c>b*b && fminf(d0,d1)>bound+guard)
        keys[j]=0x7fffffffffffffffLL;
}

// Each source sample moves along one ray. Store the projected ellipse and
// its directional derivative with respect to that single depth coordinate.
struct DepthEllipse {
    float4 center;    // pixel-center coordinates, camera z, opacity
    float4 inverse;   // symmetric precision matrix, d log opacity
    float4 tangent;   // d pixel-center coordinates, d precision xx and xy
    float dyy;
};

__global__ void depth_bin(const float *depth, const float4 *ray, const float *camera,
                          int n, int views, int h, int w,
                          int *head, int *link, DepthEllipse *shape) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * views) return;
    int v = i/n;
    const float *k = camera + 7*v;
    const float d = depth[i-v*n];
    const float4 r = ray[i];
    const float z = r.z*d + k[6];
    if (!(d>0 && z>0)) return;
    float iz = 1.f/z;
    float x = (r.x*d+k[4])*iz, y = (r.y*d+k[5])*iz;
    float u = k[0]*x+k[2], b = k[1]*y+k[3];
    // 1.42-pixel cutoff. A center more than one bin away cannot contribute.
    if (u<=-1.f || u>=w+1.f || b<=-1.f || b>=h+1.f) return;
    int bin = (v*(h+2)+1+__float2int_rd(b))*(w+2)+1+__float2int_rd(u);
    float dx = (r.x*k[6]-r.z*k[4])*iz*iz;
    float dy = (r.y*k[6]-r.z*k[5])*iz*iz;
    float s = d*r.w*iz;
    float ss = s*s, ds = 2.f*k[6]*iz/d;
    float a = ss*k[0]*k[0]*(1.f+x*x), c = ss*k[1]*k[1]*(1.f+y*y);
    float m = ss*k[0]*k[1]*x*y;
    float da = a*ds + 2.f*ss*k[0]*k[0]*x*dx;
    float dc = c*ds + 2.f*ss*k[1]*k[1]*y*dy;
    float dm = m*ds + ss*k[0]*k[1]*(dx*y+x*dy);
    float raw = a*c-m*m, draw = da*c+a*dc-2.f*m*dm;
    float det = raw+.3f*(a+c+.3f);
    if (!(raw>0 && det>0)) return;
    float opacity = sqrtf(raw/det);
    if (opacity < 1.f/255.f) return;
    float ratio = (draw+.3f*(da+dc))/det;
    float xx = (c+.3f)/det, xy = -m/det, yy = (a+.3f)/det;
    DepthEllipse p;
    p.center = make_float4(u-.5f, b-.5f, z, opacity);
    p.inverse = make_float4(xx, xy, yy, .5f*(draw/raw-ratio));
    p.tangent = make_float4(k[0]*dx, k[1]*dy, dc/det-xx*ratio, -dm/det-xy*ratio);
    p.dyy = da/det-yy*ratio;
    shape[i] = p;
    link[i] = atomicExch(head+bin, i);
}

template<bool Adjoint>
__global__ void depth_blend(const DepthEllipse *shape, const int *head, const int *link,
                            const float3 *color, int n, int views, int h, int w, float band,
                            float4 *rgba, const float4 *g, float *depth_grad) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel>=views*h*w) return;
    int v = pixel/(w*h), x = pixel%w, y = (pixel/w)%h;
    int base = (v*(h+2)+y)*(w+2)+x;
    float3 sum = make_float3(0.f, 0.f, 0.f);
    float t = 1.f, maxz = 3.402823e38f;
    using Key = unsigned long long;
    Key previous = 0;
    // Sort only local contributors, using source order to break depth ties.
    // Further passes handle dense projections without dropping any layers.
    constexpr int batch = 8;
    bool more;
    do {
        Key ids[batch];
        #pragma unroll
        for (int j=0;j<batch;++j) ids[j]=~Key(0);
        more = false;
        for (int row=0;row<3;++row) {
            for (int col=0;col<3;++col) {
                for (int i=head[base+row*(w+2)+col];i>=0;i=link[i]) {
                    float4 q=shape[i].center;
                    float u=q.x-x, b=q.y-y;
                    if (q.z>maxz || u*u+b*b>1.42f*1.42f) continue;
                    Key key=(Key(__float_as_uint(q.z))<<32) | (unsigned)i;
                    if (key<=previous) continue;
                    more |= ids[batch-1]!=~Key(0);
                    #pragma unroll
                    for (int j=0;j<batch;++j) {
                        Key old = ids[j];
                        ids[j] = key < old ? key : old;
                        key = key < old ? old : key;
                    }
                }
            }
        }
        #pragma unroll
        for (int j=0;j<batch;++j) {
            Key key=ids[j];
            if (key==~Key(0)) break;
            int i=(int)(unsigned)key, src=i-v*n;
            float4 q=shape[i].center;
            if (q.z>maxz) { more=false; break; }
            float u=q.x-x, b=q.y-y;
            float4 a=shape[i].inverse;
            float gu=a.x*u+a.y*b, gb=a.y*u+a.z*b;
            float dist = gu*u+gb*b;
            float opacity=q.w*__expf(-.5f*dist);
            if (dist<0 || opacity<1.f/255.f) continue;
            maxz=fminf(maxz,q.z+band);
            float alpha=fminf(opacity,.999f);
            float next=t*(1.f-alpha);
            if (next<=1.e-4f) { more=false; break; }
            float3 c=color[src];
            float weight=t*alpha;
            sum.x+=weight*c.x; sum.y+=weight*c.y; sum.z+=weight*c.z;
            if (Adjoint && opacity<.999f) {
                // The residual behind this hit is the final composite minus
                // its prefix. Its derivative only depends on the lost mass.
                float4 d=g[pixel], out=rgba[pixel];
                float direct=c.x*d.x+c.y*d.y+c.z*d.z;
                float tail=(out.x-sum.x)*d.x+(out.y-sum.y)*d.y+(out.z-sum.z)*d.z;
                float ga=t*direct+((1.f-out.w)*d.w-tail)/(1.f-alpha);
                float4 dt=shape[i].tangent;
                float dd=dt.z*u*u+2.f*dt.w*u*b+shape[i].dyy*b*b;
                float slope=a.w-gu*dt.x-gb*dt.y-.5f*dd;
                atomicAdd(depth_grad+src, ga*alpha*slope);
            }
            t=next;
        }
        previous=ids[batch-1];
    } while (more);
    if (!Adjoint) rgba[pixel]=make_float4(sum.x,sum.y,sum.z,1.f-t);
}
