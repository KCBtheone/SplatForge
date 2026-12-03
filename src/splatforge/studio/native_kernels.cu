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
    const QuadricArc arc = quadric_arc(x, y, scale);
    if (arc.bend == 0 || !isfinite(arc.length)) {
        gp[0] = gp[1] = gs[0] = gs[1] = gs[2] = 0.0f;
        return;
    }
    const float grad_length = (2 * grad[i] * arc.length) / arc.variance;
    const float grad_precision = grad[i] * arc.length * arc.length;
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
