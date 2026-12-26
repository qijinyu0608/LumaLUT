"""Single-pass, full-frame 3D LUT lookup for PyTorch on Apple GPUs."""
from functools import lru_cache

import torch

SHADER = r"""
#include <metal_stdlib>
using namespace metal;

float3 lookup(device const float* t, float3 rgb, uint side) {
    float3 p = rgb * float(side - 1);
    uint3 a = uint3(p);
    uint3 b = min(a + 1, side - 1);
    float3 f = p - float3(a);
    uint row = side, plane = side * side, volume = plane * side;
    uint x = b.x - a.x, y = (b.y - a.y) * row, z = (b.z - a.z) * plane;
    uint i = a.x + a.y * row + a.z * plane;
    float3 value;
    for (uint c = 0; c < 3; c++, i += volume) {
        float u = mix(mix(t[i], t[i+x], f.x), mix(t[i+y], t[i+y+x], f.x), f.y);
        uint j = i + z;
        float v = mix(mix(t[j], t[j+x], f.x), mix(t[j+y], t[j+y+x], f.x), f.y);
        value[c] = mix(u, v, f.z);
    }
    return value;
}

float bilinear(device const float* low, float2 uv, uint width, uint height) {
    uint2 end = uint2(width - 1, height - 1);
    float2 p = clamp(uv * float2(width, height) - 0.5, 0.0, float2(end));
    uint2 a = uint2(p), b = min(a + 1, end);
    float2 f = p - float2(a);
    float u = mix(low[a.y * width + a.x], low[a.y * width + b.x], f.x);
    float v = mix(low[b.y * width + a.x], low[b.y * width + b.x], f.x);
    return mix(u, v, f.y);
}

kernel void frame_lut(device const float* frame, device const float* normal,
                      device const float* shadow, device const float* luma,
                      device const float* base, device float* result,
                      constant uint& width, constant uint& height,
                      constant uint& side, constant uint& map_side, constant float& input_scale,
                      constant uint& base_width, constant uint& base_height,
                      uint i [[thread_position_in_grid]]) {
    uint pixels = width * height;
    if (i >= pixels) return;
    float3 rgb = clamp(float3(frame[i], frame[pixels+i], frame[2*pixels+i]) * input_scale, 0.0, 1.0);
    float weight = 0.0;
    if (map_side) {
        float2 uv = (float2(i % width, i / width) + 0.5) / float2(width, height);
        weight = 1.0 - smoothstep(0.045, 0.42, bilinear(luma, uv, map_side, map_side));
        if (base_width) {
            uint n = base_width * base_height;
            float3 smooth = float3(bilinear(base, uv, base_width, base_height),
                                   bilinear(base + n, uv, base_width, base_height),
                                   bilinear(base + 2*n, uv, base_width, base_height));
            float3 residual = abs(rgb - smooth);
            float amount = 0.88 * weight * (1.0 - smoothstep(0.012, 0.09, max(residual.r, max(residual.g, residual.b))));
            rgb = mix(rgb, smooth, amount);
        }
    }
    float3 mapped = lookup(normal, rgb, side);
    if (map_side) {
        mapped = mix(mapped, lookup(shadow, rgb, side), weight);
    }
    mapped = clamp(mapped, 0.0, 1.0);
    result[i] = mapped.r;
    result[pixels+i] = mapped.g;
    result[2*pixels+i] = mapped.b;
}
"""


@lru_cache(maxsize=1)
def library():
    return torch.mps.compile_shader(SHADER)


def metal_lookup(image, normal, shadow, local, input_scale, base):
    height, width = image.shape[-2:]
    result = torch.empty_like(image)
    # For global lookup the shader does not touch the unused bindings.
    table = normal.contiguous()
    library().frame_lut(
        image, table, shadow.contiguous() if shadow is not None else table,
        local.contiguous() if local is not None else table, base.contiguous() if base is not None else table, result,
        width, height, table.shape[-1], local.shape[-1] if local is not None else 0,
        input_scale, base.shape[-1] if base is not None else 0, base.shape[-2] if base is not None else 0,
        threads=width * height,
    )
    return result
