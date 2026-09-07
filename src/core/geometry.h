#pragma once

#include <cstdint>

namespace vpx {

// Packed 32-byte GPU Vertex (16-byte aligned)
struct alignas(16) MeshVertex {
    float position[3]; // x, y, z (12 bytes)
    float uv[2];       // u, v (8 bytes)
    float normal[3];   // nx, ny, nz (12 bytes)
};
static_assert(sizeof(MeshVertex) == 32, "MeshVertex must be 32 bytes");

} // namespace vpx
