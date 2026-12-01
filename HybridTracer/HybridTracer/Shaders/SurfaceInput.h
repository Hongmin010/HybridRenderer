#pragma once

// Shared host/CUDA/OptiX ABI; keep this header independent of graphics APIs.
struct WorldPosition
{
    float X, Y, Z, Valid;
};
struct SurfaceInput
{
    WorldPosition Position;
    float NormalX, NormalY, NormalZ;
    unsigned int ObjectKey; // One-based scene object ID in the upper bits; low bit marks a back face.
    float AlbedoR, AlbedoG, AlbedoB, AlbedoA;
};
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned int SurfaceObjectId(unsigned int key) { return key >> 1; }
static_assert(sizeof(WorldPosition) == 16, "WorldPosition ABI");
static_assert(sizeof(SurfaceInput) == 48, "SurfaceInput ABI");
