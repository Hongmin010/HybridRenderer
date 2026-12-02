#include <cuda_fp16.h>

// D3D viewport: origin (0,0), depth [0,1], one sample at each pixel center.
// inverseViewProjection is a row-major DirectXMath matrix, without HLSL transpose.
extern "C" __global__ void ReconstructWorldPosition(
    const float *depth, const float *inverseViewProjection, float *positions,
    unsigned int width, unsigned int height)
{
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const unsigned int index = y * width + x;
    float *output = positions + index * 4;
    output[0] = output[1] = output[2] = output[3] = 0.0f;
    const float d = depth[index];
    // Clear depth 1 is background; the current LESS depth test excludes far-plane hits.
    if (!(d >= 0.0f && d < 1.0f)) return;

    const float nx = 2.0f * (static_cast<float>(x) + 0.5f) / width - 1.0f;
    const float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / height;
    const float *m = inverseViewProjection;
    const float hx = nx*m[0] + ny*m[4] + d*m[8]  + m[12];
    const float hy = nx*m[1] + ny*m[5] + d*m[9]  + m[13];
    const float hz = nx*m[2] + ny*m[6] + d*m[10] + m[14];
    const float hw = nx*m[3] + ny*m[7] + d*m[11] + m[15];
    if (hw == 0.0f) return;
    output[0] = hx / hw;
    output[1] = hy / hw;
    output[2] = hz / hw;
    output[3] = 1.0f; // Surface-valid flag, after perspective divide.
}

// Rows 0 and 1 are camera right/up scaled by inverse projection X/Y.
// Row 2 is camera forward, row 3 is the camera origin. Clear depth 0 is background.
extern "C" __global__ void ReconstructLinearDepth(
    const float *depth, const float *rayToWorld, float *positions,
    unsigned int width, unsigned int height)
{
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const unsigned int index = y*width+x;
    float *output = positions+index*4;
    const float viewZ = depth[index];
    if (!(viewZ > 0.0f) || !isfinite(viewZ))
    {
        output[0] = output[1] = output[2] = output[3] = 0.0f;
        return;
    }
    const float nx = 2.0f*(static_cast<float>(x)+0.5f)/width-1.0f;
    const float ny = 1.0f-2.0f*(static_cast<float>(y)+0.5f)/height;
    for (unsigned int c = 0; c < 3; ++c)
    {
        const float ray = fmaf(nx,rayToWorld[c],fmaf(ny,rayToWorld[c+4],rayToWorld[c+8]));
        output[c] = fmaf(viewZ,ray,rayToWorld[c+12]);
    }
    output[3] = 1.0f;
}

// Output ABI: position/valid float4, normalized normal float3, uint object key, albedo float4.
extern "C" __global__ void BuildSurfaceInputs(
    const float *positions, const __half *normals, const unsigned char *albedo, const unsigned int *objectKeys,
    float *surface, unsigned int width, unsigned int height)
{
    const unsigned int x = blockIdx.x*blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const unsigned int index = y*width+x;
    // Each 48-byte surface packet has three 16-byte aligned slots.
    float4 *output = reinterpret_cast<float4 *>(surface)+index*3;
    const float *position = positions+index*4;
    if (position[3] == 1.0f)
    {
        const float nx = __half2float(normals[index*4]);
        const float ny = __half2float(normals[index*4+1]);
        const float nz = __half2float(normals[index*4+2]);
        const float lengthSquared = nx*nx + ny*ny + nz*nz;
        if (lengthSquared > 0.0f)
        {
            output[0] = reinterpret_cast<const float4 *>(positions)[index];
            const float inverseLength = rsqrtf(lengthSquared);
            const float key = __uint_as_float(objectKeys ? objectKeys[index] : 0u);
            output[1] = make_float4(nx*inverseLength,ny*inverseLength,nz*inverseLength,key);
            // RGBA8_UNORM is stored as bytes. This copy does not apply sRGB conversion.
            const uchar4 color = reinterpret_cast<const uchar4 *>(albedo)[index];
            output[2] = make_float4(static_cast<float>(color.x)/255.0f,static_cast<float>(color.y)/255.0f,
                static_cast<float>(color.z)/255.0f,static_cast<float>(color.w)/255.0f);
            return;
        }
    }
    const float4 zero = make_float4(0,0,0,0);
    output[0] = zero;
    output[1] = zero;
    output[2] = zero;
}
