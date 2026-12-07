#pragma once

#include <d3d12.h>
#include <wrl.h>
#include <cuda.h>
#include "CudaTimingEvents.h"
#include <cstddef>
#include <cstdint>
#include "../../Shaders/SurfaceInput.h"

static_assert(offsetof(SurfaceInput, NormalX) == 16);
static_assert(offsetof(SurfaceInput, AlbedoR) == 32);

// Same-thread diagnostic module; hand the shared R32_FLOAT depth RT over in COMMON.
// CPU copies are for validation. Reconstruction itself runs on CUDA device memory.
class CudaDepthPositionReader
{
public:
    enum class DepthEncoding { Projected, LinearView };

    CudaDepthPositionReader() = default;
    ~CudaDepthPositionReader();
    CudaDepthPositionReader(const CudaDepthPositionReader &) = delete;
    CudaDepthPositionReader &operator=(const CudaDepthPositionReader &) = delete;

    void Initialize(ID3D12Device *device, ID3D12Resource *depth,
        ID3D12Resource *normal = nullptr, ID3D12Resource *albedo = nullptr,
        bool enableReadback = true, ID3D12Resource *objectKey = nullptr,
        DepthEncoding encoding = DepthEncoding::Projected, ID3D12Resource *primitiveKey = nullptr);
    // Matrix: inverse ViewProjection for projected depth or the scaled camera basis for linear depth.
    // Both matrices are 16 row-major floats.
    // Finish the previous readback before reusing this module's pinned buffers.
    void EnqueueRead(ID3D12CommandQueue *queue, UINT64 value, const float *matrix);
    // Production path: compute on GPU without allocating/copying diagnostic images.
    void EnqueueCompute(ID3D12CommandQueue *queue, UINT64 value, const float *matrix, const CudaTimingEvents *timing = nullptr);
    void WaitForReadback();
    const float *GetDepthPixels() const { return mHostDepth; }
    const WorldPosition *GetPositions() const { return mHostPositions; }
    CUdeviceptr GetDevicePositions() const { return mDevicePositions; }
    const std::uint8_t *GetAlbedoPixels() const { return mHostAlbedo; }
    const SurfaceInput *GetSurfaceInputs() const { return mHostSurface; }
    CUdeviceptr GetDeviceSurfaceInputs() const { return mDeviceSurface; }
    CUdeviceptr GetDevicePrimitiveKeys() const { return mSurfaceSource[3]; }
    CUcontext GetContext() const { return mContext; }
    CUstream GetStream() const { return mStream; }

private:
    void Enqueue(ID3D12CommandQueue *queue, UINT64 value, const float *matrix, bool readback, const CudaTimingEvents *timing = nullptr);
    bool mEnableReadback = true;
    Microsoft::WRL::ComPtr<ID3D12Resource> mDepth;
    Microsoft::WRL::ComPtr<ID3D12Fence> mRasterReady, mCudaDone;
    CUcontext mContext = nullptr;
    CUstream mStream = nullptr;
    CUexternalMemory mMemory = nullptr;
    CUmipmappedArray mMipmappedArray = nullptr;
    CUarray mArray = nullptr;
    CUexternalSemaphore mRasterSemaphore = nullptr, mCudaSemaphore = nullptr;
    CUmodule mModule = nullptr;
    CUfunction mKernel = nullptr;
    CUdeviceptr mDeviceDepth = 0, mDeviceMatrix = 0, mDevicePositions = 0;
    float *mHostDepth = nullptr, *mHostMatrix = nullptr;
    WorldPosition *mHostPositions = nullptr;
    UINT mWidth = 0, mHeight = 0;
    UINT64 mLastValue = 0;
    static constexpr size_t SurfaceTextureSlots = 4;
    size_t mSurfaceTextureCount = 0;
    Microsoft::WRL::ComPtr<ID3D12Resource> mSurfaceTextures[SurfaceTextureSlots];
    CUexternalMemory mSurfaceMemory[SurfaceTextureSlots] = {};
    CUmipmappedArray mSurfaceMipmaps[SurfaceTextureSlots] = {};
    CUarray mSurfaceArrays[SurfaceTextureSlots] = {};
    CUdeviceptr mSurfaceSource[SurfaceTextureSlots] = {}; // half4 normal, uchar4 albedo, uint object and primitive keys
    CUfunction mSurfaceKernel = nullptr;
    CUdeviceptr mDeviceSurface = 0;
    std::uint8_t *mHostAlbedo = nullptr;
    SurfaceInput *mHostSurface = nullptr;
};
