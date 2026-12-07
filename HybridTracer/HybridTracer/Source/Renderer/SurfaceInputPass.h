#pragma once
#include "Interop/CudaDepthPositionReader.h"

// Production interface to the already validated G-buffer import/reconstruction engine.
// The interop owner handles CUDA resources/fences; this pass exposes only GPU inputs/output.
// Caller completes the previous frame before reusing its single matrix/output allocation.
class SurfaceInputPass
{
public:
    void Initialize(ID3D12Device *device, ID3D12Resource *linearDepth, ID3D12Resource *normal,
        ID3D12Resource *albedo, ID3D12Resource *objectKey, ID3D12Resource *primitiveKey = nullptr)
    { mInterop.Initialize(device,linearDepth,normal,albedo,false,objectKey,CudaDepthPositionReader::DepthEncoding::LinearView,primitiveKey); }
    void Execute(ID3D12CommandQueue *queue, UINT64 value, const float *rayToWorld, const CudaTimingEvents *timing = nullptr)
    { mInterop.EnqueueCompute(queue,value,rayToWorld,timing); }
    CUdeviceptr GetOutput() const { return mInterop.GetDeviceSurfaceInputs(); }
    CUdeviceptr GetPrimitiveKeys() const { return mInterop.GetDevicePrimitiveKeys(); }
    CUcontext GetContext() const { return mInterop.GetContext(); }
    CUstream GetStream() const { return mInterop.GetStream(); }
private:
    CudaDepthPositionReader mInterop;
};
