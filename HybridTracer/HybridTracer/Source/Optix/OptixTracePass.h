#pragma once

#include "../../Shaders/OptixTraceShared.h"
#include "Scene/Light.h"
#include "Renderer/OptixTraceOptions.h"
#include <cuda.h>
#include "Interop/CudaTimingEvents.h"
#include <array>
#include <cstddef>
#include <vector>

class OptixSceneGAS;

// Borrows the SurfaceInput CUDA context/stream and GAS OptiX context.
// Lifetime: destroy this pass before GAS, and GAS before the CUDA owner.
class OptixTracePass
{
public:
    OptixTracePass() = default;
    ~OptixTracePass();
    OptixTracePass(const OptixTracePass &) = delete;
    OptixTracePass &operator=(const OptixTracePass &) = delete;

    void Initialize(CUcontext context, CUstream stream, const OptixSceneGAS &gas,
        unsigned int width, unsigned int height, bool enableIndirect = false, bool enableDiagnostics = false,
        const std::vector<SceneLight> &additionalLights = {}, bool enableCameraSubpath = false, bool bdpt = false,
        OptixTraceOptions options = {});
    // Enqueues on the SAME stream as SurfaceInput production. Does not wait on the CPU.
    // Input stays alive until this stream completes. Finish prior launch before reuse.
    void Launch(CUdeviceptr surfaces, const ShadowSettings &settings);
    void SetTimingEvents(const CudaTimingEvents *timing) { mTiming=timing; }
    // Primary shadow and direct/indirect light transport in one launch.
    void LaunchIndirect(CUdeviceptr surfaces, const ShadowSettings &settings, const IndirectSettings &indirect,
        const CameraSubpathTarget *cameraSubpath = nullptr, CUdeviceptr primitiveKeys = 0);
    CUdeviceptr GetDeviceIndirect() const { return mIndirect; }
    CUdeviceptr GetDeviceIndirectDebug() const { return mIndirectDebug; }
    CUdeviceptr GetDeviceCameraSubpath() const { return mCameraSubpath; }
    CUdeviceptr GetDeviceLightSubpath() const { return mLightSubpath; }
    BdptConnectionSet ReadBdptConnections(const ShadowSettings &settings, HybridBSDF::Vector3 rasterNormal);
    unsigned int GetLightingPlaneCount() const { return mAdditionalLightCount ? MixedLightingPlanes : DirectionalLightingPlanes; }
    size_t GetIndirectBytes() const
    { return static_cast<size_t>(mWidth)*mHeight*GetLightingPlaneCount()*sizeof(IndirectLighting); }
    // GPU SurfaceRay[] -> caller-owned GPU SurfaceHit[], Width*Height records each.
    // Both buffers must be distinct/live through completion on this same stream.
    void LaunchSurfaceQueries(CUdeviceptr rays, CUdeviceptr hits);
    CUdeviceptr GetDeviceOutput() const { return mOutput; }
    size_t GetOutputBytes() const { return mOutputBytes; }

private:
    void Enqueue(const OptixTraceLaunchParams &parameters);
    void EnqueueSampleTiles(const OptixTraceLaunchParams &parameters);
    void PrepareLaunch();
    void Submit(OptixTraceLaunchParams &parameters, unsigned int rows, unsigned int lanes);
    void CompleteLaunch();
    CUcontext mCudaContext = nullptr;
    CUstream mStream = nullptr;
    OptixDeviceContext mOptixContext = nullptr;
    OptixModule mModule = nullptr;
    OptixProgramGroup mRaygen = nullptr, mMiss = nullptr, mHit = nullptr;
    OptixPipeline mPipeline = nullptr;
    OptixShaderBindingTable mSbt = {};
    CUdeviceptr mParams = 0, mOutput = 0;
    CUdeviceptr mMaterials = 0;
    CUdeviceptr mPrimaryGeometry = 0;
    CUdeviceptr mIndirect = 0, mIndirectHits = 0, mIndirectDebug = 0;
    CUdeviceptr mCameraSubpath = 0;
    CUdeviceptr mLightSubpath = 0;
    CUdeviceptr mBdptConnections = 0;
    OptixTraceLaunchParams *mHostParams = nullptr;
    OptixTraceLaunchParams *mBatchParams = nullptr;
    size_t mBatchParamCapacity = 0;
    CUmodule mReductionModule = nullptr;
    CUfunction mReduction = nullptr;
    CUdeviceptr mSampleHits = 0, mSampleLighting = 0;
    size_t mSampleLaneBudget = 0, mSampleLaneCapacity = 0;
    bool mBdpt = false;
    size_t mOutputBytes = 0;
    unsigned int mWidth = 0, mHeight = 0;
    unsigned int mAdditionalLightCount = 0;
    std::array<TraceLight,MaxAdditionalLights> mAdditionalLights = {};
    OptixTraversableHandle mGas = 0;
    CUevent mLaunchDone = nullptr;
    bool mLaunched = false;
    const CudaTimingEvents *mTiming = nullptr;
};
