#include <optix.h>
#include "OptixTraceShared.h"
#include "OptixSurface.cuh"

extern "C" { __constant__ OptixTraceLaunchParams params; }
namespace HybridTrace
{
    __device__ __forceinline__ unsigned int Pixel()
    {
        const auto index = optixGetLaunchIndex();
#ifdef TRACE_SAMPLE_LANES
        return (index.y+params.TileY)*params.Width+index.x;
#else
        return index.y*params.Width+index.x;
#endif
    }
    __device__ __forceinline__ unsigned int SampleBegin()
    {
#ifdef TRACE_SAMPLE_LANES
        return params.SampleBase+optixGetLaunchIndex().z;
#else
        return 0;
#endif
    }
    __device__ __forceinline__ unsigned int SampleEnd(unsigned int count)
    {
#ifdef TRACE_SAMPLE_LANES
        return min(count,SampleBegin()+1);
#else
        return count;
#endif
    }
    __device__ __forceinline__ unsigned int HitIndex(unsigned int pixel)
    {
#ifdef TRACE_SAMPLE_LANES
        return pixel-params.TileY*params.Width+optixGetLaunchIndex().z*params.TilePixels;
#else
        return pixel;
#endif
    }
    __device__ __forceinline__ unsigned int LightingIndex(unsigned int pixel, unsigned int plane)
    {
#ifdef TRACE_SAMPLE_LANES
        return HitIndex(pixel)+plane*params.TilePixels*params.BatchSamples;
#else
        return pixel+plane*params.Width*params.Height;
#endif
    }
}
#include "OptixIndirect.cuh"
#if defined(RECORD_CAMERA_SUBPATH) || defined(RENDER_BDPT_FRAME)
#include "OptixLightSubpath.cuh"
#include "OptixBdptConnections.cuh"
#endif

extern "C" __global__ void __raygen__shadow()
{
#ifdef RECORD_CAMERA_SUBPATH
    if (params.BdptOutput)
    {
        HybridBdpt::Record();
        return;
    }
#endif
    const unsigned int i = HybridTrace::Pixel();
#ifdef RENDER_BDPT_FRAME
    HybridBdpt::Render(i);
#else
    if (params.QueryRays)
    {
        const auto ray = params.QueryRays[i];
        if (HybridSurface::ValidRay(ray))
        {
            unsigned int blocker = 0, distance = 0;
            optixTrace(params.Gas,make_float3(ray.OriginX,ray.OriginY,ray.OriginZ),
                make_float3(ray.DirectionX,ray.DirectionY,ray.DirectionZ),ray.TMin,ray.TMax,
                0.0f,OptixVisibilityMask(255),OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,blocker,distance);
            if (blocker) return;
        }
        params.QueryHits[HybridTrace::HitIndex(i)] = {};
        return;
    }
    const SurfaceInput s = params.Surfaces[i];
    ShadowResult result = {};
    if (s.Position.Valid == 1.0f)
    {
        result.Valid = 1;
        result.Visibility = 1.0f;
        // With additional lights, the visibility view reads the lighting planes.
        // Shadow-only launches and directional-only views still need the raw shadow result.
        const bool traceDirectional = !params.IndirectOutput || !params.AdditionalLightCount ||
            params.IndirectDebug || HybridIndirect::HasDirectionalIrradiance();
        if (traceDirectional && HybridTrace::SampleBegin() == 0)
        {
            const ShadowSettings settings = params.Settings;
            const float3 origin = make_float3(
                s.Position.X + s.NormalX * settings.NormalOffset,
                s.Position.Y + s.NormalY * settings.NormalOffset,
                s.Position.Z + s.NormalZ * settings.NormalOffset);
            const float3 direction = make_float3(settings.LightX, settings.LightY, settings.LightZ);
            unsigned int blocker = 0, distance = 0;
            // Closest hit supplies distance and object ID for raw shadow diagnostics.
            optixTrace(params.Gas, origin, direction, settings.TMin, settings.TMax,
                0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                0, 1, 0, blocker, distance);
            result.Visibility = blocker == 0 ? 1.0f : 0.0f;
            result.Blocker = blocker;
            result.HitDistance = __uint_as_float(distance);
        }
    }
    if (HybridTrace::SampleBegin() == 0) params.Output[i] = result;
    if (params.IndirectOutput)
    {
        const auto material = s.Position.Valid == 1.0f ? HybridIndirect::PrimaryMaterial(s) : TraceMaterial{};
        HybridIndirect::EvaluateDirect(i,s,result.Visibility > 0,material);
        HybridIndirect::Evaluate(i,s,material);
#ifdef RECORD_CAMERA_SUBPATH
        if (params.LightPath && i == params.CameraPathPixel) HybridLightPath::Record(i);
#endif
    }
#endif
}

extern "C" __global__ void __miss__shadow()
{
    optixSetPayload_0(0);
    optixSetPayload_1(__float_as_uint(0.0f));
}

extern "C" __global__ void __closesthit__shadow()
{
    const auto *data = reinterpret_cast<const SceneHitData *>(optixGetSbtDataPointer());
    optixSetPayload_0(data->ObjectIndex + 1);
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    if (params.QueryHits)
    {
        params.QueryHits[HybridTrace::HitIndex(HybridTrace::Pixel())] = HybridSurface::ReadCurrentHit(*data,
            params.Materials[data->ObjectIndex]);
    }
}
