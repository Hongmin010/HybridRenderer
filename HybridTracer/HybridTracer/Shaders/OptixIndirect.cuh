#pragma once
#include "BSDF.cuh"

namespace HybridIndirect
{
    using HybridBSDF::Vector3;
    using HybridBSDF::SampleResult;

    __device__ __forceinline__ bool HasDirectionalIrradiance()
    {
        const auto &light = params.Indirect;
        return light.IrradianceR > 0 || light.IrradianceG > 0 || light.IrradianceB > 0;
    }

    __device__ __forceinline__ TraceMaterial PrimaryMaterial(const SurfaceInput &surface)
    {
        const auto objectId = SurfaceObjectId(surface.ObjectKey);
        if (objectId && objectId <= params.MaterialCount) return params.Materials[objectId-1];
        // Standalone surface probes supply diffuse inputs without a raster object.
        return {{{surface.AlbedoR,surface.AlbedoG,surface.AlbedoB},HybridBSDF::Model::Diffuse},0,0};
    }

    // Integer avalanche mixer; distinct counter dimensions, 24-bit [0,1) conversion.
    __device__ __forceinline__ unsigned int Mix(unsigned int x)
    {
        x ^= x >> 16; x *= 0x7feb352du;
        x ^= x >> 15; x *= 0x846ca68bu;
        return x ^ (x >> 16);
    }
    __device__ __forceinline__ float Uniform(unsigned int pixel, unsigned int sample, unsigned int dimension)
    {
        return float(Mix(Mix(pixel) ^ Mix(params.Indirect.Seed) ^
            Mix(sample*2u+dimension+0x9e3779b9u)) >> 8) * (1.0f/16777216.0f);
    }
    __device__ __forceinline__ float3 Offset(Vector3 position, Vector3 normal, float epsilon)
    {
        return make_float3(position.X+normal.X*epsilon,position.Y+normal.Y*epsilon,
            position.Z+normal.Z*epsilon);
    }

    __device__ __forceinline__ bool VisibleFrom(float3 origin, Vector3 light, float tMin, float tMax)
    {
        unsigned int blocker = 1, distance = 0;
        optixTrace(params.Gas,origin,make_float3(light.X,light.Y,light.Z),tMin,tMax,
            0.0f,OptixVisibilityMask(255),OPTIX_RAY_FLAG_DISABLE_ANYHIT |
            OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,0,1,0,blocker,distance);
        return blocker == 0;
    }

    __device__ __forceinline__ Vector3 ReadVector(const float (&xyz)[3])
    {
        return {xyz[0],xyz[1],xyz[2]};
    }

    __device__ __forceinline__ float LightUniform(unsigned int pixel, unsigned int sample,
        unsigned int vertex, unsigned int lightIndex, unsigned int dimension)
    {
        // Separate counters for light samples and cosine-BSDF samples.
        const auto counter = (vertex*MaxAdditionalLights+lightIndex)*MaxIndirectSamples+sample;
        return float(Mix(Mix(pixel) ^ Mix(params.Indirect.Seed ^ 0x3c6ef372u) ^
            Mix(2u*counter+dimension+0xbb67ae85u)) >> 8) * (1.0f/16777216.0f);
    }

    struct LightContribution
    {
        Vector3 Unoccluded;
        bool Visible;
    };

    // Both strategies use a solid-angle PDF. The caller can divide both PDFs by
    // the light PDF, so the pair is (1, p_bsdf/p_light) without a grazing division.
    __device__ __forceinline__ float PowerWeight(float sampled, float other)
    {
        if (sampled < other)
        {
            const float ratio = sampled/other;
            return ratio*ratio/(1.0f+ratio*ratio);
        }
        const float ratio = other/sampled;
        return 1.0f/(1.0f+ratio*ratio);
    }

    __device__ __forceinline__ float InverseRectanglePdf(const TraceLight &light, float distanceSquared,
        Vector3 direction)
    {
        return light.Area*fmaxf(-HybridBSDF::Dot(ReadVector(light.Normal),direction),0.0f)/distanceSquared;
    }

    __device__ __forceinline__ bool LightVisible(TraceLightKind kind, Vector3 position, Vector3 ng,
        Vector3 direction, Vector3 target)
    {
        using namespace HybridBSDF;
        const auto &settings = params.Settings;
        const float3 origin = Offset(position,ng,settings.NormalOffset);
        float tMax = settings.TMax;
        if (kind != TraceLightKind::Directional)
        {
            // Aim at the same emitter sample after the origin offset. Geometry behind it cannot shadow it.
            const Vector3 segment = {target.X-origin.x,target.Y-origin.y,target.Z-origin.z};
            const float distance = sqrtf(Dot(segment,segment));
            if (distance <= 2*settings.TMin) return true;
            direction = Scale(segment,1.0f/distance);
            tMax = fminf(tMax,distance-settings.TMin);
        }
        return VisibleFrom(origin,direction,settings.TMin,tMax);
    }

    __device__ __forceinline__ SampleResult SampleVertex(unsigned int pixel, unsigned int sample,
        unsigned int vertex, const HybridBSDF::Parameters &bsdf, Vector3 normal, Vector3 outgoing, bool frontFace)
    {
        const auto counter = sample+vertex*MaxIndirectSamples;
        return HybridBSDF::Sample(bsdf,normal,outgoing,Uniform(pixel,counter,0),Uniform(pixel,counter,1),frontFace);
    }

    __device__ __forceinline__ LightContribution SampleLight(unsigned int pixel, unsigned int sample,
        unsigned int vertex, unsigned int lightIndex, Vector3 position, Vector3 ng, Vector3 ns,
        Vector3 wo, const HybridBSDF::Parameters &bsdf)
    {
        using namespace HybridBSDF;
        if (!HasContinuousLobes(bsdf)) return {};
        const auto &light = params.AdditionalLights[lightIndex];
        const bool rectangle = light.Kind == TraceLightKind::Rectangle;
        Vector3 direction = ReadVector(light.PositionOrDirection);
        Vector3 target = direction;
        float weight = 1.0f;
        if (light.Kind != TraceLightKind::Directional)
        {
            if (rectangle)
            {
                const auto u = Scale(ReadVector(light.HalfU),2*LightUniform(pixel,sample,vertex,lightIndex,0)-1);
                const auto v = Scale(ReadVector(light.HalfV),2*LightUniform(pixel,sample,vertex,lightIndex,1)-1);
                target = {target.X+u.X+v.X,target.Y+u.Y+v.Y,target.Z+u.Z+v.Z};
            }
            const Vector3 delta = {target.X-position.X,target.Y-position.Y,target.Z-position.Z};
            const float distanceSquared = Dot(delta,delta);
            if (!(distanceSquared > 0) || !isfinite(distanceSquared)) return {};
            direction = Scale(delta,rsqrtf(distanceSquared));
            weight = rectangle ? InverseRectanglePdf(light,distanceSquared,direction) : 1.0f/distanceSquared;
        }
        const float cosine = Dot(ns,direction);
        if (cosine <= 0 || Dot(ng,direction) <= 0 || !(weight > 0) || !isfinite(weight)) return {};
        const auto evaluation = EvalPdf(bsdf,ns,direction,wo,rectangle);
        if (rectangle)
        {
            weight *= PowerWeight(1.0f,evaluation.Pdf*weight);
            if (!(weight > 0) || !isfinite(weight)) return {};
        }
        const auto f = evaluation.Value;
        const float factor = cosine*weight;
        const Vector3 unoccluded = {f.X*light.Emission[0]*factor,
            f.Y*light.Emission[1]*factor,f.Z*light.Emission[2]*factor};
        if (unoccluded.X == 0 && unoccluded.Y == 0 && unoccluded.Z == 0) return {};
        return {unoccluded,LightVisible(light.Kind,position,ng,direction,target)};
    }

    __device__ __forceinline__ LightContribution ConnectBsdfToRectangle(const TraceLight &light,
        Vector3 position, Vector3 ng, const SampleResult &sample)
    {
        using namespace HybridBSDF;
        const Vector3 direction = sample.Direction;
        const auto sideNormal = sample.Event == ScatterEvent::Transmission ? Scale(ng,-1) : ng;
        const float lightCosine = -Dot(ReadVector(light.Normal),direction);
        if (sample.Measure == SampleMeasure::Invalid || lightCosine <= 0 || Dot(sideNormal,direction) <= 0) return {};

        // Native XML rectangles can be virtual. Intersect the emitter footprint
        // analytically for both kinds, then use the same visibility test as NEE.
        const auto center = ReadVector(light.PositionOrDirection);
        const Vector3 relative = {position.X-center.X,position.Y-center.Y,position.Z-center.Z};
        const float distance = Dot(relative,ReadVector(light.Normal))/lightCosine;
        const float distanceSquared = distance*distance;
        if (!(distance > 0) || !(distanceSquared > 0) || !isfinite(distanceSquared)) return {};
        const auto step = Scale(direction,distance);
        const Vector3 offset = {relative.X+step.X,relative.Y+step.Y,relative.Z+step.Z};
        const auto u = ReadVector(light.HalfU), v = ReadVector(light.HalfV);
        if (fabsf(Dot(offset,u)) > Dot(u,u) || fabsf(Dot(offset,v)) > Dot(v,v)) return {};

        float weight = 1.0f;
        if (sample.Measure == SampleMeasure::SolidAngle)
        {
            const float inversePdf = InverseRectanglePdf(light,distanceSquared,direction);
            if (!(inversePdf > 0) || !isfinite(inversePdf)) return {};
            weight = PowerWeight(sample.Pdf*inversePdf,1.0f);
        }
        const Vector3 unoccluded = {sample.Weight.X*light.Emission[0]*weight,
            sample.Weight.Y*light.Emission[1]*weight,sample.Weight.Z*light.Emission[2]*weight};
        if (unoccluded.X == 0 && unoccluded.Y == 0 && unoccluded.Z == 0) return {};
        const Vector3 target = {position.X+step.X,position.Y+step.Y,position.Z+step.Z};
        return {unoccluded,LightVisible(light.Kind,position,sideNormal,direction,target)};
    }

    __device__ __forceinline__ void Accumulate(IndirectLighting &output, Vector3 contribution, Vector3 weight)
    {
        output.R += contribution.X*weight.X;
        output.G += contribution.Y*weight.Y;
        output.B += contribution.Z*weight.Z;
    }

    __device__ __forceinline__ void AccumulateDirect(IndirectLighting &direct, IndirectLighting &unshadowed,
        const LightContribution &value, float scale)
    {
        const Vector3 weight = {scale,scale,scale};
        Accumulate(unshadowed,value.Unoccluded,weight);
        if (value.Visible) Accumulate(direct,value.Unoccluded,weight);
    }

    __device__ __forceinline__ void EvaluateDirect(unsigned int pixel, const SurfaceInput &surface,
        bool directionalVisible, const TraceMaterial &material)
    {
        using namespace HybridBSDF;
        IndirectLighting direct = {}, unshadowed = {};
        if (surface.Position.Valid == 1.0f)
        {
            direct.Valid = unshadowed.Valid = 1;
            const Vector3 position = {surface.Position.X,surface.Position.Y,surface.Position.Z};
            const Vector3 normal = {surface.NormalX,surface.NormalY,surface.NormalZ};
            const bool frontFace = (surface.ObjectKey & 1u) == 0;
            const auto wo = Normalize({params.Indirect.CameraX-position.X,
                params.Indirect.CameraY-position.Y,params.Indirect.CameraZ-position.Z});
            // The first raster hit can see the front side of an emissive rectangle.
            const auto emitter = material.EmitterLight;
            if (HybridTrace::SampleBegin() == 0 && emitter && emitter <= params.AdditionalLightCount && frontFace)
            {
                const auto &radiance = params.AdditionalLights[emitter-1].Emission;
                direct = unshadowed = {radiance[0],radiance[1],radiance[2],1};
            }
            const auto &irradiance = params.Indirect;
            if (HybridTrace::SampleBegin() == 0 && HasDirectionalIrradiance())
            {
                const auto &settings = params.Settings;
                const Vector3 wi = {settings.LightX,settings.LightY,settings.LightZ};
                const auto f = Eval(material.Bsdf,normal,wi,wo);
                const float cosine = fmaxf(Dot(normal,wi),0.0f);
                const Vector3 value = {f.X*irradiance.IrradianceR*cosine,
                    f.Y*irradiance.IrradianceG*cosine,f.Z*irradiance.IrradianceB*cosine};
                AccumulateDirect(direct,unshadowed,{value,directionalVisible},1.0f);
            }
            for (unsigned int light = 0; light < params.AdditionalLightCount; ++light)
            {
                const auto &source = params.AdditionalLights[light];
                const bool rectangle = source.Kind == TraceLightKind::Rectangle;
                const auto samples = rectangle && !HasSingleDirection(material.Bsdf) ?
                    params.Indirect.SamplesPerPixel : 1u;
                const float scale = 1.0f/samples;
                for (unsigned int sample = HybridTrace::SampleBegin(); sample < HybridTrace::SampleEnd(samples); ++sample)
                {
                    const auto value = SampleLight(pixel,sample,0,light,position,normal,normal,wo,material.Bsdf);
                    AccumulateDirect(direct,unshadowed,value,scale);
                    if (rectangle)
                        AccumulateDirect(direct,unshadowed,ConnectBsdfToRectangle(source,position,normal,
                            SampleVertex(pixel,sample,0,material.Bsdf,normal,wo,frontFace)),scale);
                }
            }
        }
        params.IndirectOutput[HybridTrace::LightingIndex(pixel,UnshadowedDirectPlane)] = unshadowed;
        if (params.AdditionalLightCount)
            params.IndirectOutput[HybridTrace::LightingIndex(pixel,ShadowedDirectPlane)] = direct;
    }

#if defined(RECORD_CAMERA_SUBPATH) || defined(RENDER_BDPT_FRAME)
    __device__ __forceinline__ void RecordScatter(BdptVertex &vertex, const SampleResult &sample)
    {
        if (sample.Measure == HybridBSDF::SampleMeasure::Invalid) return;
        vertex.SampleDirection = sample.Direction;
        vertex.SampleWeight = sample.Weight;
        vertex.SamplePdf = sample.Pdf;
        vertex.Measure = sample.Measure;
        vertex.Event = sample.Event;
    }

#ifndef BDPT_COMPACT_PATHS
    __device__ __forceinline__ void RecordReverse(BdptVertex &vertex, const HybridBSDF::Parameters &bsdf,
        Vector3 ns, Vector3 wo, const SampleResult &sample)
    {
        using namespace HybridBSDF;
        // Mirror reflection and smooth dielectric Fresnel selection preserve the inverse event's mass.
        vertex.ReversePdf = sample.Measure == SampleMeasure::Discrete ? sample.Pdf : Pdf(bsdf,ns,wo,sample.Direction);
        vertex.ReverseMeasure = sample.Measure;
    }
#endif

    __device__ __forceinline__ void RecordHit(BdptVertex &vertex, const SurfaceHit &hit,
        Vector3 direction, Vector3 throughput)
    {
        using namespace HybridBSDF;
        vertex.Position = {hit.PositionX,hit.PositionY,hit.PositionZ};
        vertex.GeometricNormal = {hit.GeometricNormalX,hit.GeometricNormalY,hit.GeometricNormalZ};
        vertex.ShadingNormal = {hit.ShadingNormalX,hit.ShadingNormalY,hit.ShadingNormalZ};
        const auto oriented = hit.FrontFace ? vertex.GeometricNormal : Scale(vertex.GeometricNormal,-1);
        if (Dot(vertex.ShadingNormal,oriented) < 0) vertex.ShadingNormal = Scale(vertex.ShadingNormal,-1);
        vertex.DirectionToPrevious = Scale(direction,-1);
        vertex.Throughput = throughput;
        vertex.MaterialIndex = hit.ObjectIndex;
#ifndef BDPT_COMPACT_PATHS
        vertex.PrimitiveIndex = hit.PrimitiveIndex;
#endif
        vertex.FrontFace = hit.FrontFace;
    }
#endif

    __device__ __forceinline__ void Evaluate(unsigned int i, const SurfaceInput &a, const TraceMaterial &material)
    {
        using namespace HybridBSDF;
        IndirectLighting result = {};
        IndirectSampleDebug debug = {};
        result.Valid = a.Position.Valid == 1.0f ? 1u : 0u;
#ifdef RECORD_CAMERA_SUBPATH
        auto *path = i == params.CameraPathPixel ? params.CameraPath : nullptr;
        if (path)
        {
            *path = {};
            path->Seed = params.Indirect.Seed;
            path->SampleIndex = params.CameraPathSample;
            path->MaxBounces = params.Indirect.MaxBounces;
            if (result.Valid)
            {
                auto &first = path->Vertices[0];
                first.Position = {a.Position.X,a.Position.Y,a.Position.Z};
                first.ShadingNormal = {a.NormalX,a.NormalY,a.NormalZ};
                first.DirectionToPrevious = Normalize({params.Indirect.CameraX-a.Position.X,
                    params.Indirect.CameraY-a.Position.Y,params.Indirect.CameraZ-a.Position.Z});
                const auto objectId = SurfaceObjectId(a.ObjectKey);
                first.MaterialIndex = objectId ? objectId-1 : ~0u;
                first.FrontFace = (a.ObjectKey & 1u) == 0;
                first.Throughput = {1,1,1};
                path->VertexCount = 1;
            }
        }
#endif
        if (result.Valid && params.Indirect.MaxBounces != 0)
        {
            result.Valid = 1;
            const auto &settings = params.Settings;
            const Vector3 nA = {a.NormalX,a.NormalY,a.NormalZ};
            const auto &primaryBsdf = material.Bsdf;
            const Vector3 woA = Normalize({params.Indirect.CameraX-a.Position.X,
                params.Indirect.CameraY-a.Position.Y,params.Indirect.CameraZ-a.Position.Z});
            const Vector3 light = {settings.LightX,settings.LightY,settings.LightZ};
            const bool sampleDirectional = HasDirectionalIrradiance() || params.IndirectDebug;
            for (unsigned int sampleIndex = HybridTrace::SampleBegin();
                sampleIndex < HybridTrace::SampleEnd(params.Indirect.SamplesPerPixel); ++sampleIndex)
            {
#ifdef RECORD_CAMERA_SUBPATH
                const bool recordSample = path && sampleIndex == path->SampleIndex;
#endif
                debug = {};
                Vector3 position = {a.Position.X,a.Position.Y,a.Position.Z};
                Vector3 ng = nA, ns = nA, wo = woA;
                auto bsdf = primaryBsdf;
                bool frontFace = (a.ObjectKey & 1u) == 0;
                Vector3 throughput = {1,1,1};
                for (unsigned int bounce = 0; bounce < params.Indirect.MaxBounces; ++bounce)
                {
                    const auto sample = SampleVertex(i,sampleIndex,bounce,bsdf,ns,wo,frontFace);
#ifdef RECORD_CAMERA_SUBPATH
                    if (recordSample) RecordScatter(path->Vertices[bounce],sample);
#endif
                    if (sample.Measure == SampleMeasure::Invalid) break;
                    const auto d = sample.Direction;
                    const auto sideNormal = sample.Event == ScatterEvent::Transmission ? Scale(ng,-1) : ng;
                    if (Dot(sideNormal,d) <= 0) break;
#ifdef RECORD_CAMERA_SUBPATH
                    if (recordSample && bounce != 0) RecordReverse(path->Vertices[bounce],bsdf,ns,wo,sample);
#endif
                    throughput = {throughput.X*sample.Weight.X,throughput.Y*sample.Weight.Y,
                        throughput.Z*sample.Weight.Z};
                    const float3 origin = Offset(position,sideNormal,settings.NormalOffset);
                    const bool record = bounce == 0 && params.IndirectDebug;
                    if (record)
                    {
                        debug.Ray = {origin.x,origin.y,origin.z,settings.TMin,d.X,d.Y,d.Z,settings.TMax,1,0,0,0};
                        debug.WeightR=sample.Weight.X; debug.WeightG=sample.Weight.Y; debug.WeightB=sample.Weight.Z;
                        debug.Pdf=sample.Pdf; debug.SampleValid=1;
                    }
                    unsigned int blocker = 0, distance = 0;
                    optixTrace(params.Gas,origin,make_float3(d.X,d.Y,d.Z),settings.TMin,settings.TMax,
                        0.0f,OptixVisibilityMask(255),OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,blocker,distance);
                    const SurfaceHit hit = blocker ? params.QueryHits[HybridTrace::HitIndex(i)] : SurfaceHit{};
                    if (record) debug.Hit = hit;
#ifdef RECORD_CAMERA_SUBPATH
                    if (recordSample && hit.Valid) RecordHit(path->Vertices[path->VertexCount++],hit,d,throughput);
#endif
                    if (!hit.Valid || (!hit.FrontFace && !hit.TwoSided)) break;
                    frontFace = hit.FrontFace != 0;
                    position = {hit.PositionX,hit.PositionY,hit.PositionZ};
                    ng = {hit.GeometricNormalX,hit.GeometricNormalY,hit.GeometricNormalZ};
                    if (!frontFace) ng = Scale(ng,-1);
                    ns = {hit.ShadingNormalX,hit.ShadingNormalY,hit.ShadingNormalZ};
                    if (Dot(ns,ng) < 0) ns = Scale(ns,-1);
                    wo = Scale(d,-1);
                    if (Dot(ng,wo) <= 0) break;
                    bsdf = params.Materials[hit.ObjectIndex].Bsdf;

                    // A surface without a direct contribution can still scatter the path onward.
                    if (sampleDirectional && Dot(ng,light) > 0)
                    {
                        const auto f = Eval(bsdf,ns,light,wo);
                        if (f.X != 0 || f.Y != 0 || f.Z != 0)
                        {
                            const float cosine = fmaxf(Dot(ns,light),0.0f);
                            const float visibility = VisibleFrom(Offset(position,ng,settings.NormalOffset),light,settings.TMin,settings.TMax)
                                ? 1.0f : 0.0f;
                            if (record) debug.Visibility = visibility;
                            const float factor = cosine*visibility;
                            result.R += throughput.X*f.X*params.Indirect.IrradianceR*factor;
                            result.G += throughput.Y*f.Y*params.Indirect.IrradianceG*factor;
                            result.B += throughput.Z*f.Z*params.Indirect.IrradianceB*factor;
                        }
                    }
                    if (params.AdditionalLightCount && Dot(ns,wo) > 0)
                    {
                        for (unsigned int lightIndex = 0; lightIndex < params.AdditionalLightCount; ++lightIndex)
                        {
                            const auto extra = SampleLight(i,sampleIndex,bounce+1,lightIndex,position,ng,ns,wo,bsdf);
                            if (extra.Visible) Accumulate(result,extra.Unoccluded,throughput);
                            const auto &source = params.AdditionalLights[lightIndex];
                            if (source.Kind == TraceLightKind::Rectangle)
                            {
                                const auto bsdfHit = ConnectBsdfToRectangle(source,position,ng,
                                    SampleVertex(i,sampleIndex,bounce+1,bsdf,ns,wo,frontFace));
                                if (bsdfHit.Visible) Accumulate(result,bsdfHit.Unoccluded,throughput);
                            }
                        }
                    }
                    if (throughput.X == 0 && throughput.Y == 0 && throughput.Z == 0) break;
                }
            }
#ifndef TRACE_SAMPLE_LANES
            const float invCount = 1.0f/params.Indirect.SamplesPerPixel;
            result.R *= invCount; result.G *= invCount; result.B *= invCount;
#endif
        }
        params.IndirectOutput[HybridTrace::LightingIndex(i,0)] = result;
        if (params.IndirectDebug) params.IndirectDebug[i] = debug;
    }
}
