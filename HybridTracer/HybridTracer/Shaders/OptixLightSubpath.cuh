#pragma once

namespace HybridLightPath
{
    using namespace HybridBSDF;
    using HybridIndirect::Mix;
    using HybridIndirect::Offset;
    using HybridIndirect::ReadVector;

    __device__ __forceinline__ float Uniform(unsigned int pixel, unsigned int sample, unsigned int dimension)
    {
        // Independent counter range for the selected light path's emission and two scatters.
        const auto counter = 16u*sample+dimension;
        return float(Mix(Mix(pixel) ^ Mix(params.Indirect.Seed ^ 0xb7e15162u) ^
            Mix(counter+0x8aed2a6bu)) >> 8) * (1.0f/16777216.0f);
    }

    __device__ __forceinline__ LightSubpathEmitter SampleEmitter(unsigned int pixel, unsigned int sampleIndex)
    {
        unsigned int eligible[MaxAdditionalLights];
        unsigned int count = 0;
        for (unsigned int index = 0; index < params.AdditionalLightCount; ++index)
        {
            const auto &light = params.AdditionalLights[index];
            if ((light.Kind == TraceLightKind::Point || light.Kind == TraceLightKind::Rectangle) &&
                (light.Emission[0] > 0 || light.Emission[1] > 0 || light.Emission[2] > 0))
                eligible[count++] = index;
        }
        if (count == 0) return {};

        const unsigned int index = eligible[static_cast<unsigned int>(Uniform(pixel,sampleIndex,0)*count)];
        const auto &light = params.AdditionalLights[index];
        LightSubpathEmitter emitter = {};
        emitter.LightIndex = index;
        emitter.Kind = light.Kind;
        emitter.SelectionPdf = 1.0f/count;
        emitter.Position = ReadVector(light.PositionOrDirection);
        if (light.Kind == TraceLightKind::Point)
        {
            const float z = 1-2*Uniform(pixel,sampleIndex,3);
            const float radius = sqrtf(fmaxf(0.0f,1-z*z));
            const float phi = 2*Pi*Uniform(pixel,sampleIndex,4);
            emitter.Direction = {radius*cosf(phi),radius*sinf(phi),z};
            emitter.PositionPdf = 1;
            emitter.DirectionPdf = InvPi/4;
            emitter.Throughput = Scale(ReadVector(light.Emission),1/(emitter.SelectionPdf*emitter.DirectionPdf));
        }
        else
        {
            const auto u = Scale(ReadVector(light.HalfU),2*Uniform(pixel,sampleIndex,1)-1);
            const auto v = Scale(ReadVector(light.HalfV),2*Uniform(pixel,sampleIndex,2)-1);
            emitter.Position.X += u.X+v.X;
            emitter.Position.Y += u.Y+v.Y;
            emitter.Position.Z += u.Z+v.Z;
            emitter.Normal = ReadVector(light.Normal);
            const auto sample = SampleDiffuse({1,1,1},emitter.Normal,emitter.Normal,
                Uniform(pixel,sampleIndex,3),Uniform(pixel,sampleIndex,4));
            if (sample.Measure == SampleMeasure::Invalid) return {};
            emitter.Direction = sample.Direction;
            emitter.PositionPdf = 1/light.Area;
            emitter.DirectionPdf = sample.Pdf;
            const float cosine = Dot(emitter.Normal,emitter.Direction);
            emitter.Throughput = Scale(ReadVector(light.Emission),
                cosine/(emitter.SelectionPdf*emitter.PositionPdf*emitter.DirectionPdf));
        }
        return emitter;
    }

    __device__ __forceinline__ void Trace(BdptLightPath &path, unsigned int pixel, unsigned int sampleIndex,
        unsigned int maxSurfaceHits)
    {
        path = {};
        path.Emitter = SampleEmitter(pixel,sampleIndex);
        const auto &emitter = path.Emitter;
        if (emitter.SelectionPdf == 0) return;

        const auto &settings = params.Settings;
        auto origin = Offset(emitter.Position,emitter.Normal,settings.NormalOffset);
        auto direction = emitter.Direction;
        auto throughput = emitter.Throughput;
        // Trace emission and each accepted continuation. Two scatters can yield three surface hits.
        for (unsigned int step = 0; step < maxSurfaceHits; ++step)
        {
            unsigned int blocker = 0, distance = 0;
            optixTrace(params.Gas,origin,make_float3(direction.X,direction.Y,direction.Z),settings.TMin,settings.TMax,
                0.0f,OptixVisibilityMask(255),OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,blocker,distance);
            if (!blocker) break;
            const auto hit = params.QueryHits[HybridTrace::HitIndex(pixel)];
            if (!hit.Valid) break;
            auto &vertex = path.Surfaces[path.SurfaceCount++];
            HybridIndirect::RecordHit(vertex,hit,direction,throughput);
            if (step+1 == maxSurfaceHits || (!hit.FrontFace && !hit.TwoSided)) break;

            const auto ng = hit.FrontFace ? vertex.GeometricNormal : Scale(vertex.GeometricNormal,-1);
            const auto ns = vertex.ShadingNormal;
            const auto wo = vertex.DirectionToPrevious;
            if (Dot(ng,wo) <= 0) break;
            const auto &bsdf = params.Materials[hit.ObjectIndex].Bsdf;
            const auto sample = Sample(bsdf,ns,wo,Uniform(pixel,sampleIndex,5+2*step),Uniform(pixel,sampleIndex,6+2*step),
                hit.FrontFace != 0,TransportMode::Importance);
            HybridIndirect::RecordScatter(vertex,sample);
            if (sample.Measure == SampleMeasure::Invalid) break;
            const auto sideNormal = sample.Event == ScatterEvent::Transmission ? Scale(ng,-1) : ng;
            if (Dot(sideNormal,sample.Direction) <= 0) break;

            // Adjoint shading-normal correction for transport starting at the emitter.
            const float denominator = Dot(wo,ng)*Dot(sample.Direction,ns);
            if (denominator == 0) break;
            const float correction = fabsf(Dot(wo,ns)*Dot(sample.Direction,ng)/denominator);
#ifndef BDPT_COMPACT_PATHS
            HybridIndirect::RecordReverse(vertex,bsdf,ns,wo,sample);
#endif
            throughput = Scale({throughput.X*sample.Weight.X,throughput.Y*sample.Weight.Y,
                throughput.Z*sample.Weight.Z},correction);
#ifndef BDPT_COMPACT_PATHS
            ++path.ScatterCount;
#endif
            origin = Offset(vertex.Position,sideNormal,settings.NormalOffset);
            direction = sample.Direction;
        }
    }

#ifdef RECORD_CAMERA_SUBPATH
    __device__ __forceinline__ void Record(unsigned int pixel)
    {
        Trace(*params.LightPath,pixel,params.CameraPathSample,LightSubpathMaxScatters+1);
    }
#endif
}
