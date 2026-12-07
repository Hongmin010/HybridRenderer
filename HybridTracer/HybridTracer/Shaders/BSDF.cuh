#pragma once
#include <cuda_runtime.h>
#include "BSDFTypes.h"

// CUDA and OptiX share this BSDF. Directions are world-space unit vectors pointing
// away from the surface. The shading normal faces the outgoing direction.
namespace HybridBSDF
{
    enum class TransportMode { Radiance, Importance };
    constexpr float Pi = 3.14159265358979323846f;
    constexpr float InvPi = 0.31830988618379067154f;

    __device__ __forceinline__ float Dot(Vector3 a, Vector3 b)
    { return a.X*b.X+a.Y*b.Y+a.Z*b.Z; }
    __device__ __forceinline__ Vector3 Scale(Vector3 a, float b)
    { return {a.X*b,a.Y*b,a.Z*b}; }
    __device__ __forceinline__ Vector3 Cross(Vector3 a, Vector3 b)
    { return {a.Y*b.Z-a.Z*b.Y,a.Z*b.X-a.X*b.Z,a.X*b.Y-a.Y*b.X}; }
    __device__ __forceinline__ bool IsUnit(Vector3 a)
    {
        return isfinite(a.X) && isfinite(a.Y) && isfinite(a.Z) && fabsf(Dot(a,a)-1.0f) <= 0.0001f;
    }
    __device__ __forceinline__ bool IsReflectance(Vector3 a)
    {
        return isfinite(a.X) && isfinite(a.Y) && isfinite(a.Z) &&
            a.X >= 0 && a.X <= 1 && a.Y >= 0 && a.Y <= 1 && a.Z >= 0 && a.Z <= 1;
    }
    __device__ __forceinline__ Vector3 Normalize(Vector3 a)
    { return Scale(a,rsqrtf(Dot(a,a))); }

    // Raw BRDF only: NO cosine, PDF division, lighting or visibility included.
    __device__ __forceinline__ Vector3 EvalDiffuseBRDF(Vector3 albedo, Vector3 normal,
        Vector3 incoming, Vector3 outgoing)
    {
        if (!IsReflectance(albedo) || !IsUnit(normal) || !IsUnit(incoming) || !IsUnit(outgoing) ||
            Dot(normal,incoming) <= 0 || Dot(normal,outgoing) <= 0) return {};
        return Scale(albedo,InvPi);
    }

    // Density of SampleDiffuse for an arbitrary incoming direction, not just its own sample.
    __device__ __forceinline__ float PdfDiffuse(Vector3 normal, Vector3 incoming, Vector3 outgoing)
    {
        if (!IsUnit(normal) || !IsUnit(incoming) || !IsUnit(outgoing) || Dot(normal,outgoing) <= 0) return 0;
        return fmaxf(Dot(Normalize(normal),incoming),0.0f)*InvPi;
    }

    __device__ __forceinline__ SampleResult SampleDiffuse(Vector3 albedo, Vector3 normal,
        Vector3 outgoing, float u1, float u2)
    {
        if (!IsReflectance(albedo) || !IsUnit(normal) || !IsUnit(outgoing) || Dot(normal,outgoing) <= 0 ||
            !(u1 >= 0 && u1 < 1) || !(u2 >= 0 && u2 < 1)) return {};
        const Vector3 n = Normalize(normal);
        const Vector3 axis = fabsf(n.Z) < 0.999f ? Vector3{0,0,1} : Vector3{0,1,0};
        const Vector3 tangent = Normalize(Cross(axis,n));
        const Vector3 bitangent = Cross(n,tangent);
        const float radius = sqrtf(u1), phi = 2.0f*Pi*u2;
        const float x = radius*cosf(phi), y = radius*sinf(phi), z = sqrtf(1.0f-u1);
        const Vector3 direction = Normalize({tangent.X*x+bitangent.X*y+n.X*z,
            tangent.Y*x+bitangent.Y*y+n.Y*z,tangent.Z*x+bitangent.Z*y+n.Z*z});
        const float pdf = PdfDiffuse(n,direction,outgoing);
        if (!(pdf > 0)) return {};
        // (rho/pi)*cos / (cos/pi) = rho for this exact BRDF/proposal pair.
        // Black reflectance remains a valid sample; its throughput is zero.
        return {direction,pdf,albedo,SampleMeasure::SolidAngle};
    }

    __device__ __forceinline__ Vector3 Reflect(Vector3 n, Vector3 outgoing, float cosine)
    {
        const auto twiceProjection = Scale(n,2.0f*cosine);
        return Normalize({twiceProjection.X-outgoing.X,twiceProjection.Y-outgoing.Y,twiceProjection.Z-outgoing.Z});
    }

    __device__ __forceinline__ SampleResult SampleMirror(Vector3 reflectance, Vector3 normal, Vector3 outgoing)
    {
        if (!IsReflectance(reflectance) || !IsUnit(normal) || !IsUnit(outgoing)) return {};
        const auto n = Normalize(normal);
        const float cosine = Dot(n,outgoing);
        if (!(cosine > 0)) return {};
        return {Reflect(n,outgoing,cosine),1.0f,reflectance,SampleMeasure::Discrete};
    }

    __device__ __forceinline__ SampleResult SampleDielectric(const Parameters &bsdf, Vector3 normal,
        Vector3 outgoing, float u, bool frontFace, TransportMode mode)
    {
        if (!IsReflectance(bsdf.Reflectance) || !IsUnit(normal) || !IsUnit(outgoing) ||
            !(u >= 0 && u < 1)) return {};
        const auto n = Normalize(normal);
        const float cosI = fminf(Dot(n,outgoing),1.0f);
        if (!(cosI > 0)) return {};
        const float eta = frontFace ? bsdf.Ior.Exterior/bsdf.Ior.Interior : bsdf.Ior.Interior/bsdf.Ior.Exterior;
        const float etaSquared = eta*eta;
        if (!(eta > 0) || !isfinite(etaSquared) || !(etaSquared > 0)) return {};
        if (eta == 1.0f)
            return {Scale(outgoing,-1),1.0f,bsdf.Reflectance,SampleMeasure::Discrete,ScatterEvent::Transmission};

        const float sinSquaredT = etaSquared*fmaxf(1.0f-cosI*cosI,0.0f);
        if (sinSquaredT >= 1.0f)
            return {Reflect(n,outgoing,cosI),1.0f,{1,1,1},SampleMeasure::Discrete};

        const float cosT = sqrtf(1.0f-sinSquaredT);
        const float rs = (eta*cosI-cosT)/(eta*cosI+cosT);
        const float rp = (cosI-eta*cosT)/(cosI+eta*cosT);
        const float fresnel = fminf(1.0f,0.5f*(rs*rs+rp*rp));
        if (u < fresnel)
            return {Reflect(n,outgoing,cosI),fresnel,{1,1,1},SampleMeasure::Discrete};

        const auto normalComponent = Scale(n,eta*cosI-cosT);
        const auto direction = Normalize({normalComponent.X-eta*outgoing.X,
            normalComponent.Y-eta*outgoing.Y,normalComponent.Z-eta*outgoing.Z});
        // Fresnel transmission cancels its selection probability. Only radiance has the eta-squared factor.
        return {direction,1.0f-fresnel,Scale(bsdf.Reflectance,mode == TransportMode::Radiance ? etaSquared : 1.0f),
            SampleMeasure::Discrete,ScatterEvent::Transmission};
    }

    __device__ __forceinline__ float BeckmannD(float cosH, float alphaSquared)
    {
        const float cosSquared = fminf(cosH*cosH,1.0f);
        const float scaled = alphaSquared*cosSquared;
        if (!(scaled > 0)) return 0;
        const float falloff = expf(-(1.0f-cosSquared)/scaled);
        return falloff > 0 ? InvPi*falloff/scaled/cosSquared : 0;
    }

    __device__ __forceinline__ float BeckmannSmithOverCosine(float cosine, float alpha)
    {
        const float scaledSine = alpha*sqrtf(fmaxf(1.0f-cosine*cosine,0.0f));
        if (scaledSine == 0) return 1.0f/cosine;
        const float a = cosine/scaledSine;
        constexpr float invSqrtPi = 0.5641895835477563f;
        return 2.0f/(cosine*(1.0f+erff(a))+scaledSine*expf(-a*a)*invSqrtPi);
    }

    __device__ __forceinline__ float ConductorFresnel(float cosine, float etaSquaredMinusKSquared, float twiceEtaK)
    {
        if (etaSquaredMinusKSquared == 1 && twiceEtaK == 0) return 0;
        const float cosSquared = cosine*cosine;
        const float sinSquared = 1.0f-cosSquared;
        const float real = etaSquaredMinusKSquared-sinSquared;
        const float magnitude = hypotf(real,twiceEtaK);
        const float rootReal = sqrtf(fmaxf(0.5f*(magnitude+real),0.0f));
        const float sumS = magnitude+cosSquared, crossS = 2.0f*cosine*rootReal;
        const float sumP = cosSquared*magnitude+sinSquared*sinSquared, crossP = crossS*sinSquared;
        const float rs = (sumS-crossS)/(sumS+crossS);
        const float rp = rs*(sumP-crossP)/(sumP+crossP);
        return fminf(fmaxf(0.5f*(rs+rp),0.0f),1.0f);
    }

    struct ConductorGeometry
    {
        float CosI, CosO, CosH, CosOH, D;
    };

    __device__ __forceinline__ ConductorGeometry ConductorTerms(Vector3 n, Vector3 wi, Vector3 wo, float alphaSquared)
    {
        const float cosI = Dot(n,wi), cosO = Dot(n,wo);
        if (!(cosI > 0 && cosO > 0 && alphaSquared > 0)) return {};
        const auto h = Normalize({wi.X+wo.X,wi.Y+wo.Y,wi.Z+wo.Z});
        const float cosH = Dot(n,h), cosOH = Dot(wo,h);
        if (!(cosH > 0 && cosOH > 0)) return {};
        return {cosI,cosO,cosH,cosOH,BeckmannD(cosH,alphaSquared)};
    }

    __device__ Vector3 ConductorValue(const Parameters &bsdf, const ConductorGeometry &g)
    {
        if (!(g.D > 0)) return {};
        const auto &m = bsdf.Conductor;
        const float factor = 0.25f*g.D*BeckmannSmithOverCosine(g.CosI,m.Alpha)*BeckmannSmithOverCosine(g.CosO,m.Alpha);
        const float cosine = fminf(g.CosOH,1.0f);
        return {factor*bsdf.Reflectance.X*ConductorFresnel(cosine,m.EtaSquaredMinusKSquared.X,m.TwiceEtaK.X),
            factor*bsdf.Reflectance.Y*ConductorFresnel(cosine,m.EtaSquaredMinusKSquared.Y,m.TwiceEtaK.Y),
            factor*bsdf.Reflectance.Z*ConductorFresnel(cosine,m.EtaSquaredMinusKSquared.Z,m.TwiceEtaK.Z)};
    }

    __device__ __forceinline__ float ConductorDensity(const ConductorGeometry &g)
    {
        // The normal density is D(h) cos(theta_h). Convert to reflected solid angle.
        return g.D > 0 ? g.D*g.CosH/(4.0f*g.CosOH) : 0;
    }

    __device__ SampleResult SampleConductor(const Parameters &bsdf, Vector3 n, Vector3 wo, float u1, float u2)
    {
        const float alpha = bsdf.Conductor.Alpha;
        if (!(alpha > 0 && Dot(n,wo) > 0 && u1 >= 0 && u1 < 1 && u2 >= 0 && u2 < 1)) return {};
        const Vector3 axis = fabsf(n.Z) < 0.999f ? Vector3{0,0,1} : Vector3{0,1,0};
        const auto tangent = Normalize(Cross(axis,n));
        const auto bitangent = Cross(n,tangent);
        const float slope = alpha*sqrtf(-log1pf(-u1));
        const float phi = 2.0f*Pi*u2, x = slope*cosf(phi), y = slope*sinf(phi);
        const auto h = Normalize({n.X+tangent.X*x+bitangent.X*y,n.Y+tangent.Y*x+bitangent.Y*y,
            n.Z+tangent.Z*x+bitangent.Z*y});
        const float cosOH = Dot(wo,h);
        if (!(cosOH > 0)) return {};
        const auto wi = Reflect(h,wo,cosOH);
        const auto g = ConductorTerms(n,wi,wo,bsdf.Conductor.AlphaSquared);
        const float pdf = ConductorDensity(g);
        if (!(pdf > 0) || !isfinite(pdf)) return {};
        return {wi,pdf,Scale(ConductorValue(bsdf,g),g.CosI/pdf),SampleMeasure::SolidAngle};
    }

    __device__ __forceinline__ bool HasContinuousLobes(const Parameters &bsdf)
    {
        return bsdf.Kind == Model::Diffuse || bsdf.Kind == Model::RoughConductor;
    }

    // A fixed reflection direction takes one BSDF sample.
    __device__ __forceinline__ bool HasSingleDirection(const Parameters &bsdf)
    {
        return bsdf.Kind == Model::Mirror;
    }

    // Raw BSDF for continuous directions. The integrator applies cosine, incident light and visibility.
    __device__ __forceinline__ Vector3 Eval(const Parameters &bsdf, Vector3 normal,
        Vector3 incoming, Vector3 outgoing)
    {
        switch (bsdf.Kind)
        {
        case Model::Diffuse: return EvalDiffuseBRDF(bsdf.Reflectance,normal,incoming,outgoing);
        case Model::Mirror: return {};
        case Model::Dielectric: return {};
        case Model::RoughConductor: return ConductorValue(bsdf,ConductorTerms(normal,incoming,outgoing,bsdf.Conductor.AlphaSquared));
        }
        return {};
    }

    // Density with respect to solid angle. Discrete events have no density here.
    __device__ __forceinline__ float Pdf(const Parameters &bsdf, Vector3 normal,
        Vector3 incoming, Vector3 outgoing)
    {
        switch (bsdf.Kind)
        {
        case Model::Diffuse: return PdfDiffuse(normal,incoming,outgoing);
        case Model::Mirror: return 0;
        case Model::Dielectric: return 0;
        case Model::RoughConductor: return ConductorDensity(ConductorTerms(normal,incoming,outgoing,bsdf.Conductor.AlphaSquared));
        }
        return 0;
    }

    struct Evaluation
    {
        Vector3 Value;
        float Pdf;
    };

    __device__ __forceinline__ Evaluation EvalPdf(const Parameters &bsdf, Vector3 normal,
        Vector3 incoming, Vector3 outgoing, bool needPdf)
    {
        switch (bsdf.Kind)
        {
        case Model::Diffuse:
            return {EvalDiffuseBRDF(bsdf.Reflectance,normal,incoming,outgoing),
                needPdf ? PdfDiffuse(normal,incoming,outgoing) : 0.0f};
        case Model::RoughConductor:
        {
            const auto geometry = ConductorTerms(normal,incoming,outgoing,bsdf.Conductor.AlphaSquared);
            return {ConductorValue(bsdf,geometry),needPdf ? ConductorDensity(geometry) : 0.0f};
        }
        case Model::Mirror:
        case Model::Dielectric:
            return {};
        }
        return {};
    }

    // The caller supplies two independent uniform samples in [0, 1).
    __device__ __forceinline__ SampleResult Sample(const Parameters &bsdf, Vector3 normal,
        Vector3 outgoing, float u1, float u2, bool frontFace = true, TransportMode mode = TransportMode::Radiance)
    {
        switch (bsdf.Kind)
        {
        case Model::Diffuse: return SampleDiffuse(bsdf.Reflectance,normal,outgoing,u1,u2);
        case Model::Mirror: return SampleMirror(bsdf.Reflectance,normal,outgoing);
        case Model::Dielectric: return SampleDielectric(bsdf,normal,outgoing,u1,frontFace,mode);
        case Model::RoughConductor: return SampleConductor(bsdf,normal,outgoing,u1,u2);
        }
        return {};
    }
}
