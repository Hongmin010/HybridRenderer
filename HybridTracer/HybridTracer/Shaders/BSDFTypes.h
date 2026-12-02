#pragma once

namespace HybridBSDF
{
    struct Vector3 { float X, Y, Z; };

    enum class Model : unsigned int { Diffuse, Mirror, Dielectric, RoughConductor };
    struct InterfaceIor
    {
        float Interior = 1.5f;
        float Exterior = 1.0f;
    };
    struct ConductorParameters
    {
        Vector3 Eta = {};
        Vector3 K = {};
        float Alpha = 0.1f;
    };
    struct PreparedConductorParameters
    {
        Vector3 EtaSquaredMinusKSquared = {};
        Vector3 TwiceEtaK = {};
        float Alpha = 0.1f;
        float AlphaSquared = 0.1f*0.1f;
    };

#if defined(__CUDACC__)
    __host__ __device__
#endif
    inline PreparedConductorParameters PrepareConductor(const ConductorParameters &metal)
    {
        const auto &eta = metal.Eta;
        const auto &k = metal.K;
        return {{eta.X*eta.X-k.X*k.X,eta.Y*eta.Y-k.Y*k.Y,eta.Z*eta.Z-k.Z*k.Z},
            {2.0f*eta.X*k.X,2.0f*eta.Y*k.Y,2.0f*eta.Z*k.Z},metal.Alpha,metal.Alpha > 0 ? metal.Alpha*metal.Alpha : 0.0f};
    }

    struct Parameters
    {
        Vector3 Reflectance; // Transmission tint for a dielectric.
        Model Kind;
        InterfaceIor Ior;
        PreparedConductorParameters Conductor;
    };

    enum class SampleMeasure : unsigned int { Invalid, SolidAngle, Discrete };
    enum class ScatterEvent : unsigned int { Reflection, Transmission };
    // All directions point away from the surface. Weight includes the scattering
    // contribution divided by its sampling probability, including the cosine for smooth lobes.
    struct SampleResult
    {
        Vector3 Direction;
        float Pdf; // Density per unit solid angle, or probability mass for a discrete event.
        Vector3 Weight;
        SampleMeasure Measure;
        ScatterEvent Event = ScatterEvent::Reflection;
    };
    static_assert(sizeof(Vector3) == 12, "Vector3 ABI");
    static_assert(sizeof(ConductorParameters) == 28, "Conductor parameters ABI");
    static_assert(sizeof(Parameters) == 56, "BSDF Parameters ABI");
    static_assert(sizeof(SampleResult) == 36, "BSDF SampleResult ABI");
}
