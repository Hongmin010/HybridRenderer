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
    struct Parameters
    {
        Vector3 Reflectance; // Transmission tint for a dielectric.
        Model Kind;
        InterfaceIor Ior;
        ConductorParameters Conductor;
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
    static_assert(sizeof(Parameters) == 52, "BSDF Parameters ABI");
    static_assert(sizeof(SampleResult) == 36, "BSDF SampleResult ABI");
}
