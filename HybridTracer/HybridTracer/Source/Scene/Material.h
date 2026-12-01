#pragma once

#include <DirectXMath.h>
#include "../../Shaders/BSDFTypes.h"

struct Material
{
    DirectX::XMFLOAT3 Albedo =
        {
            1.0f,
            1.0f,
            1.0f};
    bool TwoSided = false;
    unsigned int EmitterLight = 0; // One-based index into Scene::GetAdditionalLights(); zero means no emission.
    HybridBSDF::Model BsdfModel = HybridBSDF::Model::Diffuse;
    HybridBSDF::InterfaceIor Ior;
    HybridBSDF::ConductorParameters Conductor;

    bool IsTwoSided() const { return TwoSided || BsdfModel == HybridBSDF::Model::Dielectric; }
};
