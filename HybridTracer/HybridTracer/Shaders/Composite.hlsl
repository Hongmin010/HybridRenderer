#include "Fullscreen.hlsli"
Texture2D<float> Depth : register(t0);
struct ShadowResult { float Visibility; uint Blocker; float HitDistance; uint Valid; };
StructuredBuffer<ShadowResult> Shadows : register(t1);
struct Radiance { float R,G,B; uint Valid; };
StructuredBuffer<Radiance> Lighting : register(t2);
cbuffer CompositeSettings : register(b0)
{
    uint Width;
    uint PixelCount;
    uint UseShadows;
    uint ShowVisibility;
    uint LightingView; // 0=direct+indirect, 1=direct, 2=indirect
};

float3 ReadLighting(uint index)
{
    Radiance sample = Lighting[index];
    return sample.Valid ? float3(sample.R,sample.G,sample.B) : 0;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    int3 pixel = int3(input.Position.xy,0);
    if (Depth.Load(pixel) >= 1.0f) return LightingView == 2 ? float4(0,0,0,1) : float4(0.08f,0.12f,0.18f,1);
    const uint index = pixel.y * Width + pixel.x;
    // Plane order mirrors IndirectLighting.h: indirect, unshadowed direct, shadowed direct (mixed only).
    const float3 unshadowed = ReadLighting(index + PixelCount);
#ifdef ADDITIONAL_LIGHTS
    const float3 shadowed = ReadLighting(index + 2*PixelCount);
    if (ShowVisibility)
    {
        const float sum = unshadowed.r + unshadowed.g + unshadowed.b;
        const float fraction = sum > 0 ? saturate((shadowed.r + shadowed.g + shadowed.b)/sum) : 0;
        return float4(fraction.xxx,1);
    }
    const float3 direct = UseShadows ? shadowed : unshadowed;
#else
    const ShadowResult shadow = Shadows[index];
    if (ShowVisibility) return float4(shadow.Visibility.xxx,1);
    const float visibility = shadow.Valid ? shadow.Visibility : 0.0f;
    const float3 direct = unshadowed * (UseShadows ? visibility : 1.0f);
#endif
    const float3 indirect = ReadLighting(index);
    return float4(LightingView == 1 ? direct : LightingView == 2 ? indirect : direct + indirect,1);
}
