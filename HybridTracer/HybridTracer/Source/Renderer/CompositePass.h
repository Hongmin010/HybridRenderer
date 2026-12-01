#pragma once
#include "FullscreenPipeline.h"
#include <array>

class CompositePass
{
public:
    void Initialize(ID3D12Device *device, ID3D12Resource *depth, ID3D12Resource *shadow,
        ID3D12Resource *lighting, UINT lightingPlanes);
    // Inputs: depth in RENDER_TARGET, shadow and lighting in COMMON. Restores on return.
    // Output: owned linear RGBA16F scene color, left in RENDER_TARGET.
    void Render(ID3D12GraphicsCommandList *list, bool useShadows, bool showVisibility, UINT lightingView = 0);
    ID3D12Resource *GetOutput() const { return mHDR.Get(); }
private:
    FullscreenPipeline mPipeline;
    Microsoft::WRL::ComPtr<ID3D12Resource> mHDR;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> mRTV, mInputs;
    std::array<ID3D12Resource *,3> mSources = {};
    UINT mWidth = 0, mHeight = 0;
};
