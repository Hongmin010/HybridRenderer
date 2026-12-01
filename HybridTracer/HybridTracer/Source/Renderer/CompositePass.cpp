#include "CompositePass.h"
#include "Interop/InteropCommon.h"
#include "../../Shaders/OptixTraceShared.h"
using namespace HybridInterop;

void CompositePass::Initialize(ID3D12Device *device, ID3D12Resource *depth, ID3D12Resource *shadow,
    ID3D12Resource *lighting, UINT lightingPlanes)
{
    mSources = {depth,shadow,lighting};
    const auto description = depth->GetDesc();
    mWidth = static_cast<UINT>(description.Width);
    mHeight = description.Height;
    D3D12_HEAP_PROPERTIES heap = {};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    auto hdr = description;
    hdr.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    hdr.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE clear = {};
    clear.Format = hdr.Format;
    CheckHR(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&hdr,D3D12_RESOURCE_STATE_RENDER_TARGET,
        &clear,IID_PPV_ARGS(&mHDR)), "CreateCommittedResource(HDR)");
    D3D12_DESCRIPTOR_HEAP_DESC descriptors = {};
    descriptors.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    descriptors.NumDescriptors = 1;
    CheckHR(device->CreateDescriptorHeap(&descriptors,IID_PPV_ARGS(&mRTV)), "CreateDescriptorHeap(HDR RTV)");
    device->CreateRenderTargetView(mHDR.Get(),nullptr,mRTV->GetCPUDescriptorHandleForHeapStart());
    descriptors.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    descriptors.NumDescriptors = static_cast<UINT>(mSources.size());
    descriptors.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    CheckHR(device->CreateDescriptorHeap(&descriptors,IID_PPV_ARGS(&mInputs)), "CreateDescriptorHeap(composite SRVs)");
    auto handle = mInputs->GetCPUDescriptorHandleForHeapStart();
    const auto stride = device->GetDescriptorHandleIncrementSize(descriptors.Type);
    for (UINT i = 0; i < mSources.size(); ++i)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (i == 0)
        {
            srv.Format = mSources[i]->GetDesc().Format;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Texture2D.MipLevels = 1;
        }
        else
        {
            srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srv.Buffer.NumElements = mWidth*mHeight*(i == 1 ? 1u : lightingPlanes);
            srv.Buffer.StructureByteStride = i == 1 ? sizeof(ShadowResult) : sizeof(IndirectLighting);
        }
        device->CreateShaderResourceView(mSources[i],&srv,handle);
        handle.ptr += stride;
    }
    const bool hasAdditionalLights = lightingPlanes == MixedLightingPlanes;
    const D3D_SHADER_MACRO defines[] = {{"ADDITIONAL_LIGHTS","1"},{nullptr,nullptr}};
    mPipeline.Initialize(device,L"Composite.hlsl",hdr.Format,static_cast<UINT>(mSources.size()),5,
        hasAdditionalLights ? defines : nullptr);
}

void CompositePass::Render(ID3D12GraphicsCommandList *list, bool useShadows, bool showVisibility, UINT lightingView)
{
    list->OMSetRenderTargets(0,nullptr,FALSE,nullptr);
    for (size_t i = 0; i < mSources.size(); ++i)
        Transition(list,mSources[i],i == 0 ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    struct Constants
    {
        UINT Width, PixelCount, UseShadows, ShowVisibility, LightingView;
    } data = {mWidth,mWidth*mHeight,useShadows ? 1u : 0u,showVisibility ? 1u : 0u,lightingView};
    static_assert(sizeof(Constants) == 20);
    mPipeline.Draw(list,mRTV->GetCPUDescriptorHandleForHeapStart(),mInputs.Get(),mWidth,mHeight,&data);
    for (size_t i = 0; i < mSources.size(); ++i)
        Transition(list,mSources[i],D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            i == 0 ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_COMMON);
}
