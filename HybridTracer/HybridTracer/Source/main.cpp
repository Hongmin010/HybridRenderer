#include "Core/Application.h"
#include "Renderer/IndirectBounceOptions.h"
#include <d3d12sdklayers.h>
#include <cwchar>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

int wmain(int argc, wchar_t **argv)
{
    try
    {
        bool smoke=false,profile=false,accumulation=true,bdpt=false,baseline=false;
        std::optional<bool> sampleParallel;
        unsigned int maxIndirectBounces=DefaultIndirectBounces;
        unsigned int samplesPerFrame=0;
        std::filesystem::path sceneFile;
#ifndef HYBRIDTRACER_HAS_HYBRID_RENDERER
        bool hasBounceOption=false;
#endif
        for (int i=1;i<argc;++i)
        {
            const std::wstring flag=argv[i];
            if (flag==L"--smoke-test") smoke=true;
            else if (flag==L"--profile") profile=true;
            else if (flag==L"--bdpt") bdpt=true;
            else if (flag==L"--baseline") baseline=true;
            else if (flag==L"--sample-parallel") sampleParallel=true;
            else if (flag==L"--pixel-parallel") sampleParallel=false;
            else if (flag==L"--spp")
            {
                size_t used=0;
                if (++i>=argc) throw std::invalid_argument("--spp expects an integer from 1 to 4096.");
                const auto value=std::stoul(argv[i],&used);
                if (used!=std::wcslen(argv[i]) || !value || value>MaxIndirectSamples)
                    throw std::invalid_argument("--spp expects an integer from 1 to 4096.");
                samplesPerFrame=static_cast<unsigned int>(value);
            }
            else if (flag==L"--no-accumulation") accumulation=false;
            else if (flag==L"--scene")
            {
                if (++i >= argc || !*argv[i] || argv[i][0]==L'-' || !sceneFile.empty())
                    throw std::runtime_error("--scene expects one scene file path.");
                sceneFile=argv[i];
            }
            else if (flag==L"--bounces")
            {
                maxIndirectBounces=ParseIndirectBounceCount(++i < argc ? argv[i] : nullptr);
#ifndef HYBRIDTRACER_HAS_HYBRID_RENDERER
                hasBounceOption=true;
#endif
            }
            else throw std::runtime_error("Usage: HybridTracer [--scene path.xml] [--bounces 0..8] [--bdpt] [--spp 1..4096] [--baseline | --sample-parallel | --pixel-parallel] [--profile] [--no-accumulation] [--smoke-test]");
        }
#ifndef HYBRIDTRACER_HAS_HYBRID_RENDERER
        if (profile || !accumulation || hasBounceOption || bdpt || samplesPerFrame || sampleParallel || baseline)
            throw std::runtime_error("Profiling, accumulation and bounce controls require HYBRIDTRACER_ENABLE_HYBRID_RENDERER=ON.");
#endif
        if (smoke)
        {
            Microsoft::WRL::ComPtr<ID3D12Debug> debug;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();
        }
        const auto activeSpp = samplesPerFrame ? samplesPerFrame : (bdpt ? 1u : 4u);
        const OptixTraceOptions traceOptions = { !baseline && sampleParallel.value_or(activeSpp >= 4),
            bdpt && !baseline ? BdptProductionOptimizations : 0u };
        Application app;
        return app.Run(smoke,profile,accumulation,maxIndirectBounces,sceneFile,bdpt,samplesPerFrame,traceOptions);
    }
    catch (const std::exception &error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
