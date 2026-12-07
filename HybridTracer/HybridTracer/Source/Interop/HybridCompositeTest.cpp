#include "Renderer/HybridFramePipeline.h"
#include "Renderer/IndirectBounceOptions.h"
#include "Scene/SceneFile.h"
#include "Renderer/DX12Context.h"
#include "Optix/ShadowValidation.h"
#include "InteropCommon.h"
#include "Scene/Camera.h"
#include "Scene/Scene.h"
#include <d3d12sdklayers.h>
#include <DirectXPackedVector.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <set>
#include <type_traits>
#include <vector>
using namespace HybridInterop;
using namespace DirectX;

namespace
{
    ComPtr<ID3D12Resource> Buffer(ID3D12Device *device, size_t bytes)
    {
        D3D12_HEAP_PROPERTIES heap = {};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> resource;
        CheckHR(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&desc,
            D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&resource)),"CreateCommittedResource(readback)");
        return resource;
    }
    struct TextureReadback
    {
        ID3D12Resource *Source = nullptr;
        ComPtr<ID3D12Resource> Target;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT Footprint = {};
        UINT Rows = 0;
        UINT64 RowBytes = 0, TotalBytes = 0;
        void Initialize(ID3D12Device *device, ID3D12Resource *source)
        {
            Source = source;
            const auto desc = source->GetDesc();
            device->GetCopyableFootprints(&desc,0,1,0,&Footprint,&Rows,&RowBytes,&TotalBytes);
            Target = Buffer(device,static_cast<size_t>(TotalBytes));
        }
        void Copy(ID3D12GraphicsCommandList *list)
        {
            Transition(list,Source,D3D12_RESOURCE_STATE_RENDER_TARGET,D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION from = {}, to = {};
            from.pResource = Source;
            from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            to.pResource = Target.Get();
            to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            to.PlacedFootprint = Footprint;
            list->CopyTextureRegion(&to,0,0,0,&from,nullptr);
            Transition(list,Source,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_RENDER_TARGET);
        }
        template<class T> std::vector<T> Read()
        {
            std::vector<T> result(static_cast<size_t>(RowBytes)*Rows/sizeof(T));
            unsigned char *data = nullptr;
            const D3D12_RANGE all = {0,static_cast<size_t>(TotalBytes)}, none = {0,0};
            CheckHR(Target->Map(0,&all,reinterpret_cast<void **>(&data)),"Map(texture readback)");
            for (UINT y = 0; y < Rows; ++y)
                std::memcpy(reinterpret_cast<unsigned char *>(result.data())+y*RowBytes,
                    data+Footprint.Offset+static_cast<size_t>(y)*Footprint.Footprint.RowPitch,static_cast<size_t>(RowBytes));
            Target->Unmap(0,&none);
            return result;
        }
    };
    void SaveBMP(const std::filesystem::path &path, const std::vector<uint8_t> &rgba, UINT width, UINT height)
    {
        BITMAPFILEHEADER file = {};
        BITMAPINFOHEADER info = {};
        file.bfType = 0x4d42;
        file.bfOffBits = sizeof(file)+sizeof(info);
        file.bfSize = file.bfOffBits+width*height*4;
        info.biSize = sizeof(info);
        info.biWidth = static_cast<LONG>(width);
        info.biHeight = -static_cast<LONG>(height);
        info.biPlanes = 1;
        info.biBitCount = 32;
        info.biCompression = BI_RGB;
        std::vector<uint8_t> bgra = rgba;
        for (size_t i = 0; i < bgra.size(); i += 4) std::swap(bgra[i],bgra[i+2]);
        std::ofstream out(path,std::ios::binary);
        out.write(reinterpret_cast<const char *>(&file),sizeof(file));
        out.write(reinterpret_cast<const char *>(&info),sizeof(info));
        out.write(reinterpret_cast<const char *>(bgra.data()),bgra.size());
        if (!out) throw std::runtime_error("Cannot write renderer capture.");
    }
    void SaveLinearComparison(UINT width, UINT height, UINT spp, UINT seed,
        const std::vector<float> &depth, const std::vector<uint16_t> &direct,
        const std::vector<uint16_t> &indirect, const std::vector<uint16_t> &both)
    {
        // Little-endian header, then tightly packed top-down R32F depth and three RGBA16F images.
        std::ofstream out("CompositeLinear.bin",std::ios::binary);
        out.write("HTHDR001",8);
        const uint32_t header[] = {width,height,spp,seed};
        out.write(reinterpret_cast<const char *>(header),sizeof(header));
        const auto writeImage = [&out](const auto &image)
        {
            out.write(reinterpret_cast<const char *>(image.data()),image.size()*sizeof(image[0]));
        };
        writeImage(depth);
        writeImage(direct);
        writeImage(indirect);
        writeImage(both);
        out.close();
        if (!out) throw std::runtime_error("Cannot write CompositeLinear.bin.");
    }
    void WriteVector(std::ostream &out, const XMFLOAT3 &value)
    {
        out << '[' << value.x << ',' << value.y << ',' << value.z << ']';
    }
    void WriteSubpathVector(std::ostream &out, HybridBSDF::Vector3 value)
    {
        WriteVector(out,XMFLOAT3{value.X,value.Y,value.Z});
    }
    UINT ReadCoordinate(const wchar_t *value)
    {
        const std::wstring text = value;
        if (text.empty() || text.find_first_not_of(L"0123456789") != std::wstring::npos)
            throw std::invalid_argument("Camera subpath coordinates and sample index must be unsigned integers.");
        const auto n = std::stoull(text);
        if (n > std::numeric_limits<UINT>::max()) throw std::out_of_range("Camera subpath index is too large.");
        return static_cast<UINT>(n);
    }
    HybridBSDF::Vector3 RasterGeometricNormal(const Scene &scene, UINT materialIndex, UINT primitiveIndex)
    {
        // The raster pass issues one indexed triangle-list draw per object, in the same order as GAS.
        const auto &object = scene.GetObjects().at(materialIndex);
        const auto &indices = object.MeshData->GetIndices();
        const auto &verts = object.MeshData->GetVertices();
        const auto world = object.ObjectTransform.GetWorldMatrix();
        const auto firstIndex = size_t(primitiveIndex)*3;
        const auto position = [&](size_t corner)
        {
            return XMVector3TransformCoord(XMLoadFloat3(&verts.at(indices.at(firstIndex+corner)).Position),world);
        };
        const auto a = position(0);
        const auto normal = XMVector3Normalize(XMVector3Cross(XMVectorSubtract(position(1),a),XMVectorSubtract(position(2),a)));
        XMFLOAT3 value;
        XMStoreFloat3(&value,normal);
        return {value.x,value.y,value.z};
    }
    void WritePathPdf(std::ostream &out, const SubpathVertex &source, const SubpathVertex &target,
        float pdf, HybridBSDF::SampleMeasure measure)
    {
        using HybridBSDF::SampleMeasure;
        if (measure == SampleMeasure::Invalid)
        {
            out << "null";
            return;
        }
        const bool discrete = measure == SampleMeasure::Discrete;
        out << "{\"measure\": \"" << (discrete ? "discrete" : "solidAngle") << "\", \"pdf\": " << pdf << ", \"areaPdf\": ";
        // Convert using the unoffset surface positions and the receiver's geometric normal.
        const double x = double(target.Position.X)-source.Position.X;
        const double y = double(target.Position.Y)-source.Position.Y;
        const double z = double(target.Position.Z)-source.Position.Z;
        const double distanceSquared = x*x+y*y+z*z;
        if (!discrete && distanceSquared > 0)
        {
            const auto &n = target.GeometricNormal;
            out << pdf*std::abs(n.X*x+n.Y*y+n.Z*z)/(distanceSquared*std::sqrt(distanceSquared));
        }
        else out << "null";
        out << '}';
    }
    void WriteSubpathEdge(std::ostream &out, const SubpathVertex &a, const SubpathVertex &b, bool reverseSupported = true)
    {
        out << "{\"forward\": ";
        WritePathPdf(out,a,b,a.SamplePdf,a.Measure);
        out << ", \"reverse\": ";
        WritePathPdf(out,b,a,b.ReversePdf,reverseSupported ? b.ReverseMeasure : HybridBSDF::SampleMeasure::Invalid);
        out << '}';
    }
    void WriteSubpathVertices(std::ostream &out, const SubpathVertex *vertices, UINT count)
    {
        out << '[';
        for (UINT i = 0; i < count; ++i)
        {
            const auto &v = vertices[i];
            const bool sampled = v.Measure != HybridBSDF::SampleMeasure::Invalid;
            const bool delta = v.Measure == HybridBSDF::SampleMeasure::Discrete;
            if (i) out << ',';
            out << "\n    {\n      \"position\": "; WriteSubpathVector(out,v.Position);
            out << ",\n      \"geometricNormal\": "; WriteSubpathVector(out,v.GeometricNormal);
            out << ",\n      \"shadingNormal\": "; WriteSubpathVector(out,v.ShadingNormal);
            out << ",\n      \"directionToPrevious\": "; WriteSubpathVector(out,v.DirectionToPrevious);
            out << ",\n      \"throughput\": "; WriteSubpathVector(out,v.Throughput);
            out << ",\n      \"materialIndex\": " << v.MaterialIndex << ",\n      \"primitiveIndex\": " << v.PrimitiveIndex;
            out << ",\n      \"frontFace\": " << (v.FrontFace ? "true" : "false");
            out << ",\n      \"sampleDirection\": "; if (sampled) WriteSubpathVector(out,v.SampleDirection); else out << "null";
            out << ",\n      \"samplePdf\": "; if (sampled) out << v.SamplePdf; else out << "null";
            out << ",\n      \"pdfMeasure\": "; if (sampled) out << (delta ? "\"discrete\"" : "\"solidAngle\""); else out << "null";
            out << ",\n      \"delta\": " << (sampled ? (delta ? "true" : "false") : "null");
            out << ",\n      \"scatterEvent\": ";
            if (sampled) out << (v.Event == HybridBSDF::ScatterEvent::Transmission ? "\"transmission\"" : "\"reflection\"");
            else out << "null";
            out << "\n    }";
        }
        out << (count ? "\n  ]" : "]");
    }
    void SaveCameraSubpath(CameraSubpath &path, UINT primitiveKey, const CameraSubpathTarget &target, const Scene &scene)
    {
        if (path.VertexCount > std::size(path.Vertices) || path.SampleIndex != target.SampleIndex ||
            (path.VertexCount == 0) != (primitiveKey == 0))
            throw std::runtime_error("Raster and camera subpath capture disagree.");
        if (path.VertexCount)
        {
            auto &a = path.Vertices[0];
            a.PrimitiveIndex = primitiveKey-1;
            a.GeometricNormal = RasterGeometricNormal(scene,a.MaterialIndex,a.PrimitiveIndex);
        }
        std::ofstream out("CameraSubpath.json");
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<float>::max_digits10);
        out << "{\n  \"pixel\": [" << target.X << ", " << target.Y << "],\n  \"sampleIndex\": " << path.SampleIndex
            << ",\n  \"seed\": " << path.Seed << ",\n  \"maxBounces\": " << path.MaxBounces
            << ",\n  \"vertexCount\": " << path.VertexCount << ",\n  \"vertices\": ";
        WriteSubpathVertices(out,path.Vertices,path.VertexCount);
        out << ",\n  \"edgeAB\": ";
        if (path.VertexCount > 1) WriteSubpathEdge(out,path.Vertices[0],path.Vertices[1]);
        else out << "null";
        out << ",\n  \"edges\": [";
        for (UINT i = 1; i < path.VertexCount; ++i)
        {
            if (i > 1) out << ',';
            out << "\n    ";
            WriteSubpathEdge(out,path.Vertices[i-1],path.Vertices[i]);
        }
        out << (path.VertexCount > 1 ? "\n  ]\n}\n" : "]\n}\n");
        out.close();
        if (!out) throw std::runtime_error("Cannot write CameraSubpath.json.");
    }
    void SaveLightSubpath(const LightSubpath &path, const CameraSubpathTarget &target, UINT seed)
    {
        if (path.SurfaceCount > std::size(path.Surfaces) || path.ScatterCount > LightSubpathMaxScatters)
            throw std::runtime_error("Invalid light subpath capture.");
        std::ofstream out("LightSubpath.json");
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<float>::max_digits10);
        const auto &emitter = path.Emitter;
        const bool rectangle = emitter.Kind == TraceLightKind::Rectangle;
        out << "{\n  \"pixel\": [" << target.X << ", " << target.Y << "],\n  \"sampleIndex\": " << target.SampleIndex
            << ",\n  \"seed\": " << seed << ",\n  \"maxSurfaceScatters\": " << LightSubpathMaxScatters
            << ",\n  \"surfaceScatters\": " << path.ScatterCount << ",\n  \"surfaceVertexCount\": " << path.SurfaceCount << ",\n  \"emitter\": ";
        if (emitter.SelectionPdf > 0)
        {
            out << "{\n    \"lightIndex\": " << emitter.LightIndex << ",\n    \"kind\": \"" << (rectangle ? "rectangle" : "point")
                << "\",\n    \"position\": "; WriteSubpathVector(out,emitter.Position);
            out << ",\n    \"geometricNormal\": "; if (rectangle) WriteSubpathVector(out,emitter.Normal); else out << "null";
            out << ",\n    \"sampleDirection\": "; WriteSubpathVector(out,emitter.Direction);
            out << ",\n    \"throughput\": "; WriteSubpathVector(out,emitter.Throughput);
            out << ",\n    \"selectionPdf\": " << emitter.SelectionPdf << ",\n    \"positionPdf\": " << emitter.PositionPdf
                << ",\n    \"positionMeasure\": \"" << (rectangle ? "area" : "discrete")
                << "\",\n    \"directionPdf\": " << emitter.DirectionPdf << "\n  }";
        }
        else out << "null";
        out << ",\n  \"surfaceVertices\": ";
        WriteSubpathVertices(out,path.Surfaces,path.SurfaceCount);
        out << ",\n  \"edges\": [";
        if (path.SurfaceCount)
        {
            SubpathVertex source = {};
            source.Position = emitter.Position;
            source.GeometricNormal = emitter.Normal;
            source.SamplePdf = emitter.DirectionPdf;
            source.Measure = HybridBSDF::SampleMeasure::SolidAngle;
            out << "\n    ";
            WriteSubpathEdge(out,source,path.Surfaces[0],rectangle);
            for (UINT i = 1; i < path.SurfaceCount; ++i)
            {
                out << ",\n    ";
                WriteSubpathEdge(out,path.Surfaces[i-1],path.Surfaces[i]);
            }
        }
        out << (path.SurfaceCount ? "\n  ]\n}\n" : "]\n}\n");
        out.close();
        if (!out) throw std::runtime_error("Cannot write LightSubpath.json.");
    }
    void SaveBdptConnections(const BdptConnectionSet &result, const CameraSubpathTarget &target, UINT seed)
    {
        if (result.Count > std::size(result.Connections)) throw std::runtime_error("Invalid BDPT connection capture.");
        std::ofstream out("BdptConnections.json");
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << "{\n  \"pixel\": [" << target.X << ", " << target.Y << "],\n  \"sampleIndex\": " << target.SampleIndex
            << ",\n  \"seed\": " << seed << ",\n  \"misHeuristic\": \"balance\",\n  \"sum\": ";
        WriteSubpathVector(out,result.Sum);
        out << ",\n  \"connections\": [";
        for (UINT i = 0; i < result.Count; ++i)
        {
            const auto &c = result.Connections[i];
            const char *status = c.State == BdptConnectionState::Visible ? "visible" :
                c.State == BdptConnectionState::Occluded ? "occluded" : "infeasible";
            if (i) out << ',';
            out << "\n    {\"s\": " << c.S << ", \"t\": " << c.T << ", \"status\": \"" << status
                << "\", \"misWeight\": " << c.MisWeight << ", \"strategyPdfsByS\": [";
            for (UINT s = 0; s < std::size(c.StrategyPdfs); ++s)
            {
                if (s) out << ',';
                out << c.StrategyPdfs[s];
            }
            out << "], \"unweighted\": "; WriteSubpathVector(out,c.Unweighted);
            out << ", \"weighted\": "; WriteSubpathVector(out,c.Weighted);
            out << '}';
        }
        out << (result.Count ? "\n  ]\n}\n" : "]\n}\n");
        out.close();
        if (!out) throw std::runtime_error("Cannot write BdptConnections.json.");
    }
    void WriteMatrix(std::ostream &out, FXMMATRIX value)
    {
        XMFLOAT4X4 matrix;
        XMStoreFloat4x4(&matrix,value);
        out << '[';
        for (UINT row = 0; row < 4; ++row)
            for (UINT column = 0; column < 4; ++column)
            {
                if (row != 0 || column != 0) out << ',';
                out << matrix.m[row][column];
            }
        out << ']';
    }
    void WriteLight(std::ostream &out, const SceneLight &light)
    {
        std::visit([&](const auto &source)
        {
            using Type = std::decay_t<decltype(source)>;
            float strength;
            if constexpr (std::is_same_v<Type,DirectionalLight>)
            {
                out << "{\"type\":\"directional\",\"direction_to_light\":";
                WriteVector(out,source.Direction);
                out << ",\"irradiance\":";
                strength = source.Intensity;
            }
            else if constexpr (std::is_same_v<Type,PointLight>)
            {
                out << "{\"type\":\"point\",\"position\":";
                WriteVector(out,source.Position);
                out << ",\"intensity\":";
                strength = source.Intensity;
            }
            else
            {
                out << "{\"type\":\"rectangle\",\"center\":";
                WriteVector(out,source.Center);
                out << ",\"half_u\":";
                WriteVector(out,source.HalfU);
                out << ",\"half_v\":";
                WriteVector(out,source.HalfV);
                out << ",\"radiance\":";
                strength = source.Radiance;
            }
            const auto &color = source.Color;
            WriteVector(out,{color.x*strength,color.y*strength,color.z*strength});
            out << '}';
        },light);
    }
    void SaveComparisonScene(UINT width, UINT height, UINT spp, UINT seed, UINT maxIndirectBounces,
        const Scene &scene, const Camera &camera, const DirectionalLight &light,
        const std::vector<float> &depth, const std::vector<uint8_t> &albedo, bool accumulated, bool bdpt)
    {
        std::ofstream out("CompositeScene.json");
        out << std::setprecision(std::numeric_limits<float>::max_digits10)
            << "{\n  \"width\":" << width << ", \"height\":" << height
            << ", \"spp\":" << spp << ", \"seed\":" << seed;
        // The original scene format implied one indirect bounce.
        if (maxIndirectBounces != DefaultIndirectBounces)
            out << ", \"max_indirect_bounces\":" << maxIndirectBounces;
        if (bdpt) out << ", \"integrator\":\"bdpt\", \"light_max_scatters\":" << LightSubpathMaxScatters;
        out << ",\n  \"inverse_view_projection\":";
        WriteMatrix(out,XMMatrixInverse(nullptr,camera.GetView()*camera.GetProjection()));
        out << ",\n  \"direction_to_light\":";
        WriteVector(out,light.Direction);
        out << ",\n  \"irradiance\":";
        WriteVector(out,{light.Color.x*light.Intensity,light.Color.y*light.Intensity,light.Color.z*light.Intensity});
        if (!scene.GetAdditionalLights().empty())
        {
            out << ",\n  \"frame_accumulation\":" << (accumulated ? "true" : "false") << ",\n  \"lights\":[";
            bool separate = light.Intensity > 0;
            if (separate) WriteLight(out,light);
            for (const auto &extra : scene.GetAdditionalLights())
            {
                if (separate) out << ',';
                WriteLight(out,extra);
                separate = true;
            }
            out << ']';
        }
        std::set<std::array<uint8_t,3>> visibleAlbedos;
        for (size_t pixel = 0; pixel < depth.size(); ++pixel)
            if (depth[pixel] < 1.0f)
                visibleAlbedos.insert({albedo[pixel*4],albedo[pixel*4+1],albedo[pixel*4+2]});
        out << ",\n  \"gbuffer_albedos_rgb8\":[";
        bool firstAlbedo = true;
        for (const auto &rgb : visibleAlbedos)
        {
            if (!firstAlbedo) out << ',';
            firstAlbedo = false;
            out << '[' << unsigned(rgb[0]) << ',' << unsigned(rgb[1]) << ',' << unsigned(rgb[2]) << ']';
        }
        out << ']';
        out << ",\n  \"objects\":[";
        bool first = true;
        for (const auto &object : scene.GetObjects())
        {
            if (!first) out << ',';
            first = false;
            out << "\n    {\"world\":";
            WriteMatrix(out,object.ObjectTransform.GetWorldMatrix());
            out << ", \"reflectance\":";
            WriteVector(out,object.MaterialData->Albedo);
            if (object.MaterialData->BsdfModel == HybridBSDF::Model::Mirror) out << ", \"bsdf\":\"mirror\"";
            if (object.MaterialData->BsdfModel == HybridBSDF::Model::Dielectric)
                out << ", \"bsdf\":\"dielectric\", \"int_ior\":" << object.MaterialData->Ior.Interior
                    << ", \"ext_ior\":" << object.MaterialData->Ior.Exterior;
            if (object.MaterialData->BsdfModel == HybridBSDF::Model::RoughConductor)
            {
                const auto &metal = object.MaterialData->Conductor;
                out << ", \"bsdf\":\"roughconductor\", \"distribution\":\"beckmann\", \"alpha\":" << metal.Alpha
                    << ", \"eta\":";
                WriteVector(out,{metal.Eta.X,metal.Eta.Y,metal.Eta.Z});
                out << ", \"k\":";
                WriteVector(out,{metal.K.X,metal.K.Y,metal.K.Z});
            }
            if (object.MaterialData->TwoSided) out << ", \"two_sided\":true";
            if (object.MaterialData->EmitterLight) out << ", \"emitter_light\":" << object.MaterialData->EmitterLight;
            const auto &vertices = object.MeshData->GetVertices();
            const auto writeAttribute = [&](const char *name, XMFLOAT3 Vertex::*attribute)
            {
                out << ", \"" << name << "\":[";
                for (size_t i = 0; i < vertices.size(); ++i)
                {
                    if (i) out << ',';
                    WriteVector(out,vertices[i].*attribute);
                }
                out << ']';
            };
            writeAttribute("positions",&Vertex::Position);
            writeAttribute("normals",&Vertex::Normal);
            out << ", \"indices\":[";
            const auto &indices = object.MeshData->GetIndices();
            for (size_t i = 0; i < indices.size(); ++i)
            {
                if (i) out << ',';
                out << indices[i];
            }
            out << "]}";
        }
        out << "\n  ]\n}\n";
        out.close();
        if (!out) throw std::runtime_error("Cannot write CompositeScene.json.");
    }
    double SRGB(double x) { return x <= 0.0031308 ? 12.92*x : 1.055*std::pow(x,1.0/2.4)-0.055; }
    void ValidateObjectKeys(const std::vector<SurfaceInput> &surfaces, const Scene &scene)
    {
        const auto &objects = scene.GetObjects();
        for (const auto &surface : surfaces)
        {
            if (surface.Position.Valid == 0)
            {
                if (surface.ObjectKey != 0) throw std::runtime_error("Background surface has an object key.");
                continue;
            }
            const auto id = SurfaceObjectId(surface.ObjectKey);
            if (!id || id > objects.size()) throw std::runtime_error("Raster object key is out of range.");
            const auto &albedo = objects[id-1].MaterialData->Albedo;
            constexpr float tolerance = 0.5f/255.0f + 0.00001f;
            if (std::abs(surface.AlbedoR-albedo.x) > tolerance ||
                std::abs(surface.AlbedoG-albedo.y) > tolerance || std::abs(surface.AlbedoB-albedo.z) > tolerance)
                throw std::runtime_error("Raster object key selects a different material than the G-buffer albedo.");
        }
    }

    void ValidateColor(const std::vector<uint8_t> &albedo, const std::vector<uint16_t> &normal,
        const std::vector<float> &depth, const std::vector<uint16_t> &hdr, const std::vector<uint8_t> &display,
        const std::vector<ShadowResult> &shadow, const std::vector<IndirectLighting> &lighting, HybridView view,
        float exposure, UINT width, UINT height, UINT frame, UINT maxIndirectBounces, bool checkFixture)
    {
        double maxHDR = 0, maxHDRError = 0;
        int maxByteError = 0;
        size_t darkened = 0, lowSRGB = 0, indirectLit = 0, directLit = 0;
        const auto pixels = depth.size();
        const bool mixedLighting = lighting.size() == pixels*MixedLightingPlanes;
        for (size_t i = 0; i < depth.size(); ++i)
        {
            const bool background = depth[i] >= 1;
            const double rawN[] = {PackedVector::XMConvertHalfToFloat(normal[i*4]),
                PackedVector::XMConvertHalfToFloat(normal[i*4+1]),PackedVector::XMConvertHalfToFloat(normal[i*4+2])};
            const double bg[] = {0.08,0.12,0.18};
            const auto &bounce = lighting[i];
            if (bounce.Valid != (background ? 0u : 1u) || !std::isfinite(bounce.R) || !std::isfinite(bounce.G) ||
                !std::isfinite(bounce.B) || bounce.R < 0 || bounce.G < 0 || bounce.B < 0 ||
                (background && (bounce.R != 0 || bounce.G != 0 || bounce.B != 0)))
                throw std::runtime_error("Invalid indirect radiance/background contract.");
            if (bounce.R+bounce.G+bounce.B > 0) ++indirectLit;
            const float gi[] = {bounce.R,bounce.G,bounce.B};
            const auto &open = lighting[i+UnshadowedDirectPlane*pixels];
            const float visibility = shadow[i].Visibility;
            const auto visible = mixedLighting ? lighting[i+ShadowedDirectPlane*pixels] :
                IndirectLighting{open.R*visibility,open.G*visibility,open.B*visibility,open.Valid};
            const double openRGB[] = {open.R,open.G,open.B}, visibleRGB[] = {visible.R,visible.G,visible.B};
            const double openSum = openRGB[0]+openRGB[1]+openRGB[2];
            const double visibleSum = visibleRGB[0]+visibleRGB[1]+visibleRGB[2];
            if (visible.Valid != bounce.Valid || open.Valid != bounce.Valid || (background && openSum != 0))
                throw std::runtime_error("Direct light did not preserve background validity.");
            if (visibleSum < openSum) ++darkened;
            if (visibleSum > 0) ++directLit;
            const double visibilityView = mixedLighting ? (openSum > 0 ? visibleSum/openSum : 0) : visibility;
            for (size_t c = 0; c < 3; ++c)
            {
                if (!std::isfinite(openRGB[c]) || !std::isfinite(visibleRGB[c]) ||
                    visibleRGB[c] < 0 || visibleRGB[c] > openRGB[c])
                    throw std::runtime_error("Invalid direct radiance or shadow coverage.");
                const double direct = view == HybridView::Unshadowed ? openRGB[c] : visibleRGB[c];
                double expectedHDR = background ? (view == HybridView::Indirect ? 0 : bg[c]) :
                    view == HybridView::Shadow ? visibilityView : view == HybridView::Direct ? direct :
                    view == HybridView::Indirect ? gi[c] : direct+gi[c];
                const double actualHDR = PackedVector::XMConvertHalfToFloat(hdr[i*4+c]);
                const double error = std::abs(expectedHDR-actualHDR);
                maxHDRError = std::max(maxHDRError,error);
                maxHDR = std::max(maxHDR,actualHDR);
                if (!std::isfinite(actualHDR) || error > 0.002*std::max(1.0,expectedHDR))
                    throw std::runtime_error("Composite HDR differs from CPU compositing at frame " + std::to_string(frame)+" pixel "+std::to_string(i));
                double expectedDisplay = 0;
                if (view >= HybridView::Albedo && view <= HybridView::Depth)
                {
                    if (background) expectedDisplay = bg[c];
                    else if (view == HybridView::Albedo) expectedDisplay = double(albedo[i*4+c])/255;
                    else if (view == HybridView::Normal) expectedDisplay = rawN[c]*0.5+0.5;
                    else expectedDisplay = std::clamp((1-double(depth[i]))*20,0.0,1.0);
                }
                else if (view == HybridView::Shadow) expectedDisplay = actualHDR;
                else
                {
                    const double exposed = actualHDR*exposure;
                    const double mapped = exposed/(1+exposed);
                    if (mapped <= 0.0031308) ++lowSRGB;
                    expectedDisplay = SRGB(mapped);
                }
                const int expectedByte = static_cast<int>(std::lround(std::clamp(expectedDisplay,0.0,1.0)*255));
                const int byteError = std::abs(int(display[i*4+c])-expectedByte);
                maxByteError = std::max(maxByteError,byteError);
                if (byteError > 1) throw std::runtime_error("Display color/gamma differs from CPU reference at frame "+std::to_string(frame)+" pixel "+std::to_string(i));
            }
            if (hdr[i*4+3] != 0x3c00 || display[i*4+3] != 255) throw std::runtime_error("Output alpha must be 1.");
        }
        if (checkFixture)
        {
            if ((indirectLit != 0) != (maxIndirectBounces != 0))
                throw std::runtime_error("Indirect illumination disagrees with the enabled bounce limit.");
            if (!directLit) throw std::runtime_error("The scene received no direct light.");
            if (!darkened) throw std::runtime_error("Fixture has no directly lit surface that should be darkened by a shadow.");
            if (frame == 6 && maxHDR <= 1) throw std::runtime_error("Bright fixture did not exercise HDR values above 1.");
            if (frame == 7 && lowSRGB == 0) throw std::runtime_error("Dim fixture did not exercise linear sRGB segment.");
        }
        std::cout << "PASS: Composite/display frame " << frame << " view=" << static_cast<UINT>(view)
            << ": ALL " << static_cast<size_t>(width)*height << " pixels; max HDR=" << maxHDR
            << ", HDR error=" << maxHDRError << ", display error=" << maxByteError
            << " byte; nonzero-indirect pixels=" << indirectLit << "; shadow-darkened candidates=" << darkened << ", low-sRGB channels=" << lowSRGB << ".\n";
    }
    void CheckMessages(ID3D12Device *device)
    {
        ComPtr<ID3D12InfoQueue> messages;
        CheckHR(device->QueryInterface(IID_PPV_ARGS(&messages)),"QueryInterface(info queue)");
        for (UINT64 i = 0; i < messages->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i)
        {
            SIZE_T bytes = 0;
            CheckHR(messages->GetMessage(i,nullptr,&bytes),"GetMessage(size)");
            std::vector<unsigned char> data(bytes);
            auto *message = reinterpret_cast<D3D12_MESSAGE *>(data.data());
            CheckHR(messages->GetMessage(i,message,&bytes),"GetMessage");
            if (message->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) throw std::runtime_error(message->pDescription);
        }
    }
    struct RenderSeries
    {
        UINT Frames = 1, Spp = 1, Seed = 12345, Warmup = 2;
        bool Enabled = false, Bdpt = false;
    };

    void Run(bool fullResolution, bool captures, bool profile, bool linearComparison, UINT maxIndirectBounces,
        const std::filesystem::path &sceneFile, const std::optional<CameraSubpathTarget> &cameraSubpath, const RenderSeries &series)
    {
        DX12Context dx;
        dx.InitializeHeadless();
        auto *device = dx.GetDevice();
        auto *queue = dx.GetCommandQueue();
        Scene scene;
        std::optional<SceneCamera> sceneCamera;
        if (sceneFile.empty()) scene.Initialize(device);
        else
        {
            const auto description = ReadSceneFile(sceneFile);
            description.Apply(scene,device);
            sceneCamera = description.Camera;
        }
        const UINT width = sceneCamera ? sceneCamera->Width : fullResolution ? 1280 : 321;
        const UINT height = sceneCamera ? sceneCamera->Height : fullResolution ? 720 : 181;
        const UINT spp = series.Enabled ? series.Spp : captures || linearComparison ? 32u : 4u;
        if (cameraSubpath && (cameraSubpath->X >= width || cameraSubpath->Y >= height || cameraSubpath->SampleIndex >= spp))
            throw std::invalid_argument("Selected camera subpath is outside the image or sample range.");
        const bool additional = !scene.GetAdditionalLights().empty();
        HybridFramePipeline pipeline;
        pipeline.Initialize(device,queue,DXGI_FORMAT_R8G8B8A8_UNORM,width,height,2,scene,profile || series.Enabled,
            series.Enabled ? series.Frames > 1 : additional && !linearComparison,cameraSubpath,series.Bdpt);
        std::optional<FrameTimingLog> seriesLog;
        if (series.Enabled) seriesLog.emplace("RenderFrames.csv");
        D3D12_HEAP_PROPERTIES heap = {};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE clear = {};
        clear.Format = desc.Format;
        clear.Color[0] = 0.08f;
        clear.Color[1] = 0.12f;
        clear.Color[2] = 0.18f;
        clear.Color[3] = 1.0f;
        ComPtr<ID3D12Resource> output;
        CheckHR(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&desc,D3D12_RESOURCE_STATE_RENDER_TARGET,
            &clear,IID_PPV_ARGS(&output)),"CreateCommittedResource(output)");
        D3D12_DESCRIPTOR_HEAP_DESC rtvDesc = {};
        rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        rtvDesc.NumDescriptors = 1;
        ComPtr<ID3D12DescriptorHeap> rtvHeap;
        CheckHR(device->CreateDescriptorHeap(&rtvDesc,IID_PPV_ARGS(&rtvHeap)),"CreateDescriptorHeap(output)");
        const auto rtv = rtvHeap->GetCPUDescriptorHandleForHeapStart();
        device->CreateRenderTargetView(output.Get(),nullptr,rtv);
        std::array<ComPtr<ID3D12CommandAllocator>,2> allocators;
        std::array<ComPtr<ID3D12GraphicsCommandList>,2> lists;
        for (size_t i = 0; i < lists.size(); ++i)
        {
            CheckHR(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&allocators[i])),"CreateCommandAllocator");
            CheckHR(device->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,allocators[i].Get(),nullptr,IID_PPV_ARGS(&lists[i])),"CreateCommandList");
            CheckHR(lists[i]->Close(),"Close(initial)");
        }
        std::array<TextureReadback,5> readbacks;
        ID3D12Resource *textures[] = {pipeline.GetAlbedo(),pipeline.GetNormal(),pipeline.GetDepth(),pipeline.GetHDR(),output.Get()};
        for (size_t i = 0; i < readbacks.size(); ++i) readbacks[i].Initialize(device,textures[i]);
        TextureReadback primitiveReadback;
        if (cameraSubpath) primitiveReadback.Initialize(device,pipeline.GetRasterPrimitiveKeys());
        const size_t pixels = static_cast<size_t>(width)*height;
        const size_t shadowBytes = pixels*sizeof(ShadowResult);
        auto shadowReadback = Buffer(device,shadowBytes);
        const size_t lightingRecords = pixels*(additional ? MixedLightingPlanes : DirectionalLightingPlanes);
        const size_t indirectBytes = lightingRecords*sizeof(IndirectLighting);
        auto indirectReadback = Buffer(device,indirectBytes);
        std::vector<IndirectLighting> cudaIndirect(lightingRecords), dxIndirect(lightingRecords);
        std::vector<ShadowResult> cudaShadow(pixels), dxShadow(pixels);
        std::vector<SurfaceInput> surfaces(pixels);
        std::vector<uint8_t> firstLit, firstUnshadowed;
        Camera camera;
        const HybridView views[] = {HybridView::Lit,HybridView::Unshadowed,HybridView::Shadow,HybridView::Albedo,
            HybridView::Normal,HybridView::Depth,HybridView::Lit,HybridView::Lit,HybridView::Direct,HybridView::Indirect};
        const UINT seed = series.Enabled ? series.Seed : 12345;
        const bool captureAndDebugViews = !linearComparison || captures;
        const bool checkFixture = captureAndDebugViews && !sceneCamera;
        const UINT frameCount = series.Enabled ? series.Frames+series.Warmup : static_cast<UINT>(std::size(views));
        for (UINT frame = series.Enabled || captureAndDebugViews ? 0 : frameCount-1; frame < frameCount; ++frame)
        {
            const bool alternate = !series.Enabled && !sceneCamera && frame >= 3 && frame <= 7 && frame%2;
            const auto view = series.Enabled ? HybridView::Indirect : views[frame];
            const bool finalFrame = frame+1 == frameCount;
            const bool warmup = series.Enabled && frame < series.Warmup;
            const UINT measuredFrame = series.Enabled && !warmup ? frame-series.Warmup : 0;
            if (series.Enabled && series.Warmup && frame == series.Warmup) pipeline.ResetAccumulation();
            if (sceneCamera) sceneCamera->Apply(camera,width,height);
            else
            {
                camera.SetLens(XM_PIDIV4,float(width)/height,alternate ? 0.25f : 0.1f,alternate ? 40.0f : 100.0f);
                camera.LookAt({alternate ? 0.45f : -0.45f,2.6f,-7.0f},{0,0,0.5f},{0,1,0});
            }
            auto light = scene.GetDirectionalLight();
            if (alternate) light.Direction = {0.7f,1.0f,0.2f};
            if (!series.Enabled && !sceneCamera && frame == 6) { light.Intensity = 4*XM_PI; light.Color = {1.2f,0.5f,0.3f}; }
            if (!series.Enabled && !sceneCamera && frame == 7) { light.Intensity = 0.001f; }
            const float exposure = series.Enabled || sceneCamera ? 1.0f : frame == 6 ? 0.35f : frame == 7 ? 2.0f : 1.0f;
            for (size_t i = 0; i < lists.size(); ++i)
            {
                CheckHR(allocators[i]->Reset(),"Reset(allocator)");
                CheckHR(lists[i]->Reset(allocators[i].Get(),nullptr),"Reset(list)");
            }
            pipeline.RecordRaster(lists[0].Get(),rtv,frame%2,camera,scene);
            CheckHR(lists[0]->Close(),"Close(raster)");
            ID3D12CommandList *raster[] = {lists[0].Get()};
            queue->ExecuteCommandLists(1,raster);
            pipeline.EnqueueTrace(camera,light,spp,warmup ? frame+1 : seed+measuredFrame,maxIndirectBounces);
            pipeline.RecordComposite(lists[1].Get(),rtv,view,exposure);
            if (!series.Enabled || finalFrame)
            {
                lists[1]->OMSetRenderTargets(0,nullptr,FALSE,nullptr);
                for (auto &readback : readbacks) readback.Copy(lists[1].Get());
                if (cameraSubpath && finalFrame) primitiveReadback.Copy(lists[1].Get());
                Transition(lists[1].Get(),pipeline.GetSharedShadow(),D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_COPY_SOURCE);
                lists[1]->CopyBufferRegion(shadowReadback.Get(),0,pipeline.GetSharedShadow(),0,shadowBytes);
                Transition(lists[1].Get(),pipeline.GetSharedShadow(),D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_COMMON);
                Transition(lists[1].Get(),pipeline.GetSharedIndirect(),D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_COPY_SOURCE);
                lists[1]->CopyBufferRegion(indirectReadback.Get(),0,pipeline.GetSharedIndirect(),0,indirectBytes);
                Transition(lists[1].Get(),pipeline.GetSharedIndirect(),D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_COMMON);
            }
            CheckHR(lists[1]->Close(),"Close(composite/readback)");
            ID3D12CommandList *compose[] = {lists[1].Get()};
            queue->ExecuteCommandLists(1,compose);
            pipeline.WaitForIdle();
            if (profile || series.Enabled)
            {
                pipeline.CollectTimings();
                const auto timing=pipeline.TakeCompletedTiming();
                if (!timing || timing->Frame!=UINT64(frame)+1 || timing->Spp!=spp ||
                    timing->View!=static_cast<UINT>(view) || timing->Width!=width || timing->Height!=height)
                    throw std::runtime_error("Missing/stale profiling frame or wrong metadata.");
                const auto &r=*timing;
                if (r.At(FrameMetric::Raster)<=0 || r.At(FrameMetric::OptixTrace)<=0 || r.At(FrameMetric::GpuSpan)<=0 ||
                    std::abs(r.At(FrameMetric::SurfaceInput)-r.At(FrameMetric::SurfaceCopies)-r.At(FrameMetric::SurfaceKernels))>0.00001 ||
                    r.At(FrameMetric::GpuSpan)+1e-8 < r.At(FrameMetric::Raster)+r.At(FrameMetric::Composite)+r.At(FrameMetric::ToneMap)+r.At(FrameMetric::DebugView))
                    throw std::runtime_error("GPU timestamp durations/partitions are inconsistent.");
                if (seriesLog && !warmup)
                {
                    if (series.Frames > 1 && r.HistorySamples != UINT64(measuredFrame+1)*spp)
                        throw std::runtime_error("Series accumulation did not preserve all rendered samples.");
                    seriesLog->Add(r);
                }
                else if (profile) std::cout<<"PASS: timing frame "<<r.Frame<<": GPU span="<<r.At(FrameMetric::GpuSpan)
                    <<" ms, trace="<<r.At(FrameMetric::OptixTrace)<<" ms; timestamps and metadata valid.\n";
            }
            if (series.Enabled && !finalFrame) continue;
            CheckCuda(cuCtxSetCurrent(pipeline.GetCudaContext()),"cuCtxSetCurrent(validation)");
            CheckCuda(cuMemcpyDtoH(cudaShadow.data(),pipeline.GetDeviceShadow(),shadowBytes),"cuMemcpyDtoH(shadow diagnostic)");
            CheckCuda(cuMemcpyDtoH(surfaces.data(),pipeline.GetDeviceSurfaces(),pixels*sizeof(SurfaceInput)),"cuMemcpyDtoH(surface diagnostic)");
            ValidateObjectKeys(surfaces,scene);
            const D3D12_RANGE range = {0,shadowBytes}, none = {0,0};
            void *mapped = nullptr;
            CheckHR(shadowReadback->Map(0,&range,&mapped),"Map(shared shadow readback)");
            std::memcpy(dxShadow.data(),mapped,shadowBytes);
            shadowReadback->Unmap(0,&none);
            if (std::memcmp(dxShadow.data(),cudaShadow.data(),shadowBytes) != 0)
                throw std::runtime_error("CUDA->DX12 shadow bytes differ.");
            CheckCuda(cuMemcpyDtoH(cudaIndirect.data(),pipeline.GetDeviceIndirect(),indirectBytes),"cuMemcpyDtoH(indirect diagnostic)");
            const D3D12_RANGE indirectRange = {0,indirectBytes};
            CheckHR(indirectReadback->Map(0,&indirectRange,&mapped),"Map(shared indirect readback)");
            std::memcpy(dxIndirect.data(),mapped,indirectBytes);
            indirectReadback->Unmap(0,&none);
            if (std::memcmp(dxIndirect.data(),cudaIndirect.data(),indirectBytes) != 0)
                throw std::runtime_error("CUDA->DX12 indirect bytes differ.");
            const bool hasDirectionalIrradiance = light.Color.x*light.Intensity > 0 ||
                light.Color.y*light.Intensity > 0 || light.Color.z*light.Intensity > 0;
            if (scene.GetAdditionalLights().empty() || hasDirectionalIrradiance)
            {
                ValidateShadowResults(dxShadow.data(),surfaces.data(),scene,pipeline.GetShadowSettings(),
                    width,height,frame,nullptr,!sceneCamera);
            }
            else
            {
                for (size_t pixel = 0; pixel < surfaces.size(); ++pixel)
                {
                    const unsigned int valid = surfaces[pixel].Position.Valid == 1.0f ? 1u : 0u;
                    const auto &shadow = dxShadow[pixel];
                    if (shadow.Valid != valid || shadow.Visibility != static_cast<float>(valid) ||
                        shadow.Blocker != 0 || shadow.HitDistance != 0.0f)
                        throw std::runtime_error("Unused directional shadow must report neutral visibility.");
                }
            }
            const auto albedo = readbacks[0].Read<uint8_t>();
            const auto normal = readbacks[1].Read<uint16_t>();
            const auto depth = readbacks[2].Read<float>();
            const auto hdr = readbacks[3].Read<uint16_t>();
            const auto display = readbacks[4].Read<uint8_t>();
            ValidateColor(albedo,normal,depth,hdr,display,dxShadow,dxIndirect,
                view,exposure,width,height,frame,maxIndirectBounces,checkFixture);
            if (frame == 0) firstLit = display;
            if (frame == 1) firstUnshadowed = display;
            if (captures && (frame < 3 || frame >= 8))
            {
                const wchar_t *names[] = {L"HybridGI.bmp",L"HybridUnshadowed.bmp",L"HybridVisibility.bmp",L"HybridDirect.bmp",L"HybridIndirect.bmp"};
                SaveBMP(std::filesystem::current_path()/names[frame < 3 ? frame : frame-5],display,width,height);
            }
            if (linearComparison && finalFrame)
            {
                if (cameraSubpath)
                {
                    CameraSubpath path = {};
                    CheckCuda(cuMemcpyDtoH(&path,pipeline.GetDeviceCameraSubpath(),sizeof(path)),"cuMemcpyDtoH(camera subpath)");
                    const auto pixel = size_t(cameraSubpath->Y)*width + cameraSubpath->X;
                    SaveCameraSubpath(path,primitiveReadback.Read<UINT>().at(pixel),*cameraSubpath,scene);
                    LightSubpath light = {};
                    CheckCuda(cuMemcpyDtoH(&light,pipeline.GetDeviceLightSubpath(),sizeof(light)),"cuMemcpyDtoH(light subpath)");
                    SaveLightSubpath(light,*cameraSubpath,path.Seed);
                    SaveBdptConnections(pipeline.ReadBdptConnections(path.Vertices[0].GeometricNormal),*cameraSubpath,path.Seed);
                    std::cout << "Saved CameraSubpath.json, LightSubpath.json and BdptConnections.json for the selected pixel and sample.\n";
                }
                // The final frame is Indirect. Reuse its raster and OptiX outputs for both draws.
                const auto captureView = [&](HybridView view)
                {
                    CheckHR(allocators[1]->Reset(),"Reset(linear capture allocator)");
                    auto *list = lists[1].Get();
                    CheckHR(list->Reset(allocators[1].Get(),nullptr),"Reset(linear capture list)");
                    pipeline.RecordComposite(list,rtv,view,exposure,true);
                    list->OMSetRenderTargets(0,nullptr,FALSE,nullptr);
                    readbacks[3].Copy(list);
                    CheckHR(list->Close(),"Close(linear capture)");
                    ID3D12CommandList *commands[] = {list};
                    queue->ExecuteCommandLists(1,commands);
                    pipeline.WaitForIdle();
                    return readbacks[3].Read<uint16_t>();
                };
                const auto direct = captureView(HybridView::Direct);
                const auto both = captureView(HybridView::Lit);
                CheckMessages(device);
                const UINT totalSpp = series.Enabled ? series.Frames*spp : spp;
                SaveLinearComparison(width,height,totalSpp,seed,depth,direct,hdr,both);
                SaveComparisonScene(width,height,totalSpp,seed,maxIndirectBounces,scene,camera,pipeline.GetFrameLight(),depth,albedo,
                    series.Enabled && series.Frames > 1,series.Bdpt);
                std::cout << "Saved CompositeLinear.bin and CompositeScene.json for the same frame.\n";
            }
        }
        if (!checkFixture)
        {
            pipeline.ValidateGAS(scene);
            CheckMessages(device);
            return;
        }
        size_t changed = 0;
        for (size_t i = 0; i < firstLit.size(); i += 4)
        {
            bool darker = false;
            for (size_t c = 0; c < 3; ++c)
            {
                if (firstLit[i+c] > firstUnshadowed[i+c]) throw std::runtime_error("Applying visibility brightened a pixel.");
                darker = darker || firstLit[i+c] < firstUnshadowed[i+c];
            }
            if (darker) ++changed;
        }
        if (!changed) throw std::runtime_error("Shadowed/unshadowed displays are identical.");
        pipeline.ValidateGAS(scene);
        CheckMessages(device);
        std::cout << "PASS: " << changed << " pixels darkened versus identical-camera unshadowed capture; "
            << "CUDA->DX12 shadow + indirect bytes exact, HDR/composite/display and all eight views checked; D3D12 validation clean.\n";
    }
}

int wmain(int argc, wchar_t **argv)
{
    try
    {
        bool full = false, captures = false, profile = false, linearComparison = false;
        RenderSeries series;
        UINT maxIndirectBounces = DefaultIndirectBounces;
        std::optional<CameraSubpathTarget> cameraSubpath;
        std::filesystem::path sceneFile;
        for (int i = 1; i < argc; ++i)
        {
            const std::wstring argument = argv[i];
            if (argument == L"--full-resolution") full = true;
            else if (argument == L"--captures") captures = true;
            else if (argument == L"--profile") profile = true;
            else if (argument == L"--linear-comparison") linearComparison = true;
            else if (argument == L"--bdpt") series.Enabled = series.Bdpt = true;
            else if (argument == L"--frames" || argument == L"--spp" || argument == L"--seed" || argument == L"--warmup")
            {
                if (++i >= argc) throw std::invalid_argument("Render series options require an integer value.");
                const UINT value = ReadCoordinate(argv[i]);
                if (argument == L"--frames") series.Frames = value;
                else if (argument == L"--spp") series.Spp = value;
                else if (argument == L"--seed") series.Seed = value;
                else series.Warmup = value;
                series.Enabled = true;
            }
            else if (argument == L"--camera-subpath")
            {
                if (i+3 >= argc || cameraSubpath) throw std::invalid_argument("--camera-subpath expects X Y SAMPLE once.");
                cameraSubpath = CameraSubpathTarget{ReadCoordinate(argv[i+1]),ReadCoordinate(argv[i+2]),ReadCoordinate(argv[i+3])};
                i += 3;
                linearComparison = true;
            }
            else if (argument == L"--bounces") maxIndirectBounces = ParseIndirectBounceCount(++i < argc ? argv[i] : nullptr);
            else if (argument == L"--scene")
            {
                if (++i >= argc || !*argv[i] || argv[i][0]==L'-' || !sceneFile.empty())
                    throw std::runtime_error("--scene expects one scene file path.");
                sceneFile=argv[i];
            }
            else throw std::runtime_error("Usage: HybridTracerCompositeTest [--scene path.xml] [--full-resolution] [--captures] [--profile | --linear-comparison | --camera-subpath X Y SAMPLE] [--bdpt] [--bounces 0..8] [--frames N] [--spp N] [--seed N] [--warmup N]");
        }
        if (series.Enabled)
        {
            if (cameraSubpath || captures || profile || !series.Frames || !series.Spp || !series.Seed ||
                series.Spp > MaxIndirectSamples || UINT64(series.Frames)*series.Spp > std::numeric_limits<UINT>::max() ||
                UINT64(series.Seed)+series.Frames-1 > std::numeric_limits<UINT>::max() ||
                UINT64(series.Frames)+series.Warmup > std::numeric_limits<UINT>::max())
                throw std::invalid_argument("Render series requires valid frame, sample and seed counts and a separate run from diagnostics.");
            linearComparison = true;
        }
        if (profile && linearComparison)
            throw std::runtime_error("Linear comparison and profiling require separate runs.");
        ComPtr<ID3D12Debug> debug;
        CheckHR(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)),"D3D12GetDebugInterface");
        debug->EnableDebugLayer();
        Run(full,captures,profile,linearComparison,maxIndirectBounces,sceneFile,cameraSubpath,series);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

