#include "Interop/InteropCommon.h"
#include "Renderer/DX12Context.h"
#include "Optix/OptixSceneGAS.h"
#include "Optix/OptixTracePass.h"
#include "Scene/Scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <vector>
using namespace HybridInterop;
using namespace DirectX;

namespace
{
    constexpr size_t Count=16384;
    constexpr double Pi=3.14159265358979323846;
    void Require(bool condition,const char *message) { if (!condition) throw std::runtime_error(message); }
    struct V
    {
        double X,Y,Z;
        V operator+(V b) const { return {X+b.X,Y+b.Y,Z+b.Z}; }
        V operator-(V b) const { return {X-b.X,Y-b.Y,Z-b.Z}; }
        V operator*(double s) const { return {X*s,Y*s,Z*s}; }
    };
    double Dot(V a,V b) { return a.X*b.X+a.Y*b.Y+a.Z*b.Z; }
    V Cross(V a,V b) { return {a.Y*b.Z-a.Z*b.Y,a.Z*b.X-a.X*b.Z,a.X*b.Y-a.Y*b.X}; }
    V Unit(V a) { return a*(1/std::sqrt(Dot(a,a))); }
    double Error(V a,V b) { const auto d=a-b; return std::sqrt(Dot(d,d)); }
    struct Triangle { V A,B,C,N,Rho; unsigned int Object; };
    std::vector<Triangle> Triangles(const Scene &scene)
    {
        std::vector<Triangle> result;
        for (size_t object=0;object<scene.GetObjects().size();++object)
        {
            const auto &o=scene.GetObjects()[object];
            XMFLOAT4X4 m; XMStoreFloat4x4(&m,o.ObjectTransform.GetWorldMatrix());
            const auto &vertices=o.MeshData->GetVertices(); const auto &indices=o.MeshData->GetIndices();
            const auto point=[&](MeshIndex index)
            {
                const auto &v=vertices[index].Position;
                return V{v.x*double(m._11)+v.y*double(m._21)+v.z*double(m._31)+m._41,
                    v.x*double(m._12)+v.y*double(m._22)+v.z*double(m._32)+m._42,
                    v.x*double(m._13)+v.y*double(m._23)+v.z*double(m._33)+m._43};
            };
            // This fixture uses the default scene's flat, positively scaled faces.
            for (size_t j=0;j<indices.size();j+=3)
            {
                const V a=point(indices[j]),b=point(indices[j+1]),c=point(indices[j+2]);
                const auto &rho=o.MaterialData->Albedo;
                result.push_back({a,b,c,Unit(Cross(b-a,c-a)),{rho.x,rho.y,rho.z},static_cast<unsigned int>(object)});
            }
        }
        return result;
    }
    double Intersect(V origin,V direction,const Triangle &triangle,float tMin,float tMax)
    {
        const V e1=triangle.B-triangle.A,e2=triangle.C-triangle.A,h=Cross(direction,e2);
        const double determinant=Dot(e1,h);
        if (std::abs(determinant)<1e-12) return INFINITY;
        const V s=origin-triangle.A,q=Cross(s,e1);
        const double u=Dot(s,h)/determinant,v=Dot(direction,q)/determinant,t=Dot(e2,q)/determinant;
        return u>=0 && v>=0 && u+v<=1 && t>=tMin && t<=tMax ? t : INFINITY;
    }
    const Triangle *Trace(const std::vector<Triangle> &triangles,V origin,V direction,float tMin,float tMax,double &nearest)
    {
        nearest=INFINITY; const Triangle *hit=nullptr;
        for (const auto &triangle:triangles)
        {
            const double t=Intersect(origin,direction,triangle,tMin,tMax);
            if (t<nearest) { nearest=t; hit=&triangle; }
        }
        return hit;
    }
    struct Cuda
    {
        CUcontext Context=nullptr; CUstream Stream=nullptr; CUdeviceptr Input=0; SurfaceInput *Host=nullptr;
        ~Cuda()
        {
            if (Context) cuCtxSetCurrent(Context);
            if (Stream) cuStreamSynchronize(Stream);
            if (Input) cuMemFree(Input); if (Host) cuMemFreeHost(Host);
            if (Stream) cuStreamDestroy(Stream); if (Context) cuCtxDestroy(Context);
        }
        void Initialize(ID3D12Device *device)
        {
            CheckCuda(cuCtxCreate(&Context,CU_CTX_SCHED_AUTO,FindCudaDevice(device)),"cuCtxCreate(indirect test)");
            CheckCuda(cuStreamCreate(&Stream,CU_STREAM_NON_BLOCKING),"cuStreamCreate(indirect test)");
            CheckCuda(cuMemAlloc(&Input,Count*sizeof(SurfaceInput)),"cuMemAlloc(indirect input)");
            CheckCuda(cuMemAllocHost(reinterpret_cast<void **>(&Host),Count*sizeof(SurfaceInput)),"cuMemAllocHost(indirect input)");
        }
    };
    void Upload(Cuda &cuda)
    {
        CheckCuda(cuMemcpyHtoDAsync(cuda.Input,cuda.Host,Count*sizeof(SurfaceInput),cuda.Stream),"cuMemcpyHtoDAsync(indirect test)");
    }
    std::vector<IndirectLighting> Read(Cuda &cuda,const OptixTracePass &pass)
    {
        CheckCuda(cuStreamSynchronize(cuda.Stream),"cuStreamSynchronize(indirect test)");
        std::vector<IndirectLighting> values(Count*pass.GetLightingPlaneCount());
        CheckCuda(cuMemcpyDtoH(values.data(),pass.GetDeviceIndirect(),pass.GetIndirectBytes()),"cuMemcpyDtoH(indirect test)");
        return values;
    }
    void Validate(const std::vector<Triangle> &triangles,Cuda &cuda,const OptixTracePass &pass,
        const std::vector<IndirectLighting> &values,const ShadowSettings &shadow,const IndirectSettings &settings,
        bool zero,std::ostream *csv)
    {
        std::vector<IndirectSampleDebug> debug(Count);
        CheckCuda(cuMemcpyDtoH(debug.data(),pass.GetDeviceIndirectDebug(),Count*sizeof(IndirectSampleDebug)),"cuMemcpyDtoH(indirect diagnostics)");
        size_t misses=0,hits=0,lit=0,blocked=0,backfaces=0;
        double maxError=0; std::array<bool,8> recorded={};
        const V light={shadow.LightX,shadow.LightY,shadow.LightZ};
        for (size_t i=0;i<Count;++i)
        {
            const auto &a=cuda.Host[i]; const auto &d=debug[i]; const auto &r=values[i];
            Require(r.Valid==(a.Position.Valid==1 ? 1u:0u),"Indirect validity differs from primary surface.");
            V expected={}; unsigned int category=0;
            if (d.SampleValid)
            {
                const V direction={d.Ray.DirectionX,d.Ray.DirectionY,d.Ray.DirectionZ};
                const V origin={d.Ray.OriginX,d.Ray.OriginY,d.Ray.OriginZ};
                const V normal={a.NormalX,a.NormalY,a.NormalZ};
                Require(std::abs(Dot(direction,direction)-1)<1e-5 && Dot(normal,direction)>0,"Secondary ray not in unit cosine hemisphere.");
                Require(std::abs(d.Pdf-Dot(normal,direction)/Pi)<1e-6,"Secondary PDF differs from cosine/pi.");
                Require(d.WeightR==a.AlbedoR && d.WeightG==a.AlbedoG && d.WeightB==a.AlbedoB,"Primary BSDF weight must be reflectance.");
                Require(Error(origin,{float(a.Position.X+a.NormalX*shadow.NormalOffset),
                    float(a.Position.Y+a.NormalY*shadow.NormalOffset),float(a.Position.Z+a.NormalZ*shadow.NormalOffset)})<1e-7,
                    "Secondary origin differs from normal offset.");
                double t; const auto *b=Trace(triangles,origin,direction,shadow.TMin,shadow.TMax,t);
                Require(d.Hit.Valid==(b ? 1u:0u),"GPU secondary hit/miss differs from CPU triangles.");
                if (!b) { ++misses; category=1; Require(d.Visibility==0,"Miss must have zero indirect visibility."); }
                else
                {
                    ++hits; category=2;
                    const V p=origin+direction*t;
                    Require(Error(p,{d.Hit.PositionX,d.Hit.PositionY,d.Hit.PositionZ})<0.00005,"Secondary position differs from CPU trace.");
                    Require(d.Hit.ObjectIndex==b->Object,"Secondary material object differs from CPU trace.");
                    const bool front=Dot(b->N,direction)<0;
                    Require(d.Hit.FrontFace==(front ? 1u:0u),"Secondary front face differs from triangle winding.");
                    const double cosine=std::max(0.0,Dot(b->N,light));
                    if (!front) { ++backfaces; category=3; }
                    else if (cosine>0)
                    {
                        // Independent secondary shadow from original CPU scene and CPU hit position.
                        const V o={float(float(p.X)+float(b->N.X)*shadow.NormalOffset),
                            float(float(p.Y)+float(b->N.Y)*shadow.NormalOffset),float(float(p.Z)+float(b->N.Z)*shadow.NormalOffset)};
                        double shadowT; const bool visible=Trace(triangles,o,light,shadow.TMin,shadow.TMax,shadowT)==nullptr;
                        Require(d.Visibility==(visible ? 1.0f:0.0f),"Secondary light visibility differs from CPU triangles.");
                        if (visible)
                        {
                            ++lit; category=4+b->Object;
                            expected={a.AlbedoR*b->Rho.X*settings.IrradianceR*cosine/Pi,
                                a.AlbedoG*b->Rho.Y*settings.IrradianceG*cosine/Pi,a.AlbedoB*b->Rho.Z*settings.IrradianceB*cosine/Pi};
                        }
                        else { ++blocked; category=2; }
                    }
                }
            }
            if (zero) expected={};
            const double error=Error(expected,{r.R,r.G,r.B}); maxError=std::max(maxError,error);
            if (!std::isfinite(error) || error>0.00001)
                throw std::runtime_error("Indirect radiance differs from rho_A*rho_B/pi*E*cos_B*V_B at pixel "+std::to_string(i));
            if (csv && !recorded[category])
            {
                *csv<<settings.Seed<<','<<i<<','<<d.Hit.Valid<<','<<d.Hit.ObjectIndex<<','<<d.Visibility<<','
                    <<r.R<<','<<r.G<<','<<r.B<<','<<expected.X<<','<<expected.Y<<','<<expected.Z<<'\n';
                recorded[category]=true;
            }
        }

        std::cout<<"PASS: CPU one-bounce reference: "<<Count<<" pixels, seed="<<settings.Seed
            <<", misses="<<misses<<", hits="<<hits<<", lit="<<lit<<", shadowed B="<<blocked
            <<", backfaces="<<backfaces<<", max linear RGB error="<<maxError<<".\n";
        if (!zero) Require(misses && hits && lit && blocked,"Indirect fixture must cover miss, hit, lit B and shadowed B.");
    }
    void DefaultScene(ID3D12Device *device,Cuda &cuda,std::ostream *csv)
    {
        Scene scene; scene.Initialize(device); const auto triangles=Triangles(scene);
        OptixSceneGAS gas; gas.Initialize(cuda.Context,cuda.Stream); gas.Build(scene);
        OptixTracePass pass; pass.Initialize(cuda.Context,cuda.Stream,gas,static_cast<unsigned int>(Count),1,true,true);
        const V l=Unit({-0.5,1,-0.5});
        const ShadowSettings shadow={float(l.X),float(l.Y),float(l.Z),0.001f,0.0001f,100};
        std::vector<IndirectLighting> first;
        for (unsigned int batch=0;batch<7;++batch)
        {
            for (size_t i=0;i<Count;++i)
                cuda.Host[i]={{float((i%128)/127.0*7.6-3.8),i%2 ? 4.0f:-1.0f,float((i/128)/127.0*7.6-3.2),1},
                    0,i%2 ? -1.0f:1.0f,0,0,0.6f,0.4f,0.2f,1};
            cuda.Host[0]={}; // Background.
            IndirectSettings settings={0,3,-7,batch==2 ? 29u:17u,float(Pi),float(1.2*Pi),float(0.7*Pi),1,1};
            if (batch==3) settings.IrradianceR=settings.IrradianceG=settings.IrradianceB=0;
            if (batch==4) for (size_t i=0;i<Count;++i) cuda.Host[i].AlbedoR=cuda.Host[i].AlbedoG=cuda.Host[i].AlbedoB=0;
            if (batch==5) for (size_t i=0;i<Count;++i) cuda.Host[i].NormalY *= -1; // Faces away from camera.
            if (batch==6) for (size_t i=0;i<Count;++i) cuda.Host[i].Position.Valid=0;
            Upload(cuda); pass.LaunchIndirect(cuda.Input,shadow,settings); const auto result=Read(cuda,pass);
            Validate(triangles,cuda,pass,result,shadow,settings,batch>=3,csv);
            if (batch==0) first=result;
            if (batch==1) Require(std::memcmp(first.data(),result.data(),Count*sizeof(IndirectLighting))==0,"Same seed did not reproduce exact radiance.");
            if (batch==2)
            {
                size_t changed=0;
                for (size_t i=0;i<Count;++i) if (std::memcmp(&first[i],&result[i],sizeof(IndirectLighting))) ++changed;
                Require(changed>1000,"Changing seed did not change stochastic indirect samples.");
                std::cout<<"PASS: changed seed modifies "<<changed<<" radiance records; same seed is bit exact.\n";
            }
        }
        gas.ValidateAgainstScene(scene);
    }
    void AnalyticPlane(ID3D12Device *device,Cuda &cuda)
    {
        Scene scene;
        // Gap after offset is 0.001; 24-bit sampling bounds all ray footprints inside this plane.
        auto mesh=std::make_unique<Mesh>();
        mesh->Initialize(device,{{{-20,0.002f,-20},{0,-1,0}},{{20,0.002f,-20},{0,-1,0}},
            {{20,0.002f,20},{0,-1,0}},{{-20,0.002f,20},{0,-1,0}}},{0,1,2,0,2,3});
        auto material=std::make_unique<Material>(); material->Albedo={0.25f,0.5f,0.75f};
        scene.AddObject(std::move(mesh),std::move(material),Transform{});
        OptixSceneGAS gas; gas.Initialize(cuda.Context,cuda.Stream); gas.Build(scene);
        OptixTracePass pass; pass.Initialize(cuda.Context,cuda.Stream,gas,static_cast<unsigned int>(Count),1,true);
        const ShadowSettings shadow={0,-1,0,0.001f,0.0001f,100000};
        for (size_t i=0;i<Count;++i) cuda.Host[i]={{0,0,0,1},0,1,0,0,0.8f,0.6f,0.4f,1};
        Upload(cuda);
        for (unsigned int spp:{1u,4u,64u,128u})
        {
            const IndirectSettings settings={0,0.0015f,0,71,float(Pi),float(2*Pi),float(0.5*Pi),spp,1};
            pass.LaunchIndirect(cuda.Input,shadow,settings); const auto result=Read(cuda,pass);
            double error=0;
            for (size_t i=0; i<Count; ++i)
            {
                const auto &r=result[i];
                Require(r.Valid==1,"Analytic plane lost valid surface.");
                error=std::max(error,Error({r.R,r.G,r.B},{0.2,0.6,0.15}));
            }
            Require(error<0.000003,"Analytic plane energy/SPP average differs from rho_A*rho_B*E/pi.");
            std::cout<<"PASS: constant-radiance plane, "<<spp<<" spp, "<<Count<<" pixels; expected RGB=(0.2,0.6,0.15), max error="<<error<<".\n";
        }
        for (size_t i=0; i<Count; ++i)
        {
            cuda.Host[i].ObjectKey = 2;
            cuda.Host[i].AlbedoR = cuda.Host[i].AlbedoG = cuda.Host[i].AlbedoB = 0;
        }
        Upload(cuda);
        const ShadowSettings primaryLight={0,1,0,0.001f,0.0001f,100000};
        const IndirectSettings primary={0,0.0015f,0,71,float(Pi),float(2*Pi),float(0.5*Pi),1,0};
        pass.LaunchIndirect(cuda.Input,primaryLight,primary);
        const auto lighting = Read(cuda,pass);
        for (size_t i=0; i<Count; ++i)
        {
            const auto &direct = lighting[UnshadowedDirectPlane*Count+i];
            Require(direct.Valid == 1 && Error({direct.R,direct.G,direct.B},{0.25,1,0.375}) < 1e-6,
                "Primary directional lighting must use the table reflectance even at zero bounces.");
        }
        std::cout<<"PASS: first-hit directional radiance matches table reflectance and analytic Lambert lighting.\n";
        // Host-side validation must reject unsupported lighting, before optixLaunch.
        auto invalid=IndirectSettings{0,1,0,1,1,1,1,0,1};
        bool rejected=false; try { pass.LaunchIndirect(cuda.Input,shadow,invalid); } catch (const std::exception &) { rejected=true; }
        Require(rejected,"Zero samples must be rejected.");
        invalid.SamplesPerPixel=1; invalid.IrradianceG=-1; rejected=false;
        try { pass.LaunchIndirect(cuda.Input,shadow,invalid); } catch (const std::exception &) { rejected=true; }
        Require(rejected,"Negative irradiance must be rejected.");
        invalid.IrradianceG=1; invalid.MaxBounces=MaxIndirectBounces+1; rejected=false;
        try { pass.LaunchIndirect(cuda.Input,shadow,invalid); } catch (const std::exception &) { rejected=true; }
        Require(rejected,"Unsupported bounce limit must be rejected.");
        gas.ValidateAgainstScene(scene);
    }
    void AnalyticTwoBounces(ID3D12Device *device,Cuda &cuda)
    {
        Scene scene;
        // Light points upward at a grazing angle. The first hit faces down.
        // From the floor, the shadow ray clears the finite ceiling on its +X side.
        constexpr float yB=0.002f,yC=-0.002f,lightY=0.00004f;
        auto ceiling=std::make_unique<Mesh>();
        ceiling->Initialize(device,{{{-20,yB,-20},{0,-1,0}},{{20,yB,-20},{0,-1,0}},
            {{20,yB,20},{0,-1,0}},{{-20,yB,20},{0,-1,0}}},{0,1,2,0,2,3});
        auto ceilingMaterial=std::make_unique<Material>();
        ceilingMaterial->Albedo={0.25f,0.5f,0.75f};
        scene.AddObject(std::move(ceiling),std::move(ceilingMaterial),Transform{});
        auto floor=std::make_unique<Mesh>();
        floor->Initialize(device,{{{-40,yC,-40},{0,1,0}},{{40,yC,-40},{0,1,0}},
            {{40,yC,40},{0,1,0}},{{-40,yC,40},{0,1,0}}},{0,2,1,0,3,2});
        auto floorMaterial=std::make_unique<Material>();
        floorMaterial->Albedo={0.5f,0.25f,0.5f};
        scene.AddObject(std::move(floor),std::move(floorMaterial),Transform{});
        OptixSceneGAS gas; gas.Initialize(cuda.Context,cuda.Stream); gas.Build(scene);
        OptixTracePass pass; pass.Initialize(cuda.Context,cuda.Stream,gas,static_cast<unsigned int>(Count),1,true,true);
        const ShadowSettings shadow={1,lightY,0,0.001f,0.0001f,100000};
        for (size_t i=0;i<Count;++i) cuda.Host[i]={{0,0,0,1},0,1,0,0,0.8f,0.6f,0.4f,1};
        cuda.Host[0]={}; // Background must remain invalid even when zero bounces are requested.
        Upload(cuda);
        const V expected={0.8*0.25*0.5*lightY,0.6*0.5*0.25*2*lightY,0.4*0.75*0.5*0.5*lightY};
        for (unsigned int bounces:{0u,1u,2u})
        {
            const IndirectSettings settings={0,0.0015f,0,71,float(Pi),float(2*Pi),float(0.5*Pi),4,bounces};
            pass.LaunchIndirect(cuda.Input,shadow,settings);
            const auto result=Read(cuda,pass);
            double maxError=0;
            for (size_t i=0;i<Count;++i)
            {
                const auto &pixel=result[i];
                Require(pixel.Valid==(i==0 ? 0u:1u),"Changing bounce limit changed surface validity.");
                const V reference=bounces==2 && i!=0 ? expected:V{};
                const double error=Error({pixel.R,pixel.G,pixel.B},reference);
                Require(std::isfinite(error) && error<1e-10,"Two-bounce Lambert throughput differs from the analytic result.");
                maxError=std::max(maxError,error);
            }
            std::cout<<"PASS: analytic ceiling/floor, "<<bounces<<" indirect bounces; max linear RGB error="<<maxError<<".\n";
        }

        const IndirectSettings settings={0,0.0015f,0,71,float(Pi),float(2*Pi),float(0.5*Pi),4,2};
        const CameraSubpathTarget target{1,0,settings.SamplesPerPixel-1};
        IndirectSampleDebug debug = {};
        CheckCuda(cuMemcpyDtoH(&debug,pass.GetDeviceIndirectDebug()+sizeof(debug),sizeof(debug)),"cuMemcpyDtoH(Lambert diagnostics)");
        OptixTracePass recording;
        const std::vector<SceneLight> emitters = {
            PointLight{{0,0,0},{1,1,1},2},
            RectangleLight{{0,0,0},{0.25f,0,0},{0,0,-0.25f},{1,1,1},3}};
        recording.Initialize(cuda.Context,cuda.Stream,gas,2,1,true,false,emitters,true);
        recording.LaunchIndirect(cuda.Input,shadow,settings,&target);
        CheckCuda(cuStreamSynchronize(cuda.Stream),"cuStreamSynchronize(Lambert camera subpath)");
        CameraSubpath path = {};
        CheckCuda(cuMemcpyDtoH(&path,recording.GetDeviceCameraSubpath(),sizeof(path)),"cuMemcpyDtoH(Lambert camera subpath)");
        const auto &a = path.Vertices[0];
        const auto &b = path.Vertices[1];
        Require(path.VertexCount == 3 && debug.SampleValid && debug.Hit.Valid && a.SamplePdf == debug.Pdf &&
            a.Measure == HybridBSDF::SampleMeasure::SolidAngle && b.Measure == HybridBSDF::SampleMeasure::SolidAngle &&
            a.SampleDirection.X == debug.Ray.DirectionX && a.SampleDirection.Y == debug.Ray.DirectionY &&
            a.SampleDirection.Z == debug.Ray.DirectionZ && b.MaterialIndex == debug.Hit.ObjectIndex &&
            b.PrimitiveIndex == debug.Hit.PrimitiveIndex && b.Position.X == debug.Hit.PositionX &&
            b.Position.Y == debug.Hit.PositionY && b.Position.Z == debug.Hit.PositionZ,
            "The selected stochastic Lambert ray, PDF or intersection differs from the legacy path.");
        std::cout<<"PASS: selected stochastic Lambert sample matches the prior PT ray, PDF, and intersection exactly.\n";
        Require(b.ReverseMeasure == HybridBSDF::SampleMeasure::SolidAngle &&
            std::abs(b.ReversePdf-std::abs(b.DirectionToPrevious.Y)/Pi) < 1e-7,
            "Reverse Lambert PDF must use the direction from the ceiling back to A.");
        std::cout<<"PASS: reverse Lambert density matches cos(B to A)/pi.\n";

        auto extended = settings;
        extended.MaxBounces = MaxIndirectBounces;
        recording.LaunchIndirect(cuda.Input,shadow,extended,&target);
        CheckCuda(cuStreamSynchronize(cuda.Stream),"cuStreamSynchronize(extended camera subpath)");
        CheckCuda(cuMemcpyDtoH(&path,recording.GetDeviceCameraSubpath(),sizeof(path)),"cuMemcpyDtoH(extended camera subpath)");
        Require(path.MaxBounces == MaxIndirectBounces && path.VertexCount == MaxIndirectBounces+1 &&
            path.Vertices[path.VertexCount-1].Measure == HybridBSDF::SampleMeasure::Invalid,
            "Camera path must record its configured bounce limit and the final unsampled hit.");

        auto emissionSettings = settings;
        emissionSettings.MaxBounces = 0;
        emissionSettings.SamplesPerPixel = 1;
        const CameraSubpathTarget emitterTarget{0,0,0}; // Invalid raster surface, valid independent light path.
        struct EmissionStats { unsigned int Count = 0; double Sum = 0, SquareSum = 0; bool FullPath = false; };
        EmissionStats point, rectangle;
        for (unsigned int draw = 0; draw < 512; ++draw)
        {
            emissionSettings.Seed = settings.Seed+draw;
            recording.LaunchIndirect(cuda.Input,shadow,emissionSettings,&emitterTarget);
            CheckCuda(cuStreamSynchronize(cuda.Stream),"cuStreamSynchronize(light subpath)");
            LightSubpath light = {};
            CheckCuda(cuMemcpyDtoH(&light,recording.GetDeviceLightSubpath(),sizeof(light)),"cuMemcpyDtoH(light subpath)");
            const auto &emitter = light.Emitter;
            const bool isRectangle = emitter.Kind == TraceLightKind::Rectangle;
            auto &stats = isRectangle ? rectangle : point;
            const double cosine = isRectangle ? emitter.Direction.Y : emitter.Direction.Z;
            const double pdf = isRectangle ? cosine/Pi : 1/(4*Pi);
            const double initial = isRectangle ? 1.5*Pi : 16*Pi;
            const V direction = {emitter.Direction.X,emitter.Direction.Y,emitter.Direction.Z};
            Require(emitter.SelectionPdf == 0.5f && std::abs(Dot(direction,direction)-1) < 1e-5 &&
                std::abs(emitter.DirectionPdf-pdf) < 1e-6 &&
                Error({emitter.Throughput.X,emitter.Throughput.Y,emitter.Throughput.Z},{initial,initial,initial}) < 2e-5,
                "Light launch PDF or throughput differs from the analytic emitter.");
            if (isRectangle)
                Require(emitter.LightIndex == 1 && emitter.PositionPdf == 4 && cosine > 0 &&
                    std::abs(emitter.Position.X) <= 0.25f && emitter.Position.Y == 0 && std::abs(emitter.Position.Z) <= 0.25f,
                    "Rectangle emitter must sample its footprint and forward hemisphere.");
            else
                Require(emitter.Kind == TraceLightKind::Point && emitter.LightIndex == 0 && emitter.PositionPdf == 1 &&
                    emitter.Position.X == 0 && emitter.Position.Y == 0 && emitter.Position.Z == 0,
                    "Point emitter must retain its discrete position.");
            Require(light.ScatterCount <= LightSubpathMaxScatters && light.SurfaceCount <= LightSubpathMaxScatters+1,
                "Light path exceeded its fixed scatter limit.");
            if (light.SurfaceCount == LightSubpathMaxScatters+1)
            {
                const auto &end = light.Surfaces[LightSubpathMaxScatters];
                Require(light.ScatterCount == LightSubpathMaxScatters && end.Measure == HybridBSDF::SampleMeasure::Invalid &&
                    Error({end.Throughput.X,end.Throughput.Y,end.Throughput.Z},{initial*0.125,initial*0.125,initial*0.375}) < 2e-5,
                    "Two Lambert scatters must apply both reflectances and leave the last hit unsampled.");
                stats.FullPath = true;
            }
            ++stats.Count;
            stats.Sum += cosine;
            stats.SquareSum += cosine*cosine;
        }
        Require(point.FullPath && rectangle.FullPath && point.Count > 190 && rectangle.Count > 190 &&
            std::abs(point.Sum/point.Count) < 0.12 && std::abs(point.SquareSum/point.Count-1.0/3) < 0.07 &&
            std::abs(rectangle.Sum/rectangle.Count-2.0/3) < 0.07 && std::abs(rectangle.SquareSum/rectangle.Count-0.5) < 0.07,
            "Light samples must follow the expected uniform selection, sphere and cosine hemisphere distributions.");
        std::cout<<"PASS: camera follows its configured limit; point and rectangle light paths have analytic PDFs and weights,"
            " expected direction distributions, and exactly two scatters when both succeed.\n";
    }

    void AnalyticMirror(ID3D12Device *device,Cuda &cuda)
    {
        using HybridBSDF::Model;
        using HybridBSDF::SampleMeasure;
        Scene scene;
        auto addPlane = [&](float x0,float x1,float y,float z0,float z1,bool up,Model model,XMFLOAT3 color)
        {
            const XMFLOAT3 normal = {0,up ? 1.0f : -1.0f,0};
            auto mesh = std::make_unique<Mesh>();
            const std::vector<MeshIndex> indices = up ? std::vector<MeshIndex>{0,2,1,0,3,2} :
                std::vector<MeshIndex>{0,1,2,0,2,3};
            mesh->Initialize(device,{{{x0,y,z0},normal},{{x1,y,z0},normal},
                {{x1,y,z1},normal},{{x0,y,z1},normal}},indices);
            auto material = std::make_unique<Material>();
            material->BsdfModel = model;
            material->Albedo = color;
            scene.AddObject(std::move(mesh),std::move(material),Transform{});
        };
        addPlane(-4,4,0,-1,1,true,Model::Mirror,{0.8f,0.5f,0.25f});
        addPlane(-2,-1,2,-0.4f,0.4f,false,Model::Mirror,{0.5f,0.6f,0.7f});
        addPlane(1.7f,2,0.6f,0.19f,0.27f,false,Model::Diffuse,{0,0,0});
        OptixSceneGAS gas; gas.Initialize(cuda.Context,cuda.Stream); gas.Build(scene);
        OptixTracePass pass;
        const std::vector<SceneLight> lights = {
            RectangleLight{{1.75f,1,0},{0.22f,0,0},{0,0,0.38f},{1,2,3},2},
            RectangleLight{{-2.625f,0.5f,0},{0.24f,0,0},{0,0,-0.24f},{2,1,1},3},
            PointLight{{3,3,0},{1,1,1},8}};
        pass.Initialize(cuda.Context,cuda.Stream,gas,static_cast<unsigned int>(Count),1,true,true,lights);
        const ShadowSettings shadow={0,1,0,0.001f,0.0001f,100};
        const SurfaceInput probes[] = {
            {{2,0,0,1},0,1,0,2,0,0,0,1},
            {{0,0,0,1},0,1,0,2,0,0,0,1},
            {{2,0,0.2f,1},0,1,0,2,0,0,0,1},
            {}};
        for (size_t i=0; i<Count; ++i) cuda.Host[i]=probes[i%std::size(probes)];
        Upload(cuda);
        IndirectSettings settings={3,4,0,11,float(Pi),float(Pi),float(Pi),1,0};
        std::vector<IndirectLighting> zeroBounce;
        for (unsigned int bounces : {0u,1u})
        {
            settings.MaxBounces = bounces;
            settings.SamplesPerPixel = bounces ? 8 : 1;
            settings.Seed += 7;
            pass.LaunchIndirect(cuda.Input,shadow,settings);
            const auto lighting = Read(cuda,pass);
            const V single = {0.8*2,0.5*4,0.25*6};
            const V twice = {0.8*0.5*6,0.5*0.6*3,0.25*0.7*3};
            for (size_t i=0; i<Count; ++i)
            {
                const auto probe = i%std::size(probes);
                const auto &open = lighting[UnshadowedDirectPlane*Count+i];
                const auto &visible = lighting[ShadowedDirectPlane*Count+i];
                const auto &bounce = lighting[i];
                Require(open.Valid == (probe == 3 ? 0u : 1u) && visible.Valid == open.Valid && bounce.Valid == open.Valid,
                    "Mirror lighting changed surface/background validity.");
                Require(Error({open.R,open.G,open.B},probe == 0 || probe == 2 ? single : V{}) < 1e-6,
                    "Primary mirror must reflect only the intersected rectangle at full discrete weight.");
                Require(Error({visible.R,visible.G,visible.B},probe == 0 ? single : V{}) < 1e-6,
                    "An intervening surface must block the mirror's reflected emitter.");
                Require(Error({bounce.R,bounce.G,bounce.B},bounces && probe == 1 ? twice : V{}) < 1e-6,
                    "Secondary mirror must multiply both reflectances by the emitter radiance.");
            }
            if (!bounces) zeroBounce = lighting;
            else Require(std::memcmp(lighting.data()+Count,zeroBounce.data()+Count,
                (lighting.size()-Count)*sizeof(IndirectLighting)) == 0,
                "Deterministic mirror direct lighting must be seed/SPP independent.");
        }
        IndirectSampleDebug debug = {};
        CheckCuda(cuMemcpyDtoH(&debug,pass.GetDeviceIndirectDebug()+sizeof(debug),sizeof(debug)),"cuMemcpyDtoH(mirror diagnostics)");
        Require(debug.SampleValid && debug.Pdf == 1 && debug.Hit.Valid && debug.Hit.ObjectIndex == 1 &&
            Error({debug.Ray.DirectionX,debug.Ray.DirectionY,debug.Ray.DirectionZ},{-0.6,0.8,0}) < 1e-6,
            "Mirror ray direction/mass or the reflected mirror hit differs from the analytic path.");
        std::cout<<"PASS: mirror reflection direction and probability mass, direct visibility and secondary mirror radiance.\n";

        // Compare the recording module with the regular PT module on the same seeded launch.
        settings.MaxBounces = 2;
        pass.LaunchIndirect(cuda.Input,shadow,settings);
        const auto reference = Read(cuda,pass);
        CheckCuda(cuMemcpyDtoH(&debug,pass.GetDeviceIndirectDebug()+sizeof(debug),sizeof(debug)),"cuMemcpyDtoH(legacy path)");
        OptixTracePass recording;
        recording.Initialize(cuda.Context,cuda.Stream,gas,static_cast<UINT>(Count),1,true,true,lights,true);
        const auto readPath = [&](const CameraSubpathTarget &target)
        {
            recording.LaunchIndirect(cuda.Input,shadow,settings,&target);
            const auto lighting = Read(cuda,recording);
            if (settings.MaxBounces == 2)
                Require(std::memcmp(reference.data(),lighting.data(),reference.size()*sizeof(IndirectLighting)) == 0,
                    "Camera subpath recording changed PT radiance.");
            CameraSubpath recorded = {};
            CheckCuda(cuMemcpyDtoH(&recorded,recording.GetDeviceCameraSubpath(),sizeof(recorded)),"cuMemcpyDtoH(camera subpath)");
            return recorded;
        };
        const CameraSubpathTarget target{1,0,settings.SamplesPerPixel-1};
        const auto path = readPath(target);
        const auto &a = path.Vertices[0];
        const auto &b = path.Vertices[1];
        Require(path.VertexCount == 3 && path.Seed == settings.Seed && path.SampleIndex == target.SampleIndex &&
            a.MaterialIndex == 0 && b.MaterialIndex == debug.Hit.ObjectIndex && b.PrimitiveIndex == debug.Hit.PrimitiveIndex &&
            b.Position.X == debug.Hit.PositionX && b.Position.Y == debug.Hit.PositionY && b.Position.Z == debug.Hit.PositionZ &&
            a.SampleDirection.X == debug.Ray.DirectionX && a.SampleDirection.Y == debug.Ray.DirectionY &&
            a.SampleDirection.Z == debug.Ray.DirectionZ && a.SamplePdf == debug.Pdf,
            "Camera subpath differs from the legacy first scattering ray or intersection.");
        Require(a.Throughput.X == 1 && a.Throughput.Y == 1 && a.Throughput.Z == 1 &&
            b.Throughput.X == debug.WeightR && b.Throughput.Y == debug.WeightG && b.Throughput.Z == debug.WeightB &&
            a.Measure == SampleMeasure::Discrete && a.SamplePdf == 1 && b.Measure == SampleMeasure::Discrete && b.SamplePdf == 1 &&
            b.ReverseMeasure == SampleMeasure::Discrete && b.ReversePdf == 1 &&
            Error({b.SampleDirection.X,b.SampleDirection.Y,b.SampleDirection.Z},{-0.6,-0.8,0}) < 1e-6,
            "Camera subpath arrival throughput, mirror event or reverse probability mass is incorrect.");
        Require(readPath({3,0,target.SampleIndex}).VertexCount == 0,"A background path must have no vertices.");
        settings.MaxBounces = 1;
        const auto oneBounce = readPath(target);
        Require(oneBounce.VertexCount == 2 && oneBounce.Vertices[1].Measure == SampleMeasure::Invalid &&
            oneBounce.Vertices[1].ReverseMeasure == SampleMeasure::Invalid,
            "A recorded hit must distinguish arrival from an unsampled scattering event.");
        std::cout<<"PASS: camera subpath matches legacy ray/PDF/hit and exact PT radiance, mirror mass in both directions, background and unsampled B.\n";
    }

    void AnalyticDielectric(ID3D12Device *device,Cuda &cuda)
    {
        SceneObjectDescription slab{SceneShape::Cube};
        slab.Scale = {4,2,1};
        slab.BsdfModel = HybridBSDF::Model::Dielectric;
        slab.Ior = {1.5f,1.0f};
        Scene scene; scene.Initialize(device,{slab});
        OptixSceneGAS gas; gas.Initialize(cuda.Context,cuda.Stream); gas.Build(scene);
        OptixTracePass pass;
        const double cosT = std::sqrt(1.0-0.4*0.4);
        const float panelX = static_cast<float>(-2*0.4/cosT-0.6/0.8);
        pass.Initialize(cuda.Context,cuda.Stream,gas,static_cast<unsigned int>(Count),1,true,true,{
            RectangleLight{{panelX,0,2},{0.36f,0,0},{0,-0.4f,0},{2,1,0.5f},3}},true);
        const ShadowSettings shadow={0,1,0,0.001f,0.0001f,100};
        for (size_t i=0; i<Count; ++i) cuda.Host[i]={{0,0,-1,1},0,0,-1,2,0,0,0,1};
        Upload(cuda);
        const IndirectSettings entry={3,0,-5,217,0,0,0,1,1};
        pass.LaunchIndirect(cuda.Input,shadow,entry);
        const auto through = Read(cuda,pass);
        std::vector<IndirectSampleDebug> debug(Count);
        CheckCuda(cuMemcpyDtoH(debug.data(),pass.GetDeviceIndirectDebug(),Count*sizeof(IndirectSampleDebug)),
            "cuMemcpyDtoH(dielectric entry)");

        const double rs = (0.8-1.5*cosT)/(0.8+1.5*cosT);
        const double rp = (1.5*0.8-cosT)/(1.5*0.8+cosT);
        const double fresnel = (rs*rs+rp*rp)/2;
        size_t reflected = 0, emerged = 0, transmissionPixel = 0;
        for (size_t i=0; i<Count; ++i)
        {
            const auto &sample = debug[i];
            const bool reflection = sample.Ray.DirectionZ < 0;
            const V expected = reflection ? V{-0.6,0,-0.8} : V{-0.4,0,cosT};
            const double weight = reflection ? 1.0 : 4.0/9.0;
            Require(sample.SampleValid && std::abs(sample.Pdf-(reflection ? fresnel : 1-fresnel)) < 1e-6 &&
                Error({sample.Ray.DirectionX,sample.Ray.DirectionY,sample.Ray.DirectionZ},expected) < 1e-6 &&
                Error({sample.WeightR,sample.WeightG,sample.WeightB},{weight,weight,weight}) < 1e-6,
                "Dielectric entry direction, Fresnel mass or radiance weight differs from the analytic interface.");
            if (reflection) ++reflected;
            else Require(sample.Ray.OriginZ > -1 && sample.Hit.Valid && !sample.Hit.FrontFace && sample.Hit.TwoSided &&
                std::abs(sample.Hit.PositionZ-1.0f) < 1e-6,
                "Transmitted ray must enter the slab and reach its exiting surface.");

            const auto &open = through[UnshadowedDirectPlane*Count+i];
            const auto &direct = through[ShadowedDirectPlane*Count+i];
            Require(Error({open.R,open.G,open.B},reflection ? V{} : V{6,3,1.5}*(4.0/9.0)) < 1e-6 &&
                direct.R == 0 && direct.G == 0 && direct.B == 0,
                "The far glass boundary must intercept the first interface's connection to the emitter.");
            const auto &bounce = through[i];
            if (bounce.R > 0)
            {
                ++emerged;
                transmissionPixel = i;
            }
            Require(Error({bounce.R,bounce.G,bounce.B},bounce.R > 0 ? V{6,3,1.5} : V{}) < 1e-6,
                "The entry and exit radiance factors must cancel across the clear slab.");
        }
        Require(std::abs(double(reflected)/Count-fresnel) < 0.008 &&
            std::abs(double(emerged)/Count-(1-fresnel)*(1-fresnel)) < 0.008,
            "Dielectric reflection and two-interface transmission frequencies disagree with Fresnel.");

        const CameraSubpathTarget transmissionTarget{static_cast<UINT>(transmissionPixel),0,0};
        auto twoBounces = entry;
        twoBounces.MaxBounces = 2;
        pass.LaunchIndirect(cuda.Input,shadow,twoBounces,&transmissionTarget);
        CheckCuda(cuStreamSynchronize(cuda.Stream),"cuStreamSynchronize(dielectric camera subpath)");
        CameraSubpath transmission = {};
        CheckCuda(cuMemcpyDtoH(&transmission,pass.GetDeviceCameraSubpath(),sizeof(transmission)),"cuMemcpyDtoH(dielectric camera subpath)");
        const auto &exit = transmission.Vertices[1];
        Require(transmission.VertexCount == 2 && exit.Event == HybridBSDF::ScatterEvent::Transmission &&
            exit.ReverseMeasure == HybridBSDF::SampleMeasure::Discrete &&
            std::abs(exit.ReversePdf-(1-fresnel)) < 1e-6,
            "Reverse transmission mass differs from the analytic Fresnel probability.");
        std::cout<<"PASS: reverse transmission mass matches the reciprocal Fresnel interface.\n";

        for (size_t i=0; i<Count; ++i) cuda.Host[i]={{0,0,1,1},0,0,-1,3,0,0,0,1};
        Upload(cuda);
        const IndirectSettings inside={0.8f,0,0.4f,217,0,0,0,1,1};
        pass.LaunchIndirect(cuda.Input,shadow,inside);
        CheckCuda(cuStreamSynchronize(cuda.Stream),"cuStreamSynchronize(total internal reflection)");
        CheckCuda(cuMemcpyDtoH(debug.data(),pass.GetDeviceIndirectDebug(),Count*sizeof(IndirectSampleDebug)),
            "cuMemcpyDtoH(total internal reflection)");
        for (const auto &sample : debug)
        {
            Require(sample.SampleValid && sample.Pdf == 1 && sample.Ray.OriginZ < 1 &&
                sample.Hit.Valid && !sample.Hit.FrontFace && std::abs(sample.Hit.PositionZ+1.0f) < 1e-6 &&
                Error({sample.Ray.DirectionX,sample.Ray.DirectionY,sample.Ray.DirectionZ},{-0.8,0,-0.6}) < 1e-6 &&
                Error({sample.WeightR,sample.WeightG,sample.WeightB},{1,1,1}) < 1e-6,
                "Total internal reflection must remain inside the slab with unit weight and probability.");
        }
        std::cout<<"PASS: Snell direction, Fresnel mass and frequency, radiance through a closed glass slab, and total internal reflection.\n";
    }

    double PanelIntegral(V position, unsigned int steps)
    {
        // Unit Lambert albedo looking perpendicularly at a 2 x 2 panel of radiance 3.
        const double heightSquared = (position.Y-2)*(position.Y-2);
        const double step = 2.0/steps;
        double sum = 0;
        for (unsigned int u=0; u<steps; ++u)
        {
            for (unsigned int v=0; v<steps; ++v)
            {
                const double dx=(u+0.5)*step-1-position.X, dz=(v+0.5)*step-1-position.Z;
                const double r2=dx*dx+dz*dz+heightSquared;
                sum += heightSquared/(r2*r2);
            }
        }
        return 3*sum*step*step/Pi;
    }

    void AnalyticAdditionalLights(ID3D12Device *device,Cuda &cuda)
    {
        Scene scene;
        const auto addCeiling = [&](float xmin,float xmax,float y,float halfZ)
        {
            auto mesh=std::make_unique<Mesh>();
            mesh->Initialize(device,{{{xmin,y,-halfZ},{0,-1,0}},{{xmax,y,-halfZ},{0,-1,0}},
                {{xmax,y,halfZ},{0,-1,0}},{{xmin,y,halfZ},{0,-1,0}}},{0,1,2,0,2,3});
            scene.AddObject(std::move(mesh),std::make_unique<Material>(),Transform{});
        };
        addCeiling(-20,20,4,20);       // Beyond the finite emitters.
        addCeiling(1.25f,2.75f,1,1);  // Occludes the right probe and part of the penumbra probe.
        OptixSceneGAS gas; gas.Initialize(cuda.Context,cuda.Stream); gas.Build(scene);
        OptixTracePass pass;
        pass.Initialize(cuda.Context,cuda.Stream,gas,static_cast<unsigned int>(Count),1,true,true,{
            PointLight{{0,2,0},{1,0,0},16},
            RectangleLight{{0,2,0},{1,0,0},{0,0,1},{0,1,0},3},
            RectangleLight{{0,2,0},{1,0,0},{0,0,-1},{0,0,1},3},
            DirectionalLight{{0,1,0},{0,0,1},float(Pi)}});
        const ShadowSettings shadow={0,1,0,0.001f,0.0001f,100};
        const SurfaceInput probes[] = {
            {{0,0,0,1},0,1,0,0,1,1,1,1},
            {{0,-2,0,1},0,1,0,0,1,1,1,1},
            {{4,0,0,1},0,1,0,0,1,1,1,1},
            {{0,3,0,1},0,-1,0,0,1,1,1,1},
            {{2.4f,0,0,1},0,1,0,0,1,1,1,1},
            {}};
        for (size_t i=0; i<Count; ++i) cuda.Host[i]=probes[i%std::size(probes)];
        Upload(cuda);
        IndirectSettings settings={0,0.5f,0,91,0,0,0,32,0};
        pass.LaunchIndirect(cuda.Input,shadow,settings);
        const auto direct=Read(cuda,pass);
        const double panelReference=PanelIntegral({0,0,0},192);
        double panelSum=0; size_t panelCount=0,penumbraCount=0;
        for (size_t i=0; i<Count; ++i)
        {
            const auto probe=i%std::size(probes);
            const auto &d=direct[ShadowedDirectPlane*Count+i], &u=direct[UnshadowedDirectPlane*Count+i];
            Require(d.Valid==(probe!=5 ? 1u : 0u) && u.Valid==d.Valid && direct[i].R==0 && direct[i].G==0 && direct[i].B==0,
                "Direct light changed validity or produced zero-bounce indirect light.");
            if (probe==0)
            {
                Require(std::abs(d.R-4/Pi)<1e-6 && d.R==u.R && d.G==u.G && d.B==0 && std::abs(u.B-1)<1e-6,
                    "Point falloff, finite light distance or combined directional occlusion failed.");
                panelSum+=d.G; ++panelCount;
            }
            if (probe==1) Require(std::abs(d.R-1/Pi)<1e-6,"Doubling point distance must quarter the direct radiance.");
            if (probe==2) Require(d.R==0 && d.G==0 && u.R>0 && u.G>0,"Occluder should block both finite emitters.");
            if (probe==3) Require(d.G==0 && u.G==0 && d.B>0 && std::abs(d.R-16/Pi)<1e-6,
                "Rectangle must emit only from its front.");
            if (probe==4 && d.G>0 && d.G<u.G) ++penumbraCount;
        }
        Require(std::abs(panelSum/panelCount-panelReference)<0.003 && penumbraCount>1000,
            "Uniform-area integral or partial rectangle visibility disagrees with the independent check.");
        std::cout<<"PASS: point inverse-square falloff, finite shadow bounds, mixed lights, one-sided panel and partial shadows. "
            <<"Panel mean "<<panelSum/panelCount<<" vs quadrature "<<panelReference<<".\n";

        for (size_t i=0; i<Count; ++i)
        {
            auto &surface = cuda.Host[i];
            if (!surface.Position.Valid) continue;
            surface.ObjectKey = 2; // Front of scene object 0, with unit reflectance in the GPU table.
            surface.AlbedoR = surface.AlbedoG = surface.AlbedoB = 0;
        }
        Upload(cuda);
        pass.LaunchIndirect(cuda.Input,shadow,settings);
        const auto tableDirect = Read(cuda,pass);
        Require(std::memcmp(direct.data(),tableDirect.data(),direct.size()*sizeof(IndirectLighting))==0,
            "Tagged raster surface must use the scene material instead of the diagnostic albedo.");
        std::cout<<"PASS: raster object keys select the shared GPU material table.\n";

        settings.IrradianceR = float(Pi)*0.5f;
        pass.LaunchIndirect(cuda.Input,shadow,settings);
        const auto withDirectional = Read(cuda,pass);
        for (size_t i=0; i<Count; ++i)
        {
            const auto index = UnshadowedDirectPlane*Count+i;
            const float expected = cuda.Host[i].Position.Valid && cuda.Host[i].NormalY > 0 ? 0.5f : 0;
            Require(std::abs(withDirectional[index].R-tableDirect[index].R-expected) < 1e-6,
                "Mixed lighting must add directional radiance to the unshadowed plane.");
        }
        Require(std::memcmp(withDirectional.data()+ShadowedDirectPlane*Count,tableDirect.data()+ShadowedDirectPlane*Count,
            Count*sizeof(IndirectLighting)) == 0,"The existing shadow ray must occlude primary directional radiance.");
        std::cout<<"PASS: directional direct light is combined with the other lights using the primary shadow result.\n";
        settings.IrradianceR = 0;

        for (size_t i=0; i<Count; ++i) cuda.Host[i]=probes[0];
        Upload(cuda);
        settings.SamplesPerPixel=1; settings.MaxBounces=1;
        pass.LaunchIndirect(cuda.Input,shadow,settings);
        const auto indirect=Read(cuda,pass);
        std::vector<IndirectSampleDebug> debug(Count);
        CheckCuda(cuMemcpyDtoH(debug.data(),pass.GetDeviceIndirectDebug(),Count*sizeof(IndirectSampleDebug)),"cuMemcpyDtoH(light test hits)");
        double indirectPanelSum=0,indirectPanelReference=0;
        bool weightedLightSample=false, bsdfConnection=false;
        for (size_t i=0; i<Count; ++i)
        {
            // From the central probe, a single unweighted panel sample contributes
            // between 4/(3*pi) at a corner and 3/pi at the center.
            const auto &primary = indirect[ShadowedDirectPlane*Count+i];
            weightedLightSample |= primary.G < 4/(3*Pi)-1e-5;
            bsdfConnection |= primary.G > 3/Pi+1e-5;
            const auto &hit=debug[i].Hit;
            double expectedPoint=0;
            if (hit.Valid && hit.FrontFace && hit.PositionY>3)
            {
                const double x=hit.PositionX,z=hit.PositionZ,r2=x*x+z*z+4;
                expectedPoint=32/(Pi*r2*std::sqrt(r2));
                indirectPanelReference+=PanelIntegral({x,hit.PositionY,z},24);
            }
            Require(std::abs(indirect[i].R-expectedPoint)<2e-6 && indirect[i].G==0,
                "Analytic point lighting at the secondary hit differs from OptiX.");
            indirectPanelSum+=indirect[i].B;
        }
        Require(weightedLightSample && bsdfConnection,
            "Panel samples must include both PDF-weighted light samples and BSDF connections.");
        Require(indirectPanelReference>0 && std::abs(indirectPanelSum/indirectPanelReference-1)<0.025,
            "Indirect panel irradiance disagrees with the independent quadrature.");
        std::cout<<"PASS: point and panel after one bounce. Indirect panel mean "<<indirectPanelSum/Count
            <<" vs quadrature "<<indirectPanelReference/Count<<".\n";
    }
}
int main(int argc,char **argv)
{
    try
    {
        Require(argc==1 || (argc==2 && std::string(argv[1])=="--samples"),"Usage: HybridTracerIndirectTest [--samples]");
        DX12Context dx; dx.InitializeHeadless(); Cuda cuda; cuda.Initialize(dx.GetDevice());
        std::ofstream csv;
        if (argc==2) { csv.open("IndirectLightingSamples.csv"); Require(bool(csv),"Cannot open indirect samples.");
            csv<<"seed,pixel,hit,object,visibility,r,g,b,cpu_r,cpu_g,cpu_b\n"; }
        DefaultScene(dx.GetDevice(),cuda,csv ? &csv:nullptr); AnalyticPlane(dx.GetDevice(),cuda);
        AnalyticTwoBounces(dx.GetDevice(),cuda);
        AnalyticMirror(dx.GetDevice(),cuda);
        AnalyticDielectric(dx.GetDevice(),cuda);
        AnalyticAdditionalLights(dx.GetDevice(),cuda);
        if (csv) { csv.flush(); Require(bool(csv),"Cannot flush indirect samples."); }
        std::cout<<"PASS: diffuse transport through two bounces, material weights, secondary shadows, miss/black/zero-light, seeds and SPP normalization.\n";
        return 0;
    }
    catch (const std::exception &error) { std::cerr<<"FAIL: "<<error.what()<<'\n'; return 1; }
}


