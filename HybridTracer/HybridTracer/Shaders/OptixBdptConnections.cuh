#pragma once

namespace HybridBdpt
{
    using namespace HybridBSDF;
    using HybridIndirect::Offset;
    using HybridIndirect::ReadVector;

    constexpr unsigned int MaxPathVertices = MaxIndirectBounces + 1 + MaxBdptLightVertices;

    __device__ __forceinline__ Vector3 Difference(Vector3 to, Vector3 from)
    { return {to.X-from.X,to.Y-from.Y,to.Z-from.Z}; }

    __device__ __forceinline__ Vector3 Product(Vector3 a, Vector3 b)
    { return {a.X*b.X,a.Y*b.Y,a.Z*b.Z}; }

    __device__ __forceinline__ Vector3 OrientedNormal(const BdptVertex &vertex)
    { return vertex.FrontFace ? vertex.GeometricNormal : Scale(vertex.GeometricNormal,-1); }

    __device__ __forceinline__ bool Connectible(const BdptVertex &vertex)
    {
        return vertex.MaterialIndex < params.MaterialCount &&
            (vertex.FrontFace || params.Materials[vertex.MaterialIndex].TwoSided) &&
            HasContinuousLobes(params.Materials[vertex.MaterialIndex].Bsdf);
    }

    __device__ __forceinline__ bool OnReflectingSide(const BdptVertex &v, Vector3 wi, Vector3 wo)
    {
        const auto ng = OrientedNormal(v);
        return Dot(ng,wi) > 0 && Dot(ng,wo) > 0;
    }

    __device__ __forceinline__ bool Visible(Vector3 a, Vector3 normalA, Vector3 b, Vector3 normalB)
    {
        const auto &settings = params.Settings;
        const auto origin = Offset(a,normalA,settings.NormalOffset);
        const auto target = Offset(b,normalB,settings.NormalOffset);
        const Vector3 segment = {target.x-origin.x,target.y-origin.y,target.z-origin.z};
        const float distance = sqrtf(Dot(segment,segment));
        if (distance <= 2*settings.TMin || distance-settings.TMin > settings.TMax) return false;
        return HybridIndirect::VisibleFrom(origin,Scale(segment,1/distance),settings.TMin,distance-settings.TMin);
    }

    struct CompletePath
    {
#ifdef BDPT_COMPACT_PATHS
        const BdptCameraPath *Camera;
        const BdptLightPath *Light;
        unsigned int CameraSurfaces, LightCount;
        Vector3 Connection;
#else
        const BdptVertex *Surfaces[MaxPathVertices-1]; // Camera order from the fixed raster hit.
        Vector3 Directions[MaxPathVertices-1];           // From each vertex to its successor, including the connection.
#endif
        Vector3 EmitterPosition;
        unsigned int Count;
    };

    __device__ __forceinline__ const BdptVertex &Surface(const CompletePath &path, unsigned int i)
    {
#ifdef BDPT_COMPACT_PATHS
        return i < path.CameraSurfaces ? path.Camera->Vertices[i] : path.Light->Surfaces[path.Count-i-2];
#else
        return *path.Surfaces[i];
#endif
    }

    __device__ __forceinline__ Vector3 Direction(const CompletePath &path, unsigned int i)
    {
#ifdef BDPT_COMPACT_PATHS
        if (i < path.CameraSurfaces)
            return i+1 < path.CameraSurfaces || path.LightCount == 0 ? path.Camera->Vertices[i].SampleDirection : path.Connection;
        const auto index = path.Count-i-2;
        return Scale(index == 0 ? path.Light->Emitter.Direction : path.Light->Surfaces[index-1].SampleDirection,-1);
#else
        return path.Directions[i];
#endif
    }

    __device__ __forceinline__ Vector3 Position(const CompletePath &path, unsigned int i)
    { return i+1 == path.Count ? path.EmitterPosition : Surface(path,i).Position; }

    __device__ __forceinline__ void Complete(CompletePath &path, const BdptCameraPath &camera, const BdptLightPath &light,
        unsigned int t, unsigned int s, Vector3 connection, Vector3 emitterPosition)
    {
        const bool emitterHit = s == 0;
        const auto cameraSurfaces = emitterHit ? t-1 : t;
        path.Count = t+s;
        path.EmitterPosition = emitterPosition;
#ifdef BDPT_COMPACT_PATHS
        path.Camera = &camera;
        path.Light = &light;
        path.CameraSurfaces = cameraSurfaces;
        path.LightCount = s;
        path.Connection = connection;
#else
        for (unsigned int j = 0; j < cameraSurfaces; ++j)
        {
            path.Surfaces[j] = &camera.Vertices[j];
            path.Directions[j] = j+1 < cameraSurfaces || emitterHit ? camera.Vertices[j].SampleDirection : connection;
        }
        for (unsigned int j = 1; j < s; ++j)
        {
            const unsigned int index = s-j-1;
            path.Surfaces[t+j-1] = &light.Surfaces[index];
            path.Directions[t+j-1] = index == 0 ? Scale(light.Emitter.Direction,-1) :
                Scale(light.Surfaces[index-1].SampleDirection,-1);
        }
#endif
    }

    __device__ __forceinline__ double AreaDensity(float pdf, const CompletePath &path, unsigned int from,
        unsigned int to, const LightSubpathEmitter &emitter)
    {
        const auto step = Difference(Position(path,to),Position(path,from));
        const float distanceSquared = Dot(step,step);
        if (!(distanceSquared > 0)) return 0;
        const auto ng = to+1 == path.Count ? emitter.Normal : Surface(path,to).GeometricNormal;
        return double(pdf)*fabsf(Dot(ng,step))*rsqrtf(distanceSquared)/distanceSquared;
    }

    __device__ __forceinline__ double SurfaceDensity(const CompletePath &path, unsigned int from, bool cameraDirection,
        unsigned int currentS, unsigned int currentT, const LightSubpathEmitter &emitter)
    {
        const auto &v = Surface(path,from);
        if (v.MaterialIndex >= params.MaterialCount) return 0;
        const auto &mat = params.Materials[v.MaterialIndex];
        if (!v.FrontFace && !mat.TwoSided) return 0;
        // A realized delta event constrains a direction. Its reciprocal probability mass carries no area Jacobian.
        if (!HasContinuousLobes(mat.Bsdf)) return v.Measure == SampleMeasure::Discrete ? v.SamplePdf : 0;

        const Vector3 previous = from == 0 ? v.DirectionToPrevious : Scale(Direction(path,from-1),-1);
        const Vector3 next = Direction(path,from);
        if (!OnReflectingSide(v,previous,next)) return 0;
        const bool fromRecordedWalk = cameraDirection ? currentS == 0 || from+1 < currentT : from > currentT;
        const float pdf = fromRecordedWalk ? v.SamplePdf :
            Pdf(mat.Bsdf,v.ShadingNormal,cameraDirection ? next : previous,cameraDirection ? previous : next);
        return AreaDensity(pdf,path,from,cameraDirection ? from+1 : from-1,emitter);
    }

    __device__ __forceinline__ void EvaluateStrategyPdfs(BdptConnection &connection, const CompletePath &path,
        const LightSubpathEmitter &emitter, unsigned int cameraLimit, bool frame)
    {
        double eyePrefix[MaxPathVertices+1] = {};
        double lightPrefix[MaxBdptLightVertices+1] = {};
        const unsigned int count = path.Count;
        eyePrefix[1] = 1; // Condition on the common raster hit, without a camera-connection technique.
        for (unsigned int t = 2; t <= count && t-1 <= cameraLimit+unsigned(frame); ++t)
            eyePrefix[t] = eyePrefix[t-1]*SurfaceDensity(path,t-2,true,connection.S,connection.T,emitter);

        lightPrefix[0] = 1;
        lightPrefix[1] = emitter.PositionPdf;
        const unsigned int maxS = min(MaxBdptLightVertices,count-1);
        if (maxS >= 2)
        {
            const auto towardSurface = Scale(Direction(path,count-2),-1);
            const float pdf = connection.S >= 2 ? emitter.DirectionPdf : emitter.Kind == TraceLightKind::Point ? InvPi/4 :
                fmaxf(0,Dot(emitter.Normal,towardSurface))*InvPi;
            lightPrefix[2] = lightPrefix[1]*AreaDensity(pdf,path,count-1,count-2,emitter);
            for (unsigned int s = 3; s <= maxS; ++s)
                lightPrefix[s] = lightPrefix[s-1]*SurfaceDensity(path,count-s+1,false,connection.S,connection.T,emitter);
        }

        double total = 0;
        for (unsigned int s = 0; s <= maxS; ++s)
        {
            const auto t = count-s;
            if (s > 0 && t-1 > cameraLimit) continue;
            if (s == 0 ? emitter.Kind == TraceLightKind::Point :
                !Connectible(Surface(path,t-1)) || (s > 1 && !Connectible(Surface(path,t)))) continue;
            // The emitter index is sampled jointly for every strategy, including BSDF hits on that emitter.
            const double pdf = emitter.SelectionPdf*eyePrefix[t]*lightPrefix[s];
            connection.StrategyPdfs[s] = pdf;
            total += pdf;
        }
        if (total > 0 && isfinite(total)) connection.MisWeight = float(connection.StrategyPdfs[connection.S]/total);
    }

    __device__ __forceinline__ bool Nonzero(Vector3 value)
    {
        return isfinite(value.X) && isfinite(value.Y) && isfinite(value.Z) && (value.X > 0 || value.Y > 0 || value.Z > 0);
    }

    __device__ __forceinline__ void Finish(BdptConnection &connection, const CompletePath &path,
        const LightSubpathEmitter &emitter, unsigned int cameraLimit, bool frame, Vector3 value, bool visible)
    {
        if (!Nonzero(value)) return;
        EvaluateStrategyPdfs(connection,path,emitter,cameraLimit,frame);
        if (!(connection.MisWeight > 0)) return;
        connection.Unweighted = value;
        connection.State = visible ? BdptConnectionState::Visible : BdptConnectionState::Occluded;
        if (!visible) return;
        connection.Weighted = Scale(value,connection.MisWeight);
    }

    __device__ __forceinline__ void Connect(BdptConnection &record, const BdptCameraPath &camera,
        const BdptLightPath &light, unsigned int s, unsigned int t, bool frame)
    {
        record.S = s;
        record.T = t;
        const auto &c = camera.Vertices[t-1];
        if (!Connectible(c)) return;
        const auto &e = light.Emitter;
        const auto *l = s == 1 ? nullptr : &light.Surfaces[s-2];
        const auto endpoint = l ? l->Position : e.Position;
        const auto segment = Difference(endpoint,c.Position);
        const float distanceSquared = Dot(segment,segment);
        if (!(distanceSquared > 0)) return;
        const auto wi = Scale(segment,rsqrtf(distanceSquared));
        const auto fromCamera = Scale(wi,-1);
        if (!OnReflectingSide(c,wi,c.DirectionToPrevious)) return;
        const auto fc = Eval(params.Materials[c.MaterialIndex].Bsdf,c.ShadingNormal,wi,c.DirectionToPrevious);
        const float cameraCosine = Dot(c.ShadingNormal,wi);
        if (!(cameraCosine > 0) || !Nonzero(fc)) return;
        Vector3 lightValue, lightNormal;
        float lightCosine;
        if (l)
        {
            if (!Connectible(*l) || !OnReflectingSide(*l,fromCamera,l->DirectionToPrevious)) return;
            lightNormal = OrientedNormal(*l);
            lightCosine = Dot(l->ShadingNormal,fromCamera);
            if (!(lightCosine > 0)) return;
            const auto fl = Eval(params.Materials[l->MaterialIndex].Bsdf,l->ShadingNormal,fromCamera,l->DirectionToPrevious);
            const float correction = fabsf(Dot(l->DirectionToPrevious,l->ShadingNormal)*Dot(fromCamera,lightNormal)/
                (Dot(l->DirectionToPrevious,lightNormal)*lightCosine));
            lightValue = Scale(Product(l->Throughput,fl),correction);
        }
        else
        {
            lightNormal = e.Normal;
            lightCosine = e.Kind == TraceLightKind::Point ? 1 : Dot(lightNormal,fromCamera);
            if (!(lightCosine > 0)) return;
            lightValue = Scale(ReadVector(params.AdditionalLights[e.LightIndex].Emission),1/(e.SelectionPdf*e.PositionPdf));
        }
        const auto value = Scale(Product(Product(c.Throughput,fc),lightValue),cameraCosine*lightCosine/distanceSquared);
#ifdef BDPT_SKIP_OCCLUDED
        const bool visible = Nonzero(value) && Visible(c.Position,OrientedNormal(c),endpoint,lightNormal);
        if (frame && !visible) return;
#endif
        CompletePath path = {};
        Complete(path,camera,light,t,s,wi,e.Position);
#ifndef BDPT_SKIP_OCCLUDED
        const bool visible = Nonzero(value) && Visible(c.Position,OrientedNormal(c),endpoint,lightNormal);
#endif
        Finish(record,path,e,camera.MaxBounces,frame,value,visible);
    }

    __device__ __forceinline__ bool HitEmitter(BdptConnection &record, const BdptCameraPath &camera,
        const BdptLightPath &light, unsigned int cameraVertex, bool frame)
    {
        const auto &e = light.Emitter;
        const auto &emitter = params.AdditionalLights[e.LightIndex];
        const auto &c = camera.Vertices[cameraVertex];
        if (c.Measure == SampleMeasure::Invalid || c.MaterialIndex >= params.MaterialCount) return false;
        const auto wi = c.SampleDirection;
        const auto ng = OrientedNormal(c);
        const auto side = c.Event == ScatterEvent::Transmission ? Scale(ng,-1) : ng;
        const float cosine = -Dot(e.Normal,wi);
        if (!(cosine > 0 && Dot(side,wi) > 0)) return false;
        const auto center = ReadVector(emitter.PositionOrDirection);
        const float distance = Dot(Difference(c.Position,center),e.Normal)/cosine;
        if (!(distance > 0)) return false;
        const auto step = Scale(wi,distance);
        const Vector3 hit = {c.Position.X+step.X,c.Position.Y+step.Y,c.Position.Z+step.Z};
        const auto relative = Difference(hit,center);
        const auto u = ReadVector(emitter.HalfU), v = ReadVector(emitter.HalfV);
        if (fabsf(Dot(relative,u)) > Dot(u,u) || fabsf(Dot(relative,v)) > Dot(v,v)) return false;

        record.T = cameraVertex+2;
#ifdef BDPT_SKIP_OCCLUDED
        const auto value = Scale(Product(Product(c.Throughput,c.SampleWeight),ReadVector(emitter.Emission)),1/e.SelectionPdf);
        const bool visible = Nonzero(value) && Visible(c.Position,side,hit,e.Normal);
        if (frame && !visible) return true;
#endif
        CompletePath path = {};
        Complete(path,camera,light,record.T,0,wi,hit);
#ifndef BDPT_SKIP_OCCLUDED
        const auto value = Scale(Product(Product(c.Throughput,c.SampleWeight),ReadVector(emitter.Emission)),1/e.SelectionPdf);
        const bool visible = Nonzero(value) && Visible(c.Position,side,hit,e.Normal);
#endif
        Finish(record,path,e,camera.MaxBounces,frame,value,visible);
        return true;
    }

    __device__ __forceinline__ void Add(BdptConnectionSet *capture, Vector3 &direct, Vector3 &indirect,
        const BdptConnection &record)
    {
        auto &sum = record.T+record.S <= 2 ? direct : indirect;
        sum.X += record.Weighted.X;
        sum.Y += record.Weighted.Y;
        sum.Z += record.Weighted.Z;
        if (capture)
        {
            capture->Connections[capture->Count++] = record;
            capture->Sum.X += record.Weighted.X;
            capture->Sum.Y += record.Weighted.Y;
            capture->Sum.Z += record.Weighted.Z;
        }
    }

    __device__ __forceinline__ void Evaluate(const BdptCameraPath &camera, const BdptLightPath &light,
        Vector3 &direct, Vector3 &indirect, bool frame, BdptConnectionSet *capture = nullptr)
    {
        if (!camera.VertexCount || !(light.Emitter.SelectionPdf > 0)) return;
        const bool area = light.Emitter.Kind == TraceLightKind::Rectangle;
        // A directly visible mesh emitter is already the fixed first surface.
        const auto &primary = camera.Vertices[0];
        if (area && primary.MaterialIndex < params.MaterialCount &&
            params.Materials[primary.MaterialIndex].EmitterLight == light.Emitter.LightIndex+1 &&
            Dot(light.Emitter.Normal,primary.DirectionToPrevious) > 0)
        {
            BdptConnection record = {};
            record.T = 1;
            record.State = BdptConnectionState::Visible;
            record.StrategyPdfs[0] = light.Emitter.SelectionPdf;
            record.MisWeight = 1;
            record.Weighted = record.Unweighted = Scale(ReadVector(params.AdditionalLights[light.Emitter.LightIndex].Emission),
                1/light.Emitter.SelectionPdf);
            Add(capture,direct,indirect,record);
        }
        for (unsigned int t = 1; t <= camera.VertexCount; ++t)
        {
            BdptConnection record = {};
            if (area && t <= camera.MaxBounces+unsigned(frame) && HitEmitter(record,camera,light,t-1,frame))
                Add(capture,direct,indirect,record);
            const auto maxS = frame ? min(light.SurfaceCount+1,camera.MaxBounces+2-t) : light.SurfaceCount+1;
            for (unsigned int s = 1; s <= maxS; ++s)
            {
                record = {};
                Connect(record,camera,light,s,t,frame);
                Add(capture,direct,indirect,record);
            }
        }
    }

#ifdef RECORD_CAMERA_SUBPATH
    __device__ __forceinline__ void Record()
    {
        auto &camera = *params.CameraPath;
        camera.Vertices[0].GeometricNormal = params.BdptRasterNormal;
        *params.BdptOutput = {};
        Vector3 direct = {}, indirect = {};
        Evaluate(camera,*params.LightPath,direct,indirect,false,params.BdptOutput);
    }
#endif

#ifdef RENDER_BDPT_FRAME
    __device__ __forceinline__ void TraceCamera(BdptCameraPath &path, unsigned int pixel, unsigned int sampleIndex,
        const BdptVertex &primary)
    {
        path = {};
        path.Vertices[0] = primary;
        path.VertexCount = 1;
        path.MaxBounces = params.Indirect.MaxBounces;
        const auto &settings = params.Settings;
        for (unsigned int bounce = 0; bounce <= path.MaxBounces; ++bounce)
        {
            auto &v = path.Vertices[bounce];
            const auto &material = params.Materials[v.MaterialIndex];
            if (!v.FrontFace && !material.TwoSided) break;
            const auto ng = OrientedNormal(v);
            const auto wo = v.DirectionToPrevious;
            if (!(Dot(ng,wo) > 0)) break;
            const auto sample = HybridIndirect::SampleVertex(pixel,sampleIndex,bounce,material.Bsdf,v.ShadingNormal,wo,v.FrontFace != 0);
            if (sample.Measure == SampleMeasure::Invalid) break;
            const auto side = sample.Event == ScatterEvent::Transmission ? Scale(ng,-1) : ng;
            if (!(Dot(side,sample.Direction) > 0)) break;
            HybridIndirect::RecordScatter(v,sample);
            // At the terminal surface this sample can hit an emitter, without extending the scattering depth.
            if (bounce == path.MaxBounces) break;
            const auto throughput = Product(v.Throughput,sample.Weight);
            if (!Nonzero(throughput)) break;
            const auto origin = Offset(v.Position,side,settings.NormalOffset);
            const auto d = sample.Direction;
            unsigned int blocker = 0, distance = 0;
            optixTrace(params.Gas,origin,make_float3(d.X,d.Y,d.Z),settings.TMin,settings.TMax,
                0.0f,OptixVisibilityMask(255),OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,blocker,distance);
            const auto hit = HybridTrace::HitIndex(pixel);
            if (!blocker || !params.QueryHits[hit].Valid) break;
            HybridIndirect::RecordHit(path.Vertices[path.VertexCount++],params.QueryHits[hit],d,throughput);
        }
    }

    __device__ __forceinline__ void Render(unsigned int pixel)
    {
        const auto input = params.Surfaces[pixel];
        const bool valid = input.Position.Valid == 1;
        Vector3 direct = {}, indirect = {};
        if (valid)
        {
            const auto object = SurfaceObjectId(input.ObjectKey);
            const auto primitive = params.PrimitiveKeys[pixel];
            if (object && object <= params.MaterialCount && primitive &&
                primitive <= params.PrimaryGeometry[object-1].TriangleCount)
            {
                const auto &geom = params.PrimaryGeometry[object-1];
                const auto triangle = geom.Indices[primitive-1];
                const auto a = geom.Vertices[triangle.X], b = geom.Vertices[triangle.Y], c = geom.Vertices[triangle.Z];
                BdptVertex primary = {};
                primary.GeometricNormal = Normalize(Cross({b.X-a.X,b.Y-a.Y,b.Z-a.Z},{c.X-a.X,c.Y-a.Y,c.Z-a.Z}));
                primary.ShadingNormal = {input.NormalX,input.NormalY,input.NormalZ};
                primary.Position = {input.Position.X,input.Position.Y,input.Position.Z};
                primary.MaterialIndex = object-1;
#ifndef BDPT_COMPACT_PATHS
                primary.PrimitiveIndex = primitive-1;
#endif
                primary.FrontFace = (input.ObjectKey & 1u) == 0;
                const auto ng = OrientedNormal(primary);
                if (Dot(primary.ShadingNormal,ng) < 0) primary.ShadingNormal = Scale(primary.ShadingNormal,-1);
                primary.DirectionToPrevious = Normalize(Difference({params.Indirect.CameraX,params.Indirect.CameraY,
                    params.Indirect.CameraZ},primary.Position));
                primary.Throughput = {1,1,1};
                for (unsigned int sample = HybridTrace::SampleBegin();
                    sample < HybridTrace::SampleEnd(params.Indirect.SamplesPerPixel); ++sample)
                {
                    BdptCameraPath camera;
                    BdptLightPath light;
                    TraceCamera(camera,pixel,sample,primary);
                    HybridLightPath::Trace(light,pixel,sample,min(LightSubpathMaxScatters+1,params.Indirect.MaxBounces));
                    Evaluate(camera,light,direct,indirect,true);
                }
#ifndef TRACE_SAMPLE_LANES
                const float invSpp = 1.f/params.Indirect.SamplesPerPixel;
                direct = Scale(direct,invSpp);
                indirect = Scale(indirect,invSpp);
#endif
            }
        }
        if (HybridTrace::SampleBegin() == 0) params.Output[pixel] = {valid ? 1.f : 0.f,0,0,valid};
        params.IndirectOutput[HybridTrace::LightingIndex(pixel,0)] = {indirect.X,indirect.Y,indirect.Z,valid};
        const IndirectLighting directResult = {direct.X,direct.Y,direct.Z,valid};
        params.IndirectOutput[HybridTrace::LightingIndex(pixel,UnshadowedDirectPlane)] = directResult;
        params.IndirectOutput[HybridTrace::LightingIndex(pixel,ShadowedDirectPlane)] = directResult;
    }
#endif
}
