#pragma once
#include <optix.h>
#include "SurfaceInput.h"
#include "OptixSceneData.h"
#include "SurfaceHit.h"
#include "IndirectLighting.h"

struct ShadowResult
{
    float Visibility;             // 1 = miss/open, 0 = blocked or invalid background.
    unsigned int Blocker;         // SceneObject index + 1; 0 = no blocker.
    float HitDistance;            // From the offset ray origin; 0 for miss/background.
    unsigned int Valid;           // Copied from surface validity, not inferred from visibility.
};
struct ShadowSettings
{
    float LightX, LightY, LightZ; // Unit world direction FROM surface TO directional light.
    float NormalOffset;
    float TMin, TMax;
};

enum class TraceLightKind : unsigned int { Directional, Point, Rectangle };
constexpr unsigned int MaxAdditionalLights = 16;
struct TraceLight
{
    float PositionOrDirection[3];
    float Emission[3];
    float HalfU[3], HalfV[3];
    float Normal[3];
    float Area;
    TraceLightKind Kind;
};

struct CameraSubpathTarget
{
    unsigned int X, Y, SampleIndex; // Top-left origin and zero-based sample index.
};

struct SubpathVertex
{
    HybridBSDF::Vector3 Position;
    HybridBSDF::Vector3 GeometricNormal; // World-space triangle winding, before face orientation.
    HybridBSDF::Vector3 ShadingNormal;   // The normal supplied to the PT BSDF when sampled.
    HybridBSDF::Vector3 DirectionToPrevious;
    HybridBSDF::Vector3 Throughput;     // On arrival, before this vertex's BSDF sample weight.
    HybridBSDF::Vector3 SampleDirection;
    HybridBSDF::Vector3 SampleWeight;
    float SamplePdf;                    // At this vertex, conditional on DirectionToPrevious.
    unsigned int MaterialIndex, PrimitiveIndex, FrontFace;
    HybridBSDF::SampleMeasure Measure;  // Solid angle density, discrete probability mass, or no sample.
    HybridBSDF::ScatterEvent Event;
    float ReversePdf;                  // Toward the previous vertex given this vertex's continuation direction.
    HybridBSDF::SampleMeasure ReverseMeasure;
};

struct CameraSubpath
{
    SubpathVertex Vertices[MaxIndirectBounces + 1];
    unsigned int VertexCount, Seed, SampleIndex, MaxBounces;
};

constexpr unsigned int LightSubpathMaxScatters = 2;
struct LightSubpathEmitter
{
    HybridBSDF::Vector3 Position, Normal, Direction, Throughput;
    float SelectionPdf, PositionPdf, DirectionPdf;
    unsigned int LightIndex;
    TraceLightKind Kind;
};

struct LightSubpath
{
    LightSubpathEmitter Emitter; // SelectionPdf == 0 when the scene has no supported emitter.
    SubpathVertex Surfaces[LightSubpathMaxScatters + 1];
    unsigned int SurfaceCount, ScatterCount;
};

#ifdef BDPT_COMPACT_PATHS
// Full-frame paths need transport state only. Diagnostic records retain the host ABI.
struct BdptVertex
{
    HybridBSDF::Vector3 Position, GeometricNormal, ShadingNormal, DirectionToPrevious;
    HybridBSDF::Vector3 Throughput, SampleDirection, SampleWeight;
    float SamplePdf;
    unsigned int MaterialIndex;
    unsigned int FrontFace : 1;
    HybridBSDF::SampleMeasure Measure : 2;
    HybridBSDF::ScatterEvent Event : 1;
};
struct BdptCameraPath
{
    BdptVertex Vertices[MaxIndirectBounces + 1];
    unsigned int VertexCount, MaxBounces;
};
struct BdptLightPath
{
    LightSubpathEmitter Emitter;
    BdptVertex Surfaces[LightSubpathMaxScatters + 1];
    unsigned int SurfaceCount;
};
static_assert(sizeof(BdptVertex) < sizeof(SubpathVertex), "Transport vertex must be smaller than its diagnostic record");
#else
using BdptVertex = SubpathVertex;
using BdptCameraPath = CameraSubpath;
using BdptLightPath = LightSubpath;
#endif

constexpr unsigned int MaxBdptLightVertices = LightSubpathMaxScatters + 2;
constexpr unsigned int MaxBdptConnections = (MaxIndirectBounces + 1)*(MaxBdptLightVertices + 1);
enum class BdptConnectionState : unsigned int { Infeasible, Occluded, Visible };

struct BdptConnection
{
    double StrategyPdfs[MaxBdptLightVertices + 1]; // Full path proposal density for each light prefix length s.
    HybridBSDF::Vector3 Unweighted, Weighted;
    float MisWeight;
    unsigned int S, T; // T counts camera-side vertices after the fixed primary ray, including an emitter hit for s=0.
    BdptConnectionState State;
};

struct BdptConnectionSet
{
    BdptConnection Connections[MaxBdptConnections];
    HybridBSDF::Vector3 Sum;
    unsigned int Count;
};

struct OptixTraceLaunchParams
{
    const SurfaceInput *Surfaces;
    ShadowResult *Output;
    OptixTraversableHandle Gas;
    unsigned int Width, Height;
    ShadowSettings Settings;
    const SurfaceRay *QueryRays;  // Non-null selects independent surface-query mode.
    SurfaceHit *QueryHits;
    IndirectLighting *IndirectOutput;
    IndirectSampleDebug *IndirectDebug;
    IndirectSettings Indirect;
    unsigned int AdditionalLightCount;
    TraceLight AdditionalLights[MaxAdditionalLights];
    const TraceMaterial *Materials; // Indexed by the same zero-based index as the GAS/SBT objects.
    unsigned int MaterialCount;
    CameraSubpath *CameraPath;      // One selected pixel and sample in the recording module.
    unsigned int CameraPathPixel, CameraPathSample;
    LightSubpath *LightPath;
    BdptConnectionSet *BdptOutput;
    HybridBSDF::Vector3 BdptRasterNormal;
    const unsigned int *PrimitiveKeys;
    const SceneHitData *PrimaryGeometry;
    unsigned int SampleBase, BatchSamples, TileY, TilePixels;
};
static_assert(sizeof(ShadowResult) == 16, "ShadowResult ABI");
static_assert(sizeof(ShadowSettings) == 24, "ShadowSettings ABI");
static_assert(sizeof(TraceLight) == 68, "TraceLight ABI");
static_assert(sizeof(SubpathVertex) == 116, "SubpathVertex ABI");
static_assert(sizeof(CameraSubpath) == 1060, "CameraSubpath ABI");
static_assert(sizeof(LightSubpathEmitter) == 68 && sizeof(LightSubpath) == 424, "LightSubpath ABI");
static_assert(sizeof(BdptConnection) == 80 && sizeof(BdptConnectionSet) == 3616, "BDPT connection ABI");
static_assert(sizeof(OptixTraceLaunchParams) == 1312, "OptixTraceLaunchParams ABI");
