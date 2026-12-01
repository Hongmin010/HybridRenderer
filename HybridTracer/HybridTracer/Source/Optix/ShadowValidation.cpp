#include "ShadowValidation.h"
#include "Scene/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace DirectX;

namespace
{
    struct Point
    {
        double X, Y, Z;
        Point operator-(Point b) const { return {X-b.X,Y-b.Y,Z-b.Z}; }
    };
    double Dot(Point a, Point b) { return a.X*b.X+a.Y*b.Y+a.Z*b.Z; }
    Point Cross(Point a, Point b) { return {a.Y*b.Z-a.Z*b.Y,a.Z*b.X-a.X*b.Z,a.X*b.Y-a.Y*b.X}; }
    struct Triangle { Point A,B,C; unsigned int Object; };
    std::vector<Triangle> GetTriangles(const Scene &scene)
    {
        std::vector<Triangle> triangles;
        const auto &objects = scene.GetObjects();
        for (size_t i = 0; i < objects.size(); ++i)
        {
            const auto &object = objects[i];
            XMFLOAT4X4 m;
            XMStoreFloat4x4(&m, object.ObjectTransform.GetWorldMatrix());
            const auto &vertices = object.MeshData->GetVertices();
            const auto &indices = object.MeshData->GetIndices();
            const auto transform = [&](MeshIndex index)
            {
                const auto &v = vertices[index].Position;
                // Independent scalar transform of the original mesh; no GAS buffer readback.
                return Point{double(v.x)*m._11+double(v.y)*m._21+double(v.z)*m._31+m._41,
                    double(v.x)*m._12+double(v.y)*m._22+double(v.z)*m._32+m._42,
                    double(v.x)*m._13+double(v.y)*m._23+double(v.z)*m._33+m._43};
            };
            for (size_t j = 0; j < indices.size(); j += 3)
                triangles.push_back({transform(indices[j]),transform(indices[j+1]),transform(indices[j+2]),static_cast<unsigned int>(i)});
        }
        return triangles;
    }
    double Intersect(Point origin, Point direction, const Triangle &triangle, const ShadowSettings &settings,
        bool *nearEdge = nullptr)
    {
        const auto e1 = triangle.B-triangle.A, e2 = triangle.C-triangle.A;
        const auto h = Cross(direction, e2);
        const double determinant = Dot(e1,h);
        if (std::abs(determinant) < 1e-12) return std::numeric_limits<double>::infinity();
        const auto s = origin-triangle.A;
        const double u = Dot(s,h)/determinant;
        if (!nearEdge && (u < 0 || u > 1)) return std::numeric_limits<double>::infinity();
        const auto q = Cross(s,e1);
        const double v = Dot(direction,q)/determinant;
        if (!nearEdge && (v < 0 || u+v > 1)) return std::numeric_limits<double>::infinity();
        const double t = Dot(e2,q)/determinant;
        if (t < settings.TMin || t > settings.TMax) return std::numeric_limits<double>::infinity();
        if (nearEdge)
        {
            // A grazing ray can land on either side of an edge within float32 world-coordinate rounding.
            // Convert the signed barycentrics to distances from the three supporting edges.
            const auto cross = Cross(e1,e2), e3 = e2-e1;
            const double area2 = std::sqrt(Dot(cross,cross));
            const double minEdgeDistance = std::min({u*area2/std::sqrt(Dot(e2,e2)),
                v*area2/std::sqrt(Dot(e1,e1)),(1-u-v)*area2/std::sqrt(Dot(e3,e3))});
            const double scale = std::max({1.0,t,std::abs(origin.X),std::abs(origin.Y),std::abs(origin.Z),
                std::abs(triangle.A.X),std::abs(triangle.A.Y),std::abs(triangle.A.Z)});
            const double edgeError = 8*std::numeric_limits<float>::epsilon()*scale;
            if (minEdgeDistance < -edgeError) return std::numeric_limits<double>::infinity();
            *nearEdge = minEdgeDistance <= edgeError;
        }
        return t;
    }
    bool AgreesAwayFromEdges(const std::vector<Triangle> &triangles, Point origin, Point direction,
        const ShadowSettings &settings, const ShadowResult &result)
    {
        bool matched = result.Visibility != 0;
        for (const auto &triangle : triangles)
        {
            bool nearEdge = false;
            const double t = Intersect(origin,direction,triangle,settings,&nearEdge);
            if (!std::isfinite(t)) continue;
            const double tolerance = 0.00005*std::max(1.0,t);
            if (!nearEdge && (result.Visibility != 0 || t+tolerance < result.HitDistance)) return false;
            if (result.Blocker == triangle.Object+1 && std::abs(result.HitDistance-t) <= tolerance)
                matched = true;
        }
        return matched;
    }
    void Fail(unsigned int frame, unsigned int x, unsigned int y, const std::string &reason)
    {
        std::ostringstream message;
        message << "Shadow frame " << frame << " pixel(" << x << ',' << y << "): " << reason;
        throw std::runtime_error(message.str());
    }
}

void ValidateShadowResults(const ShadowResult *results, const SurfaceInput *surfaces,
    const Scene &scene, const ShadowSettings &settings, unsigned int width, unsigned int height,
    unsigned int frame, std::ostream *samples, bool checkFixture)
{
    const auto triangles = GetTriangles(scene);
    const Point direction = {settings.LightX,settings.LightY,settings.LightZ};
    size_t background = 0, hits = 0, misses = 0, floorShadow = 0, edgeCases = 0;
    std::vector<size_t> blockers(scene.GetObjects().size(),0);
    std::vector<bool> recorded(scene.GetObjects().size()+2,false);
    double maxDistanceError = 0;
    for (unsigned int y = 0; y < height; ++y)
    {
        for (unsigned int x = 0; x < width; ++x)
        {
            const size_t i = static_cast<size_t>(y)*width+x;
            const auto &s = surfaces[i];
            const auto &r = results[i];
            unsigned int category = 0;
            double nearest = std::numeric_limits<double>::infinity();
            if (s.Position.Valid == 0)
            {
                ++background;
                if (r.Valid || r.Visibility != 0 || r.Blocker || r.HitDistance != 0)
                    Fail(frame,x,y,"Background must be zero and untraced.");
            }
            else
            {
                if (r.Valid != 1 || (r.Visibility != 0 && r.Visibility != 1) || !std::isfinite(r.HitDistance))
                    Fail(frame,x,y,"Invalid shadow output contract.");
                // Round only the origin construction to float, as the GPU does (--fmad=false).
                // Triangle intersection itself is double precision and independent of OptiX.
                const Point origin = {float(s.Position.X+s.NormalX*settings.NormalOffset),
                    float(s.Position.Y+s.NormalY*settings.NormalOffset),float(s.Position.Z+s.NormalZ*settings.NormalOffset)};
                double reportedObjectDistance = std::numeric_limits<double>::infinity();
                unsigned int nearestObject = 0;
                for (const auto &triangle : triangles)
                {
                    const double t = Intersect(origin,direction,triangle,settings);
                    if (t < nearest) { nearest = t; nearestObject = triangle.Object+1; }
                    if (triangle.Object+1 == r.Blocker) reportedObjectDistance = std::min(reportedObjectDistance,t);
                }
                const bool blocked = std::isfinite(nearest);
                if (r.Visibility != 0)
                {
                    ++misses;
                    category = 1;
                    if (r.Blocker != 0 || r.HitDistance != 0) Fail(frame,x,y,"Miss contains a blocker/distance.");
                    if (blocked)
                    {
                        if (!AgreesAwayFromEdges(triangles,origin,direction,settings,r))
                            Fail(frame,x,y,"OptiX missed a CPU triangle away from an edge.");
                        ++edgeCases;
                    }
                }
                else
                {
                    ++hits;
                    if (r.Blocker < 1 || r.Blocker > blockers.size() ||
                        r.HitDistance < settings.TMin || r.HitDistance > settings.TMax)
                        Fail(frame,x,y,"Invalid SBT blocker or hit distance.");
                    const double error = std::abs(double(r.HitDistance)-nearest);
                    const double tolerance = 0.00005 * std::max(1.0,nearest);
                    const bool mismatch = !blocked || !std::isfinite(reportedObjectDistance) ||
                        error > tolerance || std::abs(reportedObjectDistance-nearest) > tolerance;
                    if (mismatch && !AgreesAwayFromEdges(triangles,origin,direction,settings,r))
                    {
                        std::ostringstream detail;
                        detail << std::setprecision(12) << "Closest distance/SBT object differs from CPU geometry. GPU "
                            << r.Blocker << " at " << r.HitDistance << ", CPU " << nearestObject << " at " << nearest
                            << ", GPU blocker on CPU " << reportedObjectDistance << "; origin "
                            << origin.X << ',' << origin.Y << ',' << origin.Z << "; direction "
                            << direction.X << ',' << direction.Y << ',' << direction.Z << '.';
                        Fail(frame,x,y,detail.str());
                    }
                    if (mismatch) ++edgeCases;
                    else maxDistanceError = std::max(maxDistanceError,error);
                    ++blockers[r.Blocker-1];
                    category = r.Blocker+1;
                    if (s.NormalY > 0.99f && std::abs(s.Position.Y+1.0f) < 0.002f && r.Blocker > 1) ++floorShadow;
                }
            }
            if (samples && !recorded[category])
            {
                *samples << std::setprecision(10) << frame << ',' << x << ',' << y << ',' << r.Valid << ','
                    << r.Visibility << ',' << r.Blocker << ',' << r.HitDistance << ','
                    << (std::isfinite(nearest) ? nearest : 0) << ',' << settings.LightX << ',' << settings.LightY << ',' << settings.LightZ << '\n';
                recorded[category] = true;
            }
        }
    }
    if (checkFixture && (!background || !hits || !misses || !floorShadow))
        throw std::runtime_error("Shadow fixture must exercise background, hit, miss, and an object casting a shadow on the floor.");
    std::cout << "PASS: Shadow frame " << frame << ": CPU checked ALL " << static_cast<size_t>(width)*height
        << " pixels; background=" << background << ", hit=" << hits << ", miss=" << misses
        << ", floor shadow=" << floorShadow << ", max hit-distance error=" << maxDistanceError
        << ", edge ambiguities=" << edgeCases << "; blockers=";
    for (const auto count : blockers) std::cout << ' ' << count;
    std::cout << ".\n";
}
