#include "ObjMesh.h"

#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

using namespace DirectX;

namespace
{
    struct ObjVertex
    {
        Vertex Value;
        bool NeedsNormal;
    };

    ObjVertex ReadVertex(const tinyobj::attrib_t &attributes, const tinyobj::index_t &index,
        bool faceNormals, bool flipTexCoords)
    {
        ObjVertex vertex = {{},faceNormals || index.normal_index < 0};
        if (index.vertex_index < 0 || std::size_t(index.vertex_index) >= attributes.vertices.size()/3)
            throw std::runtime_error("OBJ position index is out of range.");
        const auto position = std::size_t(index.vertex_index)*3;
        vertex.Value.Position = {attributes.vertices[position],attributes.vertices[position+1],
            -attributes.vertices[position+2]};
        if (!vertex.NeedsNormal)
        {
            if (std::size_t(index.normal_index) >= attributes.normals.size()/3)
                throw std::runtime_error("OBJ normal index is out of range.");
            const auto offset = std::size_t(index.normal_index)*3;
            vertex.Value.Normal = {attributes.normals[offset],attributes.normals[offset+1],
                -attributes.normals[offset+2]};
        }
        if (index.texcoord_index >= 0)
        {
            if (std::size_t(index.texcoord_index) >= attributes.texcoords.size()/2)
                throw std::runtime_error("OBJ texture coordinate index is out of range.");
            const auto offset = std::size_t(index.texcoord_index)*2;
            const float v = attributes.texcoords[offset+1];
            vertex.Value.TexCoord = {attributes.texcoords[offset],flipTexCoords ? 1.0f-v : v};
        }
        return vertex;
    }

    void CompleteNormals(MeshDescription &mesh, const std::vector<bool> &needsNormal)
    {
        for (std::size_t i = 0; i < mesh.Indices.size(); i += 3)
        {
            const std::array<MeshIndex,3> face = {mesh.Indices[i],mesh.Indices[i+1],mesh.Indices[i+2]};
            if (!needsNormal[face[0]] && !needsNormal[face[1]] && !needsNormal[face[2]]) continue;
            const auto a = XMLoadFloat3(&mesh.Vertices[face[0]].Position);
            const auto b = XMLoadFloat3(&mesh.Vertices[face[1]].Position);
            const auto c = XMLoadFloat3(&mesh.Vertices[face[2]].Position);
            const auto cross = XMVector3Cross(b-a,c-a);
            if (!(XMVectorGetX(XMVector3LengthSq(cross)) > 0)) continue;
            const auto normal = XMVector3Normalize(cross);
            const std::array<XMVECTOR,3> points = {a,b,c};
            for (std::size_t j = 0; j < face.size(); ++j)
            {
                if (!needsNormal[face[j]]) continue;
                const auto e0 = points[(j+1)%3]-points[j];
                const auto e1 = points[(j+2)%3]-points[j];
                const auto angle = XMVectorGetX(XMVector3AngleBetweenVectors(e0,e1));
                auto &sum = mesh.Vertices[face[j]].Normal;
                XMStoreFloat3(&sum,XMLoadFloat3(&sum)+normal*angle);
            }
        }
        for (auto &vertex : mesh.Vertices)
        {
            const auto normal = XMLoadFloat3(&vertex.Normal);
            const auto lengthSquared = XMVectorGetX(XMVector3LengthSq(normal));
            if (!(lengthSquared > 0) || !std::isfinite(lengthSquared))
                throw std::runtime_error("OBJ contains a vertex without a usable normal.");
            XMStoreFloat3(&vertex.Normal,XMVector3Normalize(normal));
        }
    }
}

MeshDescription ReadObjMesh(const std::filesystem::path &path, bool faceNormals, bool flipTexCoords)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open OBJ mesh.");
    tinyobj::attrib_t attributes;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warnings, errors;
    // The enclosing scene binds one material to this shape.
    if (!tinyobj::LoadObj(&attributes,&shapes,&materials,&warnings,&errors,&input,nullptr,true,false))
        throw std::runtime_error("Cannot parse OBJ mesh. " + errors);

    MeshDescription mesh;
    std::vector<bool> needsNormal;
    std::map<std::tuple<int,int,int>,MeshIndex> verticesByIndex;
    for (const auto &shape : shapes)
    {
        std::size_t offset = 0;
        for (const auto vertexCount : shape.mesh.num_face_vertices)
        {
            if (vertexCount != 3) throw std::runtime_error("OBJ contains a face that could not be triangulated.");
            // Flip winding along with the local Z reflection in ReadVertex.
            for (const std::size_t corner : {0u,2u,1u})
            {
                const auto &source = shape.mesh.indices[offset+corner];
                const auto key = std::make_tuple(source.vertex_index,source.texcoord_index,source.normal_index);
                if (!faceNormals)
                {
                    const auto found = verticesByIndex.find(key);
                    if (found != verticesByIndex.end())
                    {
                        mesh.Indices.push_back(found->second);
                        continue;
                    }
                }
                if (mesh.Vertices.size() >= std::numeric_limits<MeshIndex>::max())
                    throw std::runtime_error("OBJ exceeds the 32-bit mesh index range.");
                const auto index = static_cast<MeshIndex>(mesh.Vertices.size());
                const auto vertex = ReadVertex(attributes,source,faceNormals,flipTexCoords);
                mesh.Vertices.push_back(vertex.Value);
                needsNormal.push_back(vertex.NeedsNormal);
                mesh.Indices.push_back(index);
                if (!faceNormals) verticesByIndex.emplace(key,index);
            }
            offset += vertexCount;
        }
    }
    if (mesh.Indices.empty()) throw std::runtime_error("OBJ has no triangle faces.");
    CompleteNormals(mesh,needsNormal);
    return mesh;
}
