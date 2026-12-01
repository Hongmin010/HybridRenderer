#pragma once

#include "Mesh.h"
#include <filesystem>

// OBJ data enters the same left-handed local space as the built-in meshes.
MeshDescription ReadObjMesh(const std::filesystem::path &path, bool faceNormals, bool flipTexCoords);
