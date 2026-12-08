#pragma once

constexpr unsigned int BdptSkipOccluded = 4;
constexpr unsigned int BdptCompactPaths = 8;
constexpr unsigned int BdptProductionOptimizations = BdptSkipOccluded | BdptCompactPaths;

struct OptixTraceOptions
{
    bool SampleParallel = false;
    unsigned int BdptOptimizations = 0;
};
