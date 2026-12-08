#include "IndirectLighting.h"

extern "C" __global__ void ReduceSampleLighting(const IndirectLighting *partials, IndirectLighting *output,
    unsigned int pixels, unsigned int tilePixels, unsigned int pixelOffset, unsigned int batchSamples,
    unsigned int planes, unsigned int reset, unsigned int finish, float inverseSpp, unsigned int normalizeDirect)
{
    const unsigned int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index >= tilePixels*planes) return;
    const unsigned int plane = index/tilePixels, pixel = index%tilePixels;
    const auto first = partials+(plane*batchSamples)*tilePixels+pixel;
    auto &destination = output[plane*pixels+pixelOffset+pixel];
    IndirectLighting sum = reset ? IndirectLighting{0,0,0,first->Valid} : destination;
    // Preserve ascending global sample order across successive batches.
    for (unsigned int sample = 0; sample < batchSamples; ++sample)
    {
        const auto &value = first[sample*tilePixels];
        sum.R += value.R;
        sum.G += value.G;
        sum.B += value.B;
    }
    if (finish && (plane == 0 || normalizeDirect))
    {
        sum.R *= inverseSpp;
        sum.G *= inverseSpp;
        sum.B *= inverseSpp;
    }
    destination = sum;
}
