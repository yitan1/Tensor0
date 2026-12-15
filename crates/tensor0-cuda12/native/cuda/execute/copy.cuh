#pragma once

#include "map.cuh"
#include "full_coverage.cuh"

#include <vector>

namespace tensor0::stride::cuda {

template <int Bytes>
void ExecuteCopy(const Storage<Bytes>* input, Storage<Bytes>* output,
    const descriptor::DecodedLayout& decoded,
    const std::vector<uint64_t>& counts, uint64_t map_blocks, uint64_t batches,
    uint64_t output_bytes, bool full_coverage,
    const int64_t* device_descriptor, cudaStream_t stream) {
  if (output_bytes != 0 && !full_coverage)
    CheckCuda(cudaMemsetAsync(output, 0, output_bytes, stream), "copy");
  LaunchMap(CopyMap<Bytes>{input, output, decoded.source_size, decoded.output_size},
            counts, map_blocks, batches, device_descriptor, stream, "copy");
}

}  // namespace tensor0::stride::cuda
