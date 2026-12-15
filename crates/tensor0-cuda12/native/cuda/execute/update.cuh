#pragma once

#include "map.cuh"
#include "full_coverage.cuh"
#include "coefficient.cuh"

#include <vector>

namespace tensor0::stride::cuda::update {

template <typename T, typename Real>
void Execute(const T* input, const T* old, T* output,
    BoundCoefficient alpha, BoundCoefficient beta,
    const descriptor::DecodedLayout& decoded,
    const std::vector<uint64_t>& counts, uint64_t map_blocks, uint64_t batches,
    uint64_t output_bytes, bool full_coverage,
    const int64_t* device_descriptor, cudaStream_t stream) {
  // All metadata and overlap validation precedes any device writes.
  arithmetic::VisitCoefficient<T, Real>(alpha.dtype, [&](auto alpha_type) {
    using Alpha = typename decltype(alpha_type)::type;
    arithmetic::VisitCoefficient<T, Real>(beta.dtype, [&](auto beta_type) {
      using Beta = typename decltype(beta_type)::type;
      if (output_bytes != 0 && old != output && !full_coverage) {
        CheckCuda(cudaMemcpyAsync(output, old, output_bytes, cudaMemcpyDeviceToDevice, stream), "update");
      }
      LaunchMap(UpdateMap<T, Real, Alpha, Beta>{input, old, output,
                    reinterpret_cast<const Alpha*>(alpha.data), alpha.count,
                    reinterpret_cast<const Beta*>(beta.data), beta.count,
                    decoded.source_size, decoded.output_size},
                counts, map_blocks, batches, device_descriptor, stream, "update");
    });
  });
}

}  // namespace tensor0::stride::cuda::update
