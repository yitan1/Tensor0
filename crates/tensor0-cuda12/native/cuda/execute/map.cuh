#pragma once

#include "../kernels/owner_fiber.cuh"
#include "../kernels/map_reduce_policies.cuh"
#include "check.cuh"

#include <algorithm>
#include <vector>

namespace tensor0::stride::cuda {

// Use one warp per indexed block. The packed grid still partitions work in
// 256-element tiles; the kernel strides through any remaining elements.
constexpr unsigned kIndexedMapThreads = 32;

// Single-contribution maps have disjoint destinations. Their block index is
// independent of the invocation's batch count and lives in the XLA operand.
template <typename Policy>
void LaunchMap(Policy policy, const std::vector<uint64_t>& counts, uint64_t map_blocks,
               uint64_t batches, const int64_t* packed, cudaStream_t stream,
               const char* operation) {
  if (batches == 0 || counts.empty()) return;
  if (counts.size() == 1) {
    const auto total = batches * counts.front();
    if (total == 0) return;
    owner_fiber::MapReduceRecord<<<layout::MapBlocks(total), layout::kMapThreads, 0, stream>>>(
        policy, packed + 4, counts.front(), 1, total);
    CheckCuda(cudaGetLastError(), operation);
    return;
  }
  if (map_blocks == 0) return;
  // Size grid y from the flattened work, not the batch count: one block
  // can process many batches of a short record. MapBlocks caps each
  // nonempty record at 65535 blocks, so the ratio fits CUDA's y limit.
  unsigned rows = 1;
  if (batches > 1) {
    uint64_t blocks = 0;
    for (auto count : counts) blocks += layout::MapBlocks(batches * count);
    rows = static_cast<unsigned>((blocks - 1) / map_blocks + 1);
  }
  for (uint64_t base = 0; base < map_blocks;) {
    const dim3 grid(static_cast<unsigned>(std::min<uint64_t>(map_blocks - base, INT32_MAX)), rows);
    owner_fiber::IndexedMap<<<grid, kIndexedMapThreads, 0, stream>>>(
        policy, packed, batches, base);
    CheckCuda(cudaGetLastError(), operation);
    base += grid.x;
  }
}

}  // namespace tensor0::stride::cuda
