#pragma once

#include "sum.cuh"

namespace tensor0::stride::cuda::sum {

// Value arguments keep device pointers typed without packing coefficients or
// allocating a per-invocation device table. Stay below CUDA's 4 KiB ABI limit.
constexpr std::size_t kDisjointRecords = 64;
template <typename Raw> struct DisjointRecords {
  struct Record {
    const Raw* coefficient;
    uint64_t count, cursor, owners, blocks;
  } records[kDisjointRecords];
  std::size_t count;
};

template <bool FullWrite, typename T, typename Real, typename Raw>
__global__ void DisjointSum(const T* input, T* output, uint64_t source_size,
    uint64_t output_size, uint64_t batches, const int64_t* descriptor,
    DisjointRecords<Raw> records) {
  // Every thread in a block uses the same record; select it only once.
  __shared__ typename DisjointRecords<Raw>::Record selected_record;
  __shared__ uint64_t selected_block;
  if (threadIdx.x == 0) {
    uint64_t block = blockIdx.x;
    for (std::size_t i = 0; i < records.count; ++i) {
      const auto record = records.records[i];
      if (block < record.blocks) {
        selected_record = record;
        selected_block = block;
        break;
      }
      block -= record.blocks;
    }
  }
  __syncthreads();
  // The launch grid is exactly the sum of the per-record block counts.
  const auto record = selected_record;
  const auto policy = SumFiber<T, Real, Raw>{input, output, record.coefficient,
                                           record.count, source_size, output_size};
  const auto* packed = descriptor + record.cursor;
  const uint64_t total = batches * record.owners;
  const uint64_t step = record.blocks * blockDim.x;
  for (uint64_t index = selected_block * blockDim.x + threadIdx.x; index < total;) {
    const uint64_t batch = index / record.owners;
    const auto context = policy.Begin(batch);
    const bool active = policy.Active(context);
    if (FullWrite || active) {
      int64_t first = packed[2], second = packed[3];
      owner_fiber::Address(packed, index % record.owners, false, first, second);
      if constexpr (FullWrite) {
        // Even an inactive owner must write, without evaluating its term.
        policy.Store(active ? policy.Combine(T{}, policy.Term(context, batch, first, second))
                            : T{}, batch, second);
      } else {
        policy.Store(policy.Combine(policy.Initial(context, batch, second),
                                    policy.Term(context, batch, first, second)), batch, second);
      }
    }
    if (total - index <= step) break;
    index += step;
  }
}

template <typename T, typename Real>
bool ExecuteDisjoint(const T* input, T* output, uint64_t source_size, uint64_t output_size,
    const std::vector<layout::OwnerFiberSchedule>& schedules,
    const std::vector<BoundCoefficient>& buffers, const std::vector<std::size_t>& parameters,
    uint64_t batches, uint64_t output_bytes, const int64_t* descriptor, cudaStream_t stream,
    bool full_write) {
  if (schedules.size() < 2 || (buffers.empty() && schedules.size() > kDisjointRecords)) return false;
  for (const auto& buffer : buffers)
    if (buffer.dtype != buffers.front().dtype) return false;
  // Larger unweighted maps use their block index instead of multiple launches.
  if (buffers.empty()) {
    uint64_t map_blocks = 0;
    for (const auto& schedule : schedules) {
      map_blocks += layout::MapBlocks(batches * schedule.owners);
      if (map_blocks > 65535) return false;
    }
  }
  if (!full_write && output_bytes != 0)
    CheckCuda(cudaMemsetAsync(output, 0, output_bytes, stream), "accumulation");
  auto launch = [&](auto type) {
    using Raw = typename decltype(type)::type;
    DisjointRecords<Raw> records{};
    unsigned grid = 0;
    auto flush = [&] {
      if (full_write) {
        DisjointSum<true, T, Real, Raw><<<grid, layout::kMapThreads, 0, stream>>>(
            input, output, source_size, output_size, batches, descriptor, records);
      } else {
        DisjointSum<false, T, Real, Raw><<<grid, layout::kMapThreads, 0, stream>>>(
            input, output, source_size, output_size, batches, descriptor, records);
      }
      CheckCuda(cudaGetLastError(), "accumulation");
      records.count = 0;
      grid = 0;
    };
    for (std::size_t i = 0; i < schedules.size(); ++i) {
      const auto& schedule = schedules[i];
      const auto blocks = layout::MapBlocks(batches * schedule.owners);
      if (blocks == 0) continue;
      if (records.count == kDisjointRecords || grid + blocks > 65535) flush();
      const auto parameter = parameters[i];
      records.records[records.count++] = {
          parameter == buffers.size() ? nullptr : reinterpret_cast<const Raw*>(buffers[parameter].data),
          parameter == buffers.size() ? 1 : buffers[parameter].count,
          schedule.cursor, schedule.owners, blocks};
      grid += blocks;
    }
    if (grid != 0) flush();
  };
  if (buffers.empty()) launch(std::type_identity<Real>{});
  else arithmetic::VisitCoefficient<T, Real>(buffers.front().dtype, launch);
  return true;
}

}  // namespace tensor0::stride::cuda::sum
