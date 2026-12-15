#pragma once

#include "reduction_program.h"
#include "../kernels/generic.h"
#include "../layout/blocking.h"
#include "../numeric/scalar.h"
#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensor0::stride {

// Synchronously initialize and execute one complete batch in record order.
template <typename Source, typename Accumulator, typename BindSource>
void ExecuteReductionBatch(
    const std::vector<layout::GeneratedRecordProgram>& programs,
    const scalar::Value<Source>* source, scalar::Value<Accumulator>* accumulator,
    uint64_t output_size, BindSource bind_source) {
  if (output_size == 0) return;
  std::fill_n(accumulator, output_size, scalar::Value<Accumulator>{});
  for (const auto& program : programs) {
    bind_source(program.record.semantic_index, [&](const auto& source_op) {
      using SourceOp = std::remove_cvref_t<decltype(source_op)>;
      static_assert(std::is_same_v<typename SourceOp::InputDtype, Source>);
      layout::ForEachGeneratedBlock(program, [&](const auto& block) {
        kernels::ExecuteReductionRecord<Accumulator>(block, source, accumulator, source_op);
      });
    });
  }
}

// A unique destination receives exactly one contribution. Keep the promoted
// addition to positive zero (including signed-zero semantics), not a raw copy.
template <typename Accumulator, typename SourceOp>
void WriteDisjointBlock(const layout::Record& block,
                        const scalar::Value<typename SourceOp::InputDtype>* source,
                        scalar::Value<Accumulator>* result, const SourceOp& op) {
  using Mapped = typename SourceOp::OutputDtype;
  using Sum = scalar::Promote<Accumulator, Mapped>;
  const int64_t src = block.shape.empty() ? 0 : block.source_strides[0];
  const int64_t dst = block.shape.empty() ? 0 : block.destination_strides[0];
  kernels::ForEachAffineRow<2>(block, {block.source_offset, block.destination_offset},
      {&block.source_strides, &block.destination_strides}, [&](const auto& offsets, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
          const auto value = op(source[offsets[0] + static_cast<int64_t>(i) * src]);
          const auto sum = scalar::Add<Accumulator, Mapped>({}, value);
          result[offsets[1] + static_cast<int64_t>(i) * dst] = scalar::Convert<Accumulator, Sum>(sum);
        }
      });
}

// Producer-proven injective, cross-record disjoint output maps.
template <typename Source, typename Accumulator, typename BindSource>
ffi::Future ExecuteDisjointReduction(
    ffi::ThreadPool thread_pool,
    std::shared_ptr<const std::vector<layout::GeneratedRecordProgram>> programs,
    uint64_t work, const scalar::Value<Source>* source, scalar::Value<Accumulator>* result,
    uint64_t source_size, uint64_t output_size, uint64_t batch_count, BindSource bind_source) {
  if (batch_count == 0 || output_size == 0) return CompletedFuture();
  const bool full = work == output_size;
  auto initialize = [=](uint64_t batch) {
    if (!full) std::fill_n(result + batch * output_size, output_size, scalar::Value<Accumulator>{});
  };
  auto execute = [=, bind_source = std::move(bind_source)](
      uint64_t batch, const layout::Record& record, const layout::GeneratedRecordProgram* program) {
    auto* output = result + batch * output_size;
    bool written = false;
    bind_source(record.semantic_index, batch, [&](const auto& op) {
      written = true;
      const auto* input = source + batch * source_size;
      auto write = [&](const layout::Record& block) {
        WriteDisjointBlock<Accumulator>(block, input, output, op);
      };
      if (program) ExecuteReductionBlocks(*program, write);
      else write(record);
    });
    // A zero coefficient skips the source, but still owns its destinations.
    if (full && !written) kernels::ExecuteFillRecord<Accumulator>(record, output, {});
  };
  const auto workers = std::min(AvailableWorkerCount(thread_pool),
      std::max<uint64_t>(1, work / (UINT64_C(1) << 15)));
  if (batch_count != 1 || workers == 1 || programs->empty()) {
    return ExecuteBatchTasks(thread_pool, batch_count, std::max(source_size, output_size),
        [programs, initialize, execute = std::move(execute)](uint64_t begin, uint64_t count) {
          for (uint64_t batch = begin; batch < begin + count; ++batch) {
            initialize(batch);
            for (const auto& program : *programs) execute(batch, program.record, &program);
          }
        });
  }
  if (programs->size() == 1) {
    return ExecuteMapTasks(thread_pool, *programs, [=] { initialize(0); },
        [execute = std::move(execute)](const layout::Record& block) { execute(0, block, nullptr); });
  }
  initialize(0);
  const auto count = programs->size();
  // Assign whole programs to the element range containing their midpoint.
  // Unsplit layouts and one-program-per-worker schedules need no searches.
  const bool weighted = count > workers && programs->back().work_midpoint != 0;
  return ExecuteTasks(thread_pool, weighted ? work : count, workers,
      [programs = std::move(programs), weighted, execute = std::move(execute)]
      (uint64_t begin, uint64_t length) {
        const auto boundary = [&](uint64_t position) -> uint64_t {
          if (!weighted) return position;
          return std::ranges::lower_bound(*programs, position, {},
              &layout::GeneratedRecordProgram::work_midpoint) - programs->begin();
        };
        const auto end = boundary(begin + length);
        for (uint64_t index = boundary(begin); index < end; ++index) {
          const auto& program = (*programs)[index];
          execute(0, program.record, &program);
        }
      });
}

template <typename Source, typename Accumulator, typename BindSource>
ffi::Future ExecuteReduction(
    ffi::ThreadPool thread_pool, const std::vector<layout::Record>& records,
    const scalar::Value<Source>* source, scalar::Value<Accumulator>* result,
    uint64_t source_size, uint64_t output_size, uint64_t batch_count, BindSource bind_source,
    std::shared_ptr<const std::vector<layout::GeneratedRecordProgram>> shared_programs = {}) {
  try {
    auto plan = PrepareReductionPlan(thread_pool, records, ReductionKind::Reduce,
        kParallelReductionAccumulator<Accumulator>, source_size, 0, output_size, batch_count,
        sizeof(*source), 0, sizeof(*result), std::move(shared_programs));
    auto program = MakeReductionProgram<Accumulator>(
        [=, bind_source = std::move(bind_source)]
        (const layout::GeneratedRecordProgram& program, uint64_t batch, scalar::Value<Accumulator>* target,
         std::type_identity<Accumulator>) {
          const auto* source_batch = source == nullptr ? nullptr : source + batch * source_size;
          bind_source(program.record.semantic_index, batch, [&](const auto& source_op) {
            using SourceOp = std::remove_cvref_t<decltype(source_op)>;
            static_assert(std::is_same_v<typename SourceOp::InputDtype, Source>);
            ExecuteReductionBlocks(program, [&](const auto& block) {
              kernels::ExecuteReductionRecord<Accumulator>(block, source_batch, target, source_op);
            });
          });
        });
    return ExecuteOwnedReductionProgram<Accumulator>(thread_pool, std::move(plan),
        result, output_size, batch_count, std::move(program));
  } catch (const std::exception& error) {
    return CompletedFuture(ffi::Error::Internal(std::string("tensor0-native: ") + error.what()));
  } catch (...) {
    return CompletedFuture(ffi::Error::Internal("tensor0-native: unknown reduction task exception"));
  }
}

}
