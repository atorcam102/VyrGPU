// Opt-in hardware checks. No mocks or synthetic capacity measurements.
#include "core/compute.h"
#include "core/host_memory.h"
#include "core/logical_space.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string_view>

using namespace vyr;

namespace {
constexpr uint64_t kBlock = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
constexpr uint64_t kPage = 5 * kBlock;  // wrap a two-slot channel twice

void require(bool ok, const char* message) {
  if (!ok) fail(message);
}

template <typename F>
void expect_rejection(std::string_view reason, F operation) {
  try {
    operation();
  } catch (const std::runtime_error& e) {
    // A device error must not count as a successful argument check.
    if (std::string_view(e.what()).find(reason) != std::string_view::npos) return;
    throw;
  }
  fail("Expected rejection: " + std::string(reason));
}

void check_physical(Gpu& gpu, ID3D12Resource* resource, const uint8_t* expected, uint64_t bytes) {
  auto rb = gpu.create_buffer(bytes, D3D12_HEAP_TYPE_READBACK);
  CmdContext ctx(gpu.device(), gpu.copy());
  ctx->CopyBufferRegion(rb.Get(), 0, resource, 0, bytes);
  ctx.submit_and_wait();
  D3D12_RANGE read{0, bytes}, none{0, 0};
  void* data = nullptr;
  VYR_CHECK(rb->Map(0, &read, &data));
  const bool match = data && std::memcmp(data, expected, bytes) == 0;
  rb->Unmap(0, &none);
  require(match, "Physical buffer differs from the original host bytes");
}

void check_placement(const std::vector<Gpu*>& pair) {
  expect_rejection("page size", [&] { LogicalSpace invalid(pair, 0); });
  expect_rejection("duplicate adapter", [&] { LogicalSpace invalid({pair[0], pair[0]}); });
  expect_rejection("size overflow", [&] { LogicalSpace invalid(pair, UINT64_MAX); });
  for (auto policy : {Placement::FillInOrder, Placement::Interleave, Placement::Proportional}) {
    LogicalSpace space(pair, kPage);
    const std::vector<uint64_t> limits{kBlock + 1, kBlock + 1};
    space.read(0, nullptr, 0);
    space.write(0, nullptr, 0);
    expect_rejection("one limit", [&] { space.allocate(1, policy, {kBlock}); });
    expect_rejection("size overflow", [&] { space.allocate(UINT64_MAX, policy, limits); });
    expect_rejection("does not fit", [&] { space.allocate(2 * kBlock + 1, policy, limits); });
    require(space.pages().empty() && !space.size(), "Invalid allocation changed an empty space");
    require(space.allocate(kBlock + 1, policy, limits) == 0, "Retry changed the base address");
    require(space.size() == 2 * kBlock && space.pages().size() == 2, "Aligned tails were not used");
    require(space.pages()[0].gpu != space.pages()[1].gpu, "Placement exceeded a GPU's capacity");
    expect_rejection("address overflow", [&] { space.allocate(UINT64_MAX - kBlock + 1, policy, limits); });
    space.release();
    require(space.allocate(1, policy, limits) == 0 && space.size() == kBlock, "Release retained capacity");
  }
  for (auto policy : {Placement::FillInOrder, Placement::Interleave}) {
    LogicalSpace space(pair, kPage);
    space.allocate(kPage, policy, {kBlock, kPage});
    require(space.pages().size() == 2 && space.pages()[0].gpu == 0 && space.pages()[0].size == kBlock &&
                space.pages()[1].gpu == 1 && space.pages()[1].size == kPage - kBlock,
            "Skipped an aligned tail on the selected GPU");
  }
  LogicalSpace proportional(pair, kBlock);
  for (int i = 0; i < 3; ++i)
    proportional.allocate(kBlock, Placement::Proportional, {4 * kBlock, 2 * kBlock});
  const auto stats = proportional.stats();
  require(stats.allocated_per_gpu[0] == 2 * kBlock && stats.allocated_per_gpu[1] == kBlock,
          "Proportional placement ignored earlier allocations");
}

void check_kernel_ranges(Gpu& gpu) {
  constexpr uint32_t count = 8, bytes = count * sizeof(uint32_t), seed = 73, guard = 0xDEADBEEFu;
  constexpr uint64_t base = uint64_t(UINT32_MAX) - 2;  // carry into the upper half of the logical index
  constexpr auto flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ComputeKernels kernels(gpu);
  CmdContext cmd(gpu.device(), gpu.direct());
  auto x = gpu.create_buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, flags);
  auto y = gpu.create_buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, flags);
  auto counters = gpu.create_buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, flags);
  auto upload = gpu.create_buffer(3 * bytes, D3D12_HEAP_TYPE_UPLOAD);
  auto readback = gpu.create_buffer(2 * bytes, D3D12_HEAP_TYPE_READBACK);
  auto a = x->GetGPUVirtualAddress(), b = y->GetGPUVirtualAddress(), c = counters->GetGPUVirtualAddress();
  auto* l = cmd.list();
  expect_rejection("offset overflow", [&] { kernels.fill(l, a, (1ull << 30) + 1, 0, seed); });
  expect_rejection("offset overflow", [&] { kernels.hash_pair(l, a, b, UINT64_MAX, 1); });
  expect_rejection("pattern index overflow", [&] { kernels.verify(l, a, c, 2, UINT64_MAX, seed); });
  expect_rejection("generated index overflow", [&] { kernels.hash_work(l, b, 0, 2, UINT32_MAX, 1); });
  expect_rejection("unaligned", [&] { kernels.reduce_sum(l, a, c + 4, 1); });
  expect_rejection("missing", [&] { kernels.axpy(l, b, 0, 1); });

  D3D12_RANGE none{0, 0}, written{0, 3 * bytes}, read{0, 2 * bytes};
  void* mapped = nullptr;
  VYR_CHECK(upload->Map(0, &none, &mapped));
  auto* input = static_cast<uint32_t*>(mapped);
  for (uint32_t i = 0; i < count; ++i) {
    input[i] = i + 1;
    input[count + i] = guard;
    input[2 * count + i] = 0;
  }
  upload->Unmap(0, &written);
  for (uint32_t n = 0; n <= count; ++n) {
    cmd.begin();
    l->CopyBufferRegion(x.Get(), 0, upload.Get(), 0, bytes);
    l->CopyBufferRegion(y.Get(), 0, upload.Get(), bytes, bytes);
    l->CopyBufferRegion(counters.Get(), 0, upload.Get(), 2 * bytes, bytes);
    for (auto* r : {x.Get(), y.Get(), counters.Get()}) {
      auto barrier = transition(r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      l->ResourceBarrier(1, &barrier);
    }
    auto order = uav_barrier();
    kernels.fill(l, b, n, base, seed);
    l->ResourceBarrier(1, &order);
    kernels.verify(l, b, c, n, base, seed, true);
    l->ResourceBarrier(1, &order);
    kernels.axpy(l, b, a, n);
    l->ResourceBarrier(1, &order);
    kernels.reduce_sum(l, b, c + 16, n);
    for (auto* r : {y.Get(), counters.Get()}) {
      auto barrier = transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
      l->ResourceBarrier(1, &barrier);
    }
    l->CopyBufferRegion(readback.Get(), 0, y.Get(), 0, bytes);
    l->CopyBufferRegion(readback.Get(), bytes, counters.Get(), 0, bytes);
    cmd.submit_and_wait();
    VYR_CHECK(readback->Map(0, &read, &mapped));
    auto* out = static_cast<const uint32_t*>(mapped);
    bool ok = out[count] == 0;
    uint32_t sum = 0, reduced = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (i >= n) {
        ok &= out[i] == guard;
        continue;
      }
      const uint32_t word = pattern_word(base + i, seed);
      const uint32_t expected = word + 3 * (i + 1);
      ok &= out[i] == expected;
      sum += word;
      reduced += expected;
    }
    ok &= out[count + 1] == sum && out[count + 2] == n && out[count + 4] == reduced;
    readback->Unmap(0, &none);
    require(ok, "Incorrect partial-vector result, checksum or guard word");
  }
}

void check_timestamps(Gpu& gpu) {
  GpuTimer timer(gpu, gpu.direct(), 2);
  CmdContext cmd(gpu.device(), gpu.direct());
  expect_rejection("unstamped", [&] { timer.resolve(cmd.list(), 2); });
  expect_rejection("out of bounds", [&] { timer.stamp(cmd.list(), 2); });
  timer.stamp(cmd.list(), 1);
  expect_rejection("unstamped", [&] { timer.resolve(cmd.list(), 2); });
  timer.stamp(cmd.list(), 0);
  timer.resolve(cmd.list(), 2);
  cmd.submit_and_wait();
  cmd.begin();
  timer.stamp(cmd.list(), 0);
  expect_rejection("unresolved", [&] { timer.seconds(0, 1); });
  expect_rejection("unstamped", [&] { timer.resolve(cmd.list(), 2); });
  timer.resolve(cmd.list(), 1);
  cmd.submit_and_wait();
}

void check_transfers(const std::vector<Gpu*>& pair) {
  Gpu& first = *pair[0];
  Gpu& second = *pair[1];
  expect_rejection("invalid staging", [&] { CrossAdapterChannel invalid(first, second, 0, 1); });
  expect_rejection("invalid staging", [&] { CrossAdapterChannel invalid(first, second, kBlock, 0); });
  expect_rejection("invalid staging", [&] { CrossAdapterChannel invalid(first, second, 1ull << 63, 2); });
  CrossAdapterChannel forward(first, second, kBlock, 2), reverse(second, first, kBlock, 2);
  LogicalSpace space(pair, kPage);
  const std::vector<uint64_t> limits{2 * kPage, 2 * kPage};
  space.allocate(kPage, Placement::Interleave, limits);
  require(space.allocate(kPage, Placement::Interleave, limits) == kPage, "Noncontiguous second allocation");
  require(space.pages()[0].gpu == 0 && space.pages()[1].gpu == 1, "Interleave restarted at GPU0");
  auto* a = space.pages()[0].res.Get();
  auto* b = space.pages()[1].res.Get();
  require(forward.copy(a, kPage, b, kPage, 0) == 0, "Empty transfer did work");
  expect_rejection("invalid buffer range", [&] { forward.copy(a, UINT64_MAX, b, 0, 1); });
  expect_rejection("invalid buffer range", [&] { forward.copy(a, 0, b, kPage - 1, 2); });
  expect_rejection("different device", [&] { forward.copy(b, 0, a, 0, 1); });
  std::vector<uint8_t> data(2 * kPage), read(data.size());
  for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(mix32(uint32_t(i)));
  space.write(0, data.data(), data.size());
  std::vector<Segment> parts;
  auto collect = [&](const Segment& seg) { parts.push_back(seg); };
  space.for_each_segment(space.size(), 0, collect);
  expect_rejection("range beyond", [&] { space.for_each_segment(space.size() - 3, 4, collect); });
  expect_rejection("range beyond", [&] { space.for_each_segment(space.size() + 1, 1, collect); });
  expect_rejection("range beyond", [&] { space.for_each_segment(1, UINT64_MAX, collect); });
  expect_rejection("null source", [&] { space.write(0, nullptr, 1); });
  expect_rejection("null destination", [&] { space.read(0, nullptr, 1); });
  require(parts.empty(), "An invalid or empty range issued a callback");
  space.for_each_segment(kPage - 7, 26, collect);
  require(parts.size() == 2 && parts[0].length == 7 && parts[0].offset == kPage - 7 && parts[0].res == a &&
              parts[1].length == 19 && parts[1].offset == 0 && parts[1].res == b,
          "Incorrect cross-page translation");
  expect_rejection("does not fit", [&] { space.allocate(2 * kPage, Placement::FillInOrder, {2 * kPage, kPage}); });
  require(space.pages().size() == 2 && space.size() == data.size(), "Failed append leaked pages");
  expect_rejection("invalid page or GPU", [&] { space.replicate(0, -1, forward); });
  expect_rejection("expected a channel", [&] { space.replicate(0, 0, forward); });
  expect_rejection("expected a channel", [&] { space.replicate(0, 1, reverse); });
  space.replicate(0, 1, forward);
  space.replicate(1, 0, reverse);
  space.replicate(0, 1, forward);
  require(space.pages()[0].replicas.size() == 1 && space.stats().replicated_per_gpu[1] == kPage,
          "Refreshing a replica consumed more capacity");
  check_physical(second, space.pages()[0].replicas[0].second.Get(), data.data(), kPage);
  check_physical(first, space.pages()[1].replicas[0].second.Get(), data.data() + kPage, kPage);
  expect_rejection("does not fit", [&] { space.allocate(1, Placement::FillInOrder, limits); });
  expect_rejection("range beyond", [&] { space.write(space.size() - 2, data.data(), 3); });
  require(space.pages()[1].replicas.size() == 1, "Invalid write dropped a replica");
  data[9] ^= 0xff;
  space.write(9, &data[9], 1);
  require(space.pages()[0].replicas.empty() && space.pages()[1].replicas.size() == 1,
          "Write invalidated the wrong replicas");
  space.read(0, read.data(), read.size());
  require(data == read, "Cross-GPU readback mismatch");
  require(space.allocate(1, Placement::FillInOrder, limits) == data.size() && space.pages().back().gpu == 1,
          "Dropped replica did not release its capacity");
  expect_rejection("insufficient destination", [&] { space.replicate(0, 1, forward); });

  HostSharedBuffer shared(pair, kPage);
  forward.copy(a, 0, shared.resource(second.index()), 0, kPage);
  require(std::memcmp(shared.data(), data.data(), kPage) == 0, "Shared host buffer mismatch");
}
}  // namespace

int main() {
  try {
    auto gpus = enumerate_gpus();
    if (gpus.size() < 2) fail("Two discrete D3D12 GPUs are required");
    if (!ensure_gpus_idle(gpus, false)) return 2;
    const std::vector<Gpu*> pair{gpus[0].get(), gpus[1].get()};
    check_placement(pair);
    for (auto* gpu : pair) {
      check_kernel_ranges(*gpu);
      check_timestamps(*gpu);
    }
    check_transfers(pair);
    std::puts("Logical space and bidirectional transfer checks passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "logical_space_checks: %s\n", e.what());
    return 1;
  }
}
