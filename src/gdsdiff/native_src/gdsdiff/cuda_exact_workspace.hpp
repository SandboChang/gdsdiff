#pragma once

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory_resource>
#include <mutex>
#include <stdexcept>
#include <string>

namespace gdsdiff::cuda_exact {
inline thread_local std::string last_error;
inline thread_local cudaError_t release_error = cudaSuccess;

inline void check(cudaError_t code, const char* action) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(code));
}

enum class Stage : unsigned { input = 1, inventory, context, coverage, policy, fracture, download };
inline thread_local Stage allocation_stage = Stage::input;

struct MemoryStats {
    std::uint64_t limit, planned_peak, allocated_total, peak_live, live, rejected_bytes;
    unsigned rejected_stage;
    std::uint64_t largest_allocation, stage_peak[8];
};

struct WorkspaceLimit : std::runtime_error { using std::runtime_error::runtime_error; };

class MemoryBudget {
    MemoryStats& stats_;
    mutable std::mutex mutex_;
    std::uint64_t pending_ = 0;

    void plan_locked(std::uint64_t bytes) {
        const auto live = stats_.live + pending_;
        const auto planned = bytes > UINT64_MAX - live ? UINT64_MAX : live + bytes;
        stats_.planned_peak = std::max(stats_.planned_peak, planned);
    }

    void reject_locked(std::uint64_t bytes) {
        plan_locked(bytes);
        stats_.rejected_bytes = bytes;
        stats_.rejected_stage = unsigned(allocation_stage);
    }

    void admit_locked(std::uint64_t bytes) {
        plan_locked(bytes);
        const auto available = stats_.limit - stats_.live - pending_;
        if (bytes > available) {
            reject_locked(bytes);
            throw WorkspaceLimit("comparison allocation exceeds memory budget (" + std::to_string(bytes) +
                                 " bytes requested, " + std::to_string(available) + " bytes available)");
        }
    }

public:
    MemoryBudget(MemoryStats& stats, std::uint64_t limit) : stats_(stats) { stats_.limit = limit; }
    void set_initial_limit(std::uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        if (stats_.allocated_total || pending_) throw std::logic_error("cannot change a live CUDA memory admission");
        stats_.limit = bytes;
    }
    std::uint64_t remaining() const { const std::lock_guard lock(mutex_); return stats_.limit - stats_.live - pending_; }
    std::uint64_t live() const { const std::lock_guard lock(mutex_); return stats_.live; }
    std::uint64_t peak() const { const std::lock_guard lock(mutex_); return stats_.peak_live; }
    std::uint64_t largest() const { const std::lock_guard lock(mutex_); return stats_.largest_allocation; }

    void plan(std::uint64_t bytes) { const std::lock_guard lock(mutex_); plan_locked(bytes); }
    void reject(std::uint64_t bytes) { const std::lock_guard lock(mutex_); reject_locked(bytes); }
    void admit(std::uint64_t bytes) { const std::lock_guard lock(mutex_); admit_locked(bytes); }

    void reserve(std::uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        admit_locked(bytes);
        pending_ += bytes;
    }
    void cancel(std::uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        pending_ -= bytes;
        reject_locked(bytes);
    }
    void abandon(std::uint64_t bytes) { const std::lock_guard lock(mutex_); pending_ -= bytes; }
    void allocated(std::uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        pending_ -= bytes;
        stats_.live += bytes;
        stats_.peak_live = std::max(stats_.peak_live, stats_.live);
        stats_.allocated_total += bytes;
        stats_.largest_allocation=std::max(stats_.largest_allocation,bytes);
        auto& peak = stats_.stage_peak[unsigned(allocation_stage)];
        peak = std::max(peak, stats_.live);
    }
    void released(std::uint64_t bytes) { const std::lock_guard lock(mutex_); stats_.live -= bytes; }
    void record_backing_peak(std::uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        stats_.planned_peak = std::max(stats_.planned_peak,bytes);
        stats_.peak_live = std::max(stats_.peak_live,bytes);
    }
};

inline thread_local MemoryBudget* device_budget;
inline thread_local MemoryBudget* host_budget;
inline thread_local std::pmr::memory_resource* host_resource;

struct DeviceBudgetScope {
    MemoryBudget* previous = device_budget;
    explicit DeviceBudgetScope(MemoryBudget& plan) { device_budget = &plan; }
    ~DeviceBudgetScope() { device_budget = previous; }
};

class HostBudgetResource : public std::pmr::memory_resource {
    MemoryBudget& budget_;

    void* do_allocate(size_t bytes, size_t alignment) override {
        budget_.reserve(bytes);
        try {
            auto* value = std::pmr::new_delete_resource()->allocate(bytes, alignment);
            budget_.allocated(bytes);
            return value;
        } catch (...) {
            budget_.cancel(bytes);
            throw;
        }
    }
    void do_deallocate(void* value, size_t bytes, size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(value, bytes, alignment);
        budget_.released(bytes);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }

public:
    explicit HostBudgetResource(MemoryBudget& plan) : budget_(plan) {}
};

struct HostBudgetScope {
    MemoryBudget* previous = host_budget;
    std::pmr::memory_resource* previous_resource = host_resource;
    HostBudgetResource memory;
    explicit HostBudgetScope(MemoryBudget& plan) : memory(plan) {
        host_budget = &plan;
        host_resource = &memory;
    }
    ~HostBudgetScope() { host_budget = previous; host_resource = previous_resource; }
};

inline auto host_allocator() { return host_resource ? host_resource : std::pmr::get_default_resource(); }

inline thread_local bool dense_progress = false;
inline thread_local unsigned progress_layer = 0;
inline void progress(const char* stage, std::uint64_t done = 0, std::uint64_t total = 0, bool force = false) {
    if (!dense_progress) return;
    static thread_local auto last = std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - last < std::chrono::seconds(5)) return;
    last = now;
    std::fprintf(stderr, "gdsdiff: %s layer=%u/%u work=%llu/%llu host_live=%llu host_peak=%llu host_largest=%llu "
                         "device_live=%llu device_peak=%llu device_largest=%llu\n",
                 stage, progress_layer >> 16, progress_layer & 65535, (unsigned long long)done, (unsigned long long)total,
                 (unsigned long long)host_budget->live(), (unsigned long long)host_budget->peak(), (unsigned long long)host_budget->largest(),
                 (unsigned long long)device_budget->live(), (unsigned long long)device_budget->peak(), (unsigned long long)device_budget->largest());
    std::fflush(stderr);
}

inline void set_stage(Stage stage) {
    allocation_stage = stage;
}

#if CUDART_VERSION >= 13000
inline thread_local cudaMemPool_t comparison_pool;
#endif

// A private stream-ordered pool avoids allocating and synchronizing on
// every temporary GPU array. Only enable it where CUDA exposes a hard
// maximum for the backing pages, not just a soft release threshold.
class DeviceAsyncPool {
#if CUDART_VERSION >= 13000
    cudaMemPool_t pool_ = nullptr, previous_ = comparison_pool;
    std::uint64_t limit_ = 0;
    std::uint64_t* reported_ = nullptr;

    static void settled(cudaError_t status) {
        if (release_error == cudaSuccess) release_error = status;
    }
#endif

public:
    explicit DeviceAsyncPool(bool use,std::uint64_t* peak = nullptr) {
#if CUDART_VERSION >= 13000
        if (!use) return;
        int device = 0, supported = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,device) != cudaSuccess || !supported) {
            (void)cudaGetLastError();
            return;
        }
        limit_ = device_budget->remaining();
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location = {cudaMemLocationTypeDevice,device};
        props.maxSize = limit_;
        if (cudaMemPoolCreate(&pool_,&props) != cudaSuccess) {
            (void)cudaGetLastError();
            pool_ = nullptr;
            return;
        }
        if (cudaMemPoolSetAttribute(pool_,cudaMemPoolAttrReleaseThreshold,&limit_) != cudaSuccess) {
            (void)cudaMemPoolDestroy(pool_);
            (void)cudaGetLastError();
            pool_ = nullptr;
            return;
        }
        comparison_pool = pool_;
        reported_ = peak;
#else
        (void)use; (void)peak;
#endif
    }
    DeviceAsyncPool(const DeviceAsyncPool&) = delete;
    bool active() const {
#if CUDART_VERSION >= 13000
        return pool_ != nullptr;
#else
        return false;
#endif
    }
    ~DeviceAsyncPool() {
#if CUDART_VERSION >= 13000
        if (!pool_) return;
        settled(cudaStreamSynchronize(cudaStreamPerThread));
        std::uint64_t peak = 0;
        settled(cudaMemPoolGetAttribute(pool_,cudaMemPoolAttrReservedMemHigh,&peak));
        if (reported_) *reported_ = peak;
        device_budget->record_backing_peak(peak);
        if (peak > limit_) settled(cudaErrorMemoryAllocation);
        settled(cudaMemPoolTrimTo(pool_,0));
        settled(cudaMemPoolDestroy(pool_));
        comparison_pool = previous_;
#endif
    }
};

inline void* allocate_device_block(size_t bytes) {
    if (!bytes) return nullptr;
    if (device_budget) device_budget->reserve(bytes);
    void* pointer = nullptr;
    const auto status =
#if CUDART_VERSION >= 13000
        comparison_pool ? cudaMallocFromPoolAsync(&pointer,bytes,comparison_pool,cudaStreamPerThread) :
#endif
        cudaMalloc(&pointer, bytes);
    if (status != cudaSuccess && device_budget) device_budget->cancel(bytes);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw WorkspaceLimit(std::string("allocate device buffer: ") + cudaGetErrorString(status));
    }
    check(status, "allocate device buffer");
    if (device_budget) device_budget->allocated(bytes);
    return pointer;
}

inline void release_device_block(void* pointer, size_t bytes) {
    if (!pointer) return;
    const auto status =
#if CUDART_VERSION >= 13000
        comparison_pool ? cudaFreeAsync(pointer,cudaStreamPerThread) :
#endif
        cudaFree(pointer);
    if (status == cudaSuccess && device_budget) device_budget->released(bytes);
    if (release_error == cudaSuccess) release_error = status;
}

class DeviceAllocationCache;
inline thread_local DeviceAllocationCache* device_allocation_cache;

// Recycle stream-ordered scratch in the resident tier. Cached backing
// blocks stay charged to the device ledger until returned to CUDA.
class DeviceAllocationCache {
    struct Block { void* data = nullptr; size_t bytes = 0; };
    static constexpr size_t limit = 192u<<20;
    std::array<Block,128> blocks_{};
    unsigned count_ = 0;
    size_t retained_ = 0;
    DeviceAllocationCache* previous_ = device_allocation_cache;

    static size_t capacity(size_t bytes) {
        const size_t step = bytes < (64u<<10) ? 256 : bytes < (1u<<20) ? (16u<<10) :
                            bytes < (16u<<20) ? (256u<<10) : (1u<<20);
        return bytes > SIZE_MAX-step ? bytes : (bytes+step-1)&~(step-1);
    }

    Block remove(unsigned i) {
        const auto block = blocks_[i];
        retained_ -= block.bytes;
        blocks_[i] = blocks_[--count_];
        return block;
    }

    void evict() {
        const auto block = remove(count_-1);
        release_device_block(block.data,block.bytes);
    }

public:
    explicit DeviceAllocationCache(bool enabled) { if (enabled) device_allocation_cache = this; }
    DeviceAllocationCache(const DeviceAllocationCache&) = delete;
    ~DeviceAllocationCache() {
        while (count_) evict();
        device_allocation_cache = previous_;
    }

    void* allocate(size_t bytes) {
        const auto full = capacity(bytes);
        for (unsigned i = 0; i < count_; ++i) if (blocks_[i].bytes == full) return remove(i).data;
        while (count_ && full > device_budget->remaining()) evict();
        return allocate_device_block(full);
    }

    void release(void* data, size_t bytes) {
        const auto full = capacity(bytes);
        if (full > limit/2 || count_ == blocks_.size() || full > limit-retained_)
            release_device_block(data,full);
        else {
            blocks_[count_++] = {data,full};
            retained_ += full;
        }
    }
};

inline void* allocate_device(size_t bytes) {
    if (!bytes) return nullptr;
    return device_allocation_cache ? device_allocation_cache->allocate(bytes) : allocate_device_block(bytes);
}

inline void release_device(void* pointer, size_t bytes) {
    if (!pointer) return;
    if (device_allocation_cache) device_allocation_cache->release(pointer,bytes);
    else release_device_block(pointer,bytes);
}

struct DeviceScratchAllocator {
    using value_type = char;
    char* allocate(std::ptrdiff_t bytes) { return static_cast<char*>(allocate_device(bytes)); }
    void deallocate(char* pointer, size_t bytes) { release_device(pointer, bytes); }
};

inline auto policy_device() {
    return thrust::cuda::par(DeviceScratchAllocator{});
}

template <class T>
class DeviceBuffer {
    T* data_ = nullptr;
    size_t bytes_;

public:
    explicit DeviceBuffer(size_t size) {
        if (size > SIZE_MAX / sizeof(T)) throw std::range_error("CUDA allocation size overflow");
        bytes_ = sizeof(T) * size;
        data_ = static_cast<T*>(allocate_device(bytes_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { release_device(data_, bytes_); }
    T* get() const { return data_; }
    auto begin() const { return thrust::device_pointer_cast(data_); }
    void upload(const T* source, size_t count, size_t first = 0) const {
        if (first > bytes_ / sizeof(T) || count > bytes_ / sizeof(T) - first)
            throw std::range_error("CUDA upload exceeds device buffer bounds");
        if (count) check(cudaMemcpy(data_ + first, source, count * sizeof(T), cudaMemcpyHostToDevice), "upload device buffer");
    }
    void download(T* destination, size_t count, size_t first = 0) const {
        if (first > bytes_ / sizeof(T) || count > bytes_ / sizeof(T) - first)
            throw std::range_error("CUDA download exceeds device buffer bounds");
        if (count) check(cudaMemcpy(destination, data_ + first, count * sizeof(T), cudaMemcpyDeviceToHost), "download device buffer");
    }
    void clear(size_t count) const {
        if (count) check(cudaMemset(data_, 0, count * sizeof(T)), "clear device buffer");
    }
};

class BlockingStreamWait {
    cudaEvent_t event_ = nullptr;

public:
    BlockingStreamWait() {
        check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming | cudaEventBlockingSync),
              "create CUDA sweep completion event");
    }
    BlockingStreamWait(const BlockingStreamWait&) = delete;
    BlockingStreamWait& operator=(const BlockingStreamWait&) = delete;
    ~BlockingStreamWait() {
        const auto status = cudaEventDestroy(event_);
        if (release_error == cudaSuccess) release_error = status;
    }
    void wait(const char* action) const {
        check(cudaEventRecord(event_, cudaStreamPerThread), "record CUDA sweep completion");
        check(cudaEventSynchronize(event_), action);
    }
};

}  // namespace gdsdiff::cuda_exact
