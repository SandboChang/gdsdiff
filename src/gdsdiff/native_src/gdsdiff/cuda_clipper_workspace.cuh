#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <new>
#include <type_traits>

namespace gdsdiff::cuda_clipper {

enum class Status : unsigned {
    ok,
    workspace_exhausted,
    coordinate_range,
    invalid_sweep,
    hole_link,
    output_exhausted,
};

// One arena per sweep task. No device heap, exceptions, or process-global scratch.
struct Workspace {
    unsigned char* bytes;
    size_t capacity;
    size_t used = 0;
    Status status = Status::ok;

    __device__ bool ok() const { return status == Status::ok; }
    __device__ void fail(Status reason) { if (ok()) status = reason; }

    template <class T>
    __device__ T* allocate(size_t count = 1) {
        if (!ok()) return nullptr;
        const auto padding = (0 - used) & (alignof(T) - 1);
        if (padding > capacity - used) {
            fail(Status::workspace_exhausted);
            return nullptr;
        }
        const auto first = used + padding;
        if (first > capacity || count > (capacity - first) / sizeof(T)) {
            fail(Status::workspace_exhausted);
            return nullptr;
        }
        auto* result = reinterpret_cast<T*>(bytes + first);
        used = first + count * sizeof(T);
        return result;
    }

    template <class T, class... Args>
    __device__ T* make(Args&&... args) {
        auto* result = allocate<T>();
        return result ? ::new (result) T(static_cast<Args&&>(args)...) : nullptr;
    }
};

template <class T>
class Vector {
    static_assert(std::is_trivially_copyable_v<T>);
    Workspace& workspace_;
    T* data_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;

public:
    using size_type = size_t;
    using value_type = T;
    using iterator = T*;
    using const_iterator = const T*;

    __device__ explicit Vector(Workspace& workspace) : workspace_(workspace) {}
    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;

    __device__ size_t size() const { return size_; }
    __device__ bool empty() const { return !size_; }
    __device__ T* begin() { return data_; }
    __device__ T* end() { return size_ ? data_ + size_ : data_; }
    __device__ const T* begin() const { return data_; }
    __device__ const T* end() const { return size_ ? data_ + size_ : data_; }
    __device__ T& operator[](size_t index) { return data_[index]; }
    __device__ const T& operator[](size_t index) const { return data_[index]; }
    __device__ void clear() { size_ = 0; }
    __device__ void pop_back() { --size_; }

    __device__ bool reserve(size_t n) {
        if (n <= capacity_) return workspace_.ok();
        T* storage = workspace_.allocate<T>(n);
        if (!storage) return false;
        for (size_t i = 0; i < size_; ++i) ::new (storage + i) T(data_[i]);
        data_ = storage;
        capacity_ = n;
        return true;
    }

    __device__ bool push_back(T item) {
        if (size_ == capacity_) {
            if (size_ > SIZE_MAX / 2) { workspace_.fail(Status::workspace_exhausted); return false; }
            if (!reserve(size_ ? size_ * 2 : 4)) return false;
        }
        if (!workspace_.ok()) return false;
        ::new (data_ + size_++) T(item);
        return true;
    }

    __device__ T* insert(T* where, const T* first, const T* last) {
        if (first == last) return where;
        const size_t n = last - first;
        const size_t i = where - data_;
        if (n > SIZE_MAX - size_) { workspace_.fail(Status::workspace_exhausted); return nullptr; }
        if (!reserve(size_ + n)) return nullptr;
        for (size_t end = size_; end > i; --end) ::new (data_ + end + n - 1) T(data_[end - 1]);
        for (size_t k = 0; k < n; ++k) ::new (data_ + i + k) T(first[k]);
        size_ += n;
        return data_ + i;
    }

    __device__ T* insert(T* where, T item) { return insert(where, &item, &item + 1); }
};

template <class T>
__host__ __device__ void swap(T& a, T& b) { T t = a; a = b; b = t; }

template <class T>
__device__ T min(T a, T b) { return a < b ? a : b; }

template <class T>
__device__ T max(T a, T b) { return a < b ? b : a; }

template <class T, class Less>
__host__ __device__ void sift_down(T* items, size_t n, size_t i, Less less) {
    while (i < n / 2) {
        size_t next = 2 * i + 1;
        if (next + 1 < n && less(items[next], items[next + 1])) ++next;
        if (!less(items[i], items[next])) break;
        swap(items[i], items[next]);
        i = next;
    }
}

class Scanbeam {
    struct Less { __device__ bool operator()(long long a, long long b) const { return a < b; } };
    Vector<long long> items_;

public:
    __device__ explicit Scanbeam(Workspace& workspace) : items_(workspace) {}
    __device__ bool empty() const { return items_.empty(); }
    __device__ void clear() { items_.clear(); }
    __device__ long long top() const { return items_[0]; }
    __device__ void push(long long y) {
        if (!items_.push_back(y)) return;
        size_t i = items_.size() - 1;
        while (i && items_[(i - 1) / 2] < items_[i]) {
            swap(items_[i], items_[(i - 1) / 2]);
            i = (i - 1) / 2;
        }
    }
    __device__ void pop() {
        items_[0] = items_[items_.size() - 1];
        items_.pop_back();
        sift_down(items_.begin(), items_.size(), 0, Less{});
    }
};

// Clipper orders equal-Y sweep events with an unstable median-of-three sort.
// Keep its partition and final insertion order rather than changing tie order
// with a stable sort. Sweep values move, but their associated edges do not.
template <class T, class Less>
__host__ __device__ void sort(T* first, T* last, Less less) {
    if (first == last) return;
    const size_t count = last - first;
    struct Range { T* first; T* last; int depth; };
    Range pending[64];
    int depth = 0;
    for (size_t n = count; n > 1; n >>= 1) depth += 2;
    int top = 0;
    pending[top++] = {first, last, depth};
    while (top) {
        auto [left, right, remaining] = pending[--top];
        while (right - left > 16) {
            if (!remaining--) {
                const auto n = size_t(right - left);
                for (size_t i = n / 2; i; --i) sift_down(left, n, i - 1, less);
                for (size_t i = n; i > 1; --i) {
                    swap(left[0], left[i - 1]);
                    sift_down(left, i - 1, 0, less);
                }
                break;
            }
            T* a = left + 1;
            T* b = left + (right - left) / 2;
            T* c = right - 1;
            T* median = less(*a, *b) ? (less(*b, *c) ? b : less(*a, *c) ? c : a)
                                    : (less(*a, *c) ? a : less(*b, *c) ? c : b);
            swap(*left, *median);
            T* lo = left + 1;
            T* hi = right;
            while (true) {
                while (less(*lo, *left)) ++lo;
                --hi;
                while (less(*left, *hi)) --hi;
                if (lo >= hi) break;
                swap(*lo++, *hi);
            }
            pending[top++] = {left, lo, remaining};
            left = lo;
        }
    }
    for (T* p = first + 1; p < last; ++p) {
        const T value = *p;
        T* where = p;
        while (where > first && less(value, where[-1])) {
            where[0] = where[-1];
            --where;
        }
        *where = value;
    }
}

}  // namespace gdsdiff::cuda_clipper
