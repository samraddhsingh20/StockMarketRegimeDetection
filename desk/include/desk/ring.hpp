#pragma once
// Hands records from one thread to one other thread without locks. Size must be a power of two.
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace desk {

template <class T>
class Ring {
public:
    explicit Ring(std::size_t size) : slots_(size), mask_(size - 1) {}

    // Waits when full: nothing is ever dropped, and stalls() says how often that happened.
    void push(const T& x) {
        const auto h = head_.load(std::memory_order_relaxed);
        if (h - seen_ == slots_.size() && h - (seen_ = tail_.load(std::memory_order_acquire)) == slots_.size()) {
            ++stalls_;
            while (h - (seen_ = tail_.load(std::memory_order_acquire)) == slots_.size()) std::this_thread::yield();
        }
        slots_[h & mask_] = x;
        head_.store(h + 1, std::memory_order_release);
    }
    bool pop(T& x) {
        const auto t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_acquire)) return false;
        x = slots_[t & mask_];
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }
    long stalls() const { return stalls_; }  // for the pushing thread only

private:
    std::vector<T> slots_;
    std::size_t mask_;
    alignas(128) std::atomic<std::size_t> head_{0};
    std::size_t seen_ = 0;  // the pushing thread's last look at tail_
    long stalls_ = 0;
    alignas(128) std::atomic<std::size_t> tail_{0};
};

}  // namespace desk
