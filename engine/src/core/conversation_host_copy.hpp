#pragma once

#include "strata/core/progress.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core::conversation_detail {
struct HostCopySpan {
    uint8_t* dst;
    const uint8_t* src;
    size_t n;
};

class HostCopyPool {
public:
    template <class Launch>
    static std::unique_ptr<HostCopyPool> create(int total_threads, Launch launch) noexcept {
        try {
            // Construct the owner before launching any worker so rollback runs even on a partial launch.
            auto pool = std::make_unique<HostCopyPool>();
            const int n = std::max(0, total_threads - 1);
            pool->workers_.reserve((size_t) n);
            for (int i = 0; i < n; ++i)
                pool->workers_.push_back(launch([p = pool.get()] { p->worker(); }));
            return pool;
        } catch (...) {
            return nullptr;  // No work has been dispatched. The caller copies all spans synchronously.
        }
    }

    ~HostCopyPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) w.join();
    }

    void run(const std::vector<HostCopySpan>& tasks) {
        if (tasks.empty()) return;
        if (workers_.empty() || tasks.size() <= 1) {
            for (const auto& t : tasks) {
                std::memcpy(t.dst, t.src, t.n);
                core::progress_beat();
            }
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_tasks_ = &tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_.store((int) workers_.size(), std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();
        drain(tasks);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        cur_tasks_ = nullptr;
    }

private:
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            const std::vector<HostCopySpan>* tasks = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return stopping_ || gen_ != seen; });
                if (stopping_) return;
                seen = gen_;
                tasks = cur_tasks_;
            }
            if (tasks != nullptr) drain(*tasks);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    void drain(const std::vector<HostCopySpan>& tasks) {
        const size_t total = tasks.size();
        for (;;) {
            const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) return;
            const HostCopySpan& t = tasks[idx];
            std::memcpy(t.dst, t.src, t.n);
            core::progress_beat();
        }
    }

    bool stopping_ = false;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    const std::vector<HostCopySpan>* cur_tasks_ = nullptr;
    std::atomic<size_t> next_idx_{0};
    std::atomic<int> remaining_{0};
    std::vector<std::thread> workers_;
};

inline void copy_host_spans(HostCopyPool* pool, const std::vector<HostCopySpan>& spans) {
    constexpr size_t kChunk = (size_t) 4 << 20;   // 4 MiB sub-spans for even thread load balancing
    std::vector<HostCopySpan> chunks;
    if (pool) chunks.reserve(spans.size() * 2);
    for (const auto& s : spans) {
        if (s.n == 0) continue;
        size_t off = 0;
        while (off < s.n) {
            const size_t piece = std::min(kChunk, s.n - off);
            if (pool) {
                chunks.push_back({s.dst + off, s.src + off, piece});
            } else {
                std::memcpy(s.dst + off, s.src + off, piece);
                core::progress_beat();
            }
            off += piece;
        }
    }
    if (pool) pool->run(chunks);
}
} // namespace strata::core::conversation_detail
