#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include "strata/platform/cpu_relax.hpp"

namespace strata::core {

// Persistent single-worker launcher owned by Verifier so STRATA_VERIFY_ASYNC_LAUNCH=1
// avoids per-window OS thread creation and cudaSetDevice overhead on Windows WDDM.
class PersistentGraphLauncher {
public:
    PersistentGraphLauncher() = default;
    PersistentGraphLauncher(const PersistentGraphLauncher&) = delete;
    PersistentGraphLauncher& operator=(const PersistentGraphLauncher&) = delete;

    ~PersistentGraphLauncher() {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_one();
            worker_.join();
        }
    }

    void start_launch(cudaGraphExec_t graph, cudaStream_t stream, int device) {
        if (!worker_.joinable()) {
            device_ = device;
            worker_ = std::thread([this] { run_loop(); });
        }
        const uint64_t next = req_.load(std::memory_order_relaxed) + 1;
        graph_ = graph;
        stream_ = stream;
        error_ = cudaSuccess;
        {
            std::lock_guard<std::mutex> lk(mu_);
            req_.store(next, std::memory_order_release);
        }
        cv_.notify_one();
    }

    bool pending() const {
        return done_.load(std::memory_order_acquire) < req_.load(std::memory_order_acquire);
    }

    cudaError_t wait() {
        const uint64_t target = req_.load(std::memory_order_acquire);
        while (done_.load(std::memory_order_acquire) < target) {
            strata_cpu_pause();
        }
        return error_;
    }

    cudaError_t status() const {
        return pending() ? cudaSuccess : error_;
    }

private:
    void run_loop() {
        const cudaError_t dev_err = cudaSetDevice(device_);
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = req_.load(std::memory_order_acquire);
            if (cur == seen) {
                // Short hot spin catches rapid back-to-back launches; CV sleep avoids idle CPU burn.
                for (int s = 0; s < 2048 && (cur = req_.load(std::memory_order_acquire)) == seen; ++s) {
                    strata_cpu_pause();
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    cur = req_.load(std::memory_order_acquire);
                    return cur != seen || stop_;
                });
                if (stop_ && cur == seen) return;
            }
            cudaError_t e = dev_err;
            if (e == cudaSuccess) e = cudaGraphLaunch(graph_, stream_);
            if (e == cudaSuccess) (void) cudaStreamQuery(stream_);
            error_ = e;
            seen = cur;
            done_.store(cur, std::memory_order_release);
        }
    }

    int device_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> req_{0};
    std::atomic<uint64_t> done_{0};
    bool stop_ = false;
    cudaGraphExec_t graph_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaError_t error_ = cudaSuccess;
    std::thread worker_;
};

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits,
                    PersistentGraphLauncher* pool = nullptr)
        : stream_(stream), release_waits_(std::move(release_waits)), pool_(threaded ? pool : nullptr) {
        if (threaded && pool_ != nullptr) {
            pool_->start_launch(graph, stream_, device);
        } else if (threaded) {
            pending_.store(true);
            worker_ = std::thread([this, graph, device] {
                auto error = cudaSetDevice(device);
                if (error == cudaSuccess) error = cudaGraphLaunch(graph, stream_);
                error_ = error;
                pending_.store(false, std::memory_order_release);
            });
        } else {
            error_ = cudaGraphLaunch(graph, stream_);
        }
    }
    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;

    ~HostGraphLaunch() {
        // On an early service failure, release the GPU's mapped waits before
        // joining a launcher that may be blocked behind those waits.
        if (pool_ != nullptr && !finished_) {
            if (pool_->pending()) release_waits_();
            (void) pool_->wait();
            return;
        }
        if (worker_.joinable() && !finished_) release_waits_();
        if (worker_.joinable()) worker_.join();
    }

    bool pending() const {
        if (pool_ != nullptr) return pool_->pending();
        return pending_.load(std::memory_order_acquire);
    }
    cudaError_t status() const {
        if (pool_ != nullptr) return pool_->status();
        return pending() ? cudaSuccess : error_;
    }
    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        const cudaError_t st = status();
        if (st != cudaSuccess) return st;
        return cudaStreamQuery(stream_);
    }
    cudaError_t finish() {
        if (pool_ != nullptr) {
            error_ = pool_->wait();
            finished_ = true;
            return error_;
        }
        if (worker_.joinable()) worker_.join();
        finished_ = true;
        return error_;
    }

private:
    cudaStream_t stream_;
    std::function<void()> release_waits_;
    PersistentGraphLauncher* pool_ = nullptr;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
    std::thread worker_;
    bool finished_ = false;
};

} // namespace strata::core
