// Standalone CPU test: cl /std:c++17 /EHsc /O2 /Iengine/include engine/src/core/conversation_host_copy_test.cpp
#include "conversation_host_copy.hpp"

#include <cstdio>
#include <system_error>

using namespace strata::core::conversation_detail;

int main() {
    std::vector<uint8_t> src((4u << 20) + 137), expected(src.size()), actual(src.size());
    auto copy = [&](HostCopyPool* pool, std::vector<uint8_t>& dst) {
        copy_host_spans(pool, {{dst.data(), src.data(), 31}, {nullptr, nullptr, 0},
                               {dst.data() + 31, src.data() + 31, src.size() - 31}});
    };
    auto normal = HostCopyPool::create(8, [](auto work) { return std::thread(work); });
    if (!normal) return 1;
    for (int k = 1; k <= 7; ++k) {
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 73 + (i >> 16) + k);
        copy(normal.get(), expected);
        if (expected != src) return 2;

        int attempts = 0;
        std::atomic<int> exited{0};
        auto failed = HostCopyPool::create(8, [&](auto work) {
            if (++attempts == k)
                throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
            return std::thread([work, &exited] {
                work();
                ++exited;
            });
        });
        if (failed || attempts != k || exited != k - 1) return 3;
        copy(failed.get(), actual);
        if (actual != expected) return 4;
    }
    std::puts("PASS: launches 1..7 failed, all workers joined, fallback matches reused 8-thread pool");
}
