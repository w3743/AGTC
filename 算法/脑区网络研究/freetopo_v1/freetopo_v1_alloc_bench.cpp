#include "freetopo_v1_runtime.hpp"
#include "../edge_adversarial_v1_world.hpp"

#include <cstdlib>
#include <iostream>
#include <new>

namespace freetopo::allocation_probe {

bool measure = false;
std::uint64_t allocations = 0;

void account() { allocations += measure; }

}  // namespace freetopo::allocation_probe

using freetopo::allocation_probe::account;

// Link with --wrap to count C allocations from the runtime translation unit.
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
int __real_posix_memalign(void**, std::size_t, std::size_t);

void* __wrap_malloc(std::size_t n) { account(); return __real_malloc(n); }
void* __wrap_calloc(std::size_t n, std::size_t size) { account(); return __real_calloc(n, size); }
void* __wrap_realloc(void* p, std::size_t n) { account(); return __real_realloc(p, n); }
void* __wrap_aligned_alloc(std::size_t alignment, std::size_t n) {
    account();
    return __real_aligned_alloc(alignment, n);
}
int __wrap_posix_memalign(void** p, std::size_t alignment, std::size_t n) {
    account();
    return __real_posix_memalign(p, alignment, n);
}
}

void* operator new(std::size_t n) {
    if (auto* pointer = __wrap_malloc(n ? n : 1)) return pointer;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    void* pointer = nullptr;
    if (__wrap_posix_memalign(&pointer, static_cast<std::size_t>(alignment), n ? n : 1) == 0) return pointer;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n, std::align_val_t alignment) { return ::operator new(n, alignment); }

[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
[[gnu::noinline]] void operator delete(void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::operator delete(p); }

#ifndef FREETOPO_ALLOCATOR_ONLY
int main(int argc, char** argv) {
    using freetopo::allocation_probe::allocations;
    using freetopo::allocation_probe::measure;
    namespace ft = freetopo::v1;
    if (argc < 2) return 2;

    // Positive control for the tracker. An indirect call avoids new-expression elision.
    void* (*volatile allocate)(std::size_t) = ::operator new;
    measure = true;
    void* p = allocate(64);
    measure = false;
    ::operator delete(p);
    if (allocations != 1) return 3;
    allocations = 0;

    std::uint64_t inference = 0, updates = 0, recruitment = 0, frozen = 0;
    double checksum = 0.;
    for (int model = 1; model < argc; ++model) {
        for (const bool mixed : {false, true}) {
            ft::Runtime rt;
            std::ifstream checkpoint(argv[model], std::ios::binary);
            if (!rt.load(checkpoint) || !rt.model.delta.enabled) return 4;
            edge_adversarial::LifetimeWorld world(2605901u + 38959u * (model - 1), mixed);
            for (int regime = 0; regime < ft::groups; ++regime) {
                for (int t = 0; t < 12000; ++t) {
                    const auto observation = world.next(regime);
                    ft::Delivery delivery{rt.tick, true, observation.target, observation.label};
                    if (t % 10 == 0) delivery.target[0] += 1.f;
                    const ft::DeltaEvent delta{t % 12 == 0 ? 0 : -1, 0, {0.5f}, 1.f};
                    const auto previous = rt.allocated;
                    measure = true;
                    const auto y = rt.step_and_learn(observation.frame, &delivery, &delta);
                    measure = false;
                    recruitment += rt.allocated - previous;
                    ++updates;
                    checksum += y[0] + rt.delta_read[0];
                }
            }
            for (const auto& bank : rt.bank) frozen += bank.freeze != 0;
            for (int regime = ft::groups - 1; regime >= 0; --regime) {
                for (int t = 0; t < 2048; ++t) {
                    const auto observation = world.next(regime);
                    const ft::DeltaEvent delta{-1, 0, {}, 0.f};
                    measure = true;
                    const auto y = rt.step(observation.frame, &delta);
                    measure = false;
                    ++inference;
                    checksum += y[0] + rt.delta_read[0];
                }
            }
        }
    }
    const bool passed = allocations == 0 && recruitment > 0 && frozen > 0 && std::isfinite(checksum);
    std::cout << "{\"passed\":" << std::boolalpha << passed << ",\"allocation_calls\":" << allocations
              << ",\"positive_control_calls\":1,\"step_calls\":" << inference
              << ",\"step_and_learn_calls\":" << updates << ",\"automatic_recruits\":" << recruitment
              << ",\"frozen_groups\":" << frozen << ",\"checksum\":" << checksum << "}\n";
    return passed ? 0 : 1;
}
#endif
