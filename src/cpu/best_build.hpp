#pragma once

// The fastest x86-64 release build this CPU and OS run, named as ENYO_ARCH
// names it; nullptr when not even x86-64-v2 runs. Header-only and plain C++:
// it is compiled for the x86-64 baseline, before anything newer may run.
inline const char * best_x86_build() {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("x86-64-v4"))
        return __builtin_cpu_supports("avx512vnni") ? "avx512-vnni" : "avx512";
    if (__builtin_cpu_supports("x86-64-v3"))
        return __builtin_cpu_supports("avxvnni") ? "avx2-vnni" : "avx2";
    return __builtin_cpu_supports("x86-64-v2") ? "x86-64-v2" : nullptr;
}

// Not best_x86_build() == build: a slower build runs too.
inline bool runs_x86_build(const char * build) {
    __builtin_cpu_init();
    const auto is = [build](const char * name) { return __builtin_strcmp(build, name) == 0; };
    if (is("avx512-vnni"))
        return __builtin_cpu_supports("x86-64-v4") && __builtin_cpu_supports("avx512vnni");
    if (is("avx512"))
        return __builtin_cpu_supports("x86-64-v4");
    if (is("avx2-vnni"))
        return __builtin_cpu_supports("x86-64-v3") && __builtin_cpu_supports("avxvnni");
    if (is("avx2"))
        return __builtin_cpu_supports("x86-64-v3");
    return __builtin_cpu_supports("x86-64-v2");
}
