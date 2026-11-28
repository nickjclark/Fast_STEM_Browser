// Settings libtorch has but tch-rs doesn't expose. Compiled against libtorch's headers by build.rs.
#include <ATen/autocast_mode.h>
#include <ATen/Context.h>

extern "C" void shim_autocast_bf16(int on) {
    at::autocast::set_autocast_dtype(at::kCUDA, on ? at::kBFloat16 : at::kHalf);
}

extern "C" void shim_allow_tf32(int on) {
    at::globalContext().setAllowTF32CuDNN(on != 0);
    at::globalContext().setAllowTF32CuBLAS(on != 0);
}

extern "C" int shim_tf32_allowed() { return at::globalContext().allowTF32CuDNN() ? 1 : 0; }

// GPU memory: libtorch's allocator (no CUDA headers needed) and CUDA's own count of free memory, which
// includes other programs (the same call as torch.cuda.mem_get_info), looked up in the CUDA runtime that
// torch_cuda loaded. Nothing here links to a CUDA library; without one these return an error.
#include <ATen/DeviceAccelerator.h>
#include <cstddef>
#include <cstdint>
#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall GetModuleHandleA(const char*);
extern "C" __declspec(dllimport) void* __stdcall GetProcAddress(void*, const char*);
static void* cuda_symbol(const char* name) {
    void* m = GetModuleHandleA("cudart64_12.dll");
    return m ? GetProcAddress(m, name) : nullptr;
}
#else
#include <dlfcn.h>
static void* cuda_symbol(const char* name) { return dlsym(RTLD_DEFAULT, name); }
#endif

extern "C" void shim_empty_cache() { at::accelerator::emptyCache(); }

// The card's compute capability as major x 10 + minor (8.6 gives 86), or -1 if unknown.
extern "C" int shim_compute_capability(int device) {
    using F = int (*)(int*, int, int);
    static F f = reinterpret_cast<F>(cuda_symbol("cudaDeviceGetAttribute"));
    if (!f) return -1;
    int major = 0, minor = 0;
    if (f(&major, 75, device) != 0 || f(&minor, 76, device) != 0) return -1;  // cudaDevAttrComputeCapabilityMajor, Minor
    return major * 10 + minor;
}

// 0 on success
extern "C" int shim_free_memory(uint64_t* free_bytes, uint64_t* total_bytes) {
    using F = int (*)(size_t*, size_t*);
    static F f = reinterpret_cast<F>(cuda_symbol("cudaMemGetInfo"));
    if (!f) return -1;
    size_t a = 0, b = 0;
    int e = f(&a, &b);
    *free_bytes = a;
    *total_bytes = b;
    return e;
}

extern "C" void shim_mem_stats(int device, int64_t* allocated, int64_t* reserved, int64_t* peak) {
    auto s = at::accelerator::getDeviceStats(static_cast<c10::DeviceIndex>(device));
    auto i = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    *allocated = s.allocated_bytes[i].current;
    *reserved = s.reserved_bytes[i].current;
    *peak = s.allocated_bytes[i].peak;
}

extern "C" void shim_reset_peak(int device) { at::accelerator::resetPeakStats(static_cast<c10::DeviceIndex>(device)); }

// Free memory from the NVIDIA driver (NVML), which ships with the driver on Windows and Linux (on a Mac
// it isn't found, and these return an error). On Windows
// cudaMemGetInfo doesn't count other programs' memory until the card is nearly full; NVML does.
#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryA(const char*);
static void* nvml_lib() { static void* h = LoadLibraryA("nvml.dll"); return h; }
static void* nvml_symbol(const char* name) { void* h = nvml_lib(); return h ? GetProcAddress(h, name) : nullptr; }
#else
static void* nvml_lib() { static void* h = dlopen("libnvidia-ml.so.1", RTLD_LAZY); return h; }
static void* nvml_symbol(const char* name) { void* h = nvml_lib(); return h ? dlsym(h, name) : nullptr; }
#endif

// libtorch's CUDA library, loaded at start-up if it is on the library path (PATH on Windows,
// LD_LIBRARY_PATH on Linux). The program links only libtorch's CPU part, so it starts with either the
// CUDA or the CPU-only libraries; loading torch_cuda runs its start-up code, which registers CUDA with
// libtorch. Must run before anything asks libtorch about CUDA. 1 if loaded, else 0 with the reason in why.
#include <cstdio>
#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryW(const wchar_t*);
extern "C" __declspec(dllimport) unsigned long __stdcall GetLastError();
extern "C" __declspec(dllimport) int __stdcall SetThreadErrorMode(unsigned long, unsigned long*);
extern "C" int shim_load_cuda(char* why, unsigned length) {
    // no message boxes from Windows if a library is missing or damaged
    unsigned long old = 0;
    SetThreadErrorMode(0x0001 | 0x8000, &old);  // SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX
    void* h = LoadLibraryW(L"torch_cuda.dll");
    unsigned long e = h ? 0 : GetLastError();
    SetThreadErrorMode(old, nullptr);
    if (h) return 1;
    if (e == 126) std::snprintf(why, length, "torch_cuda.dll or a library it needs not found");
    else std::snprintf(why, length, "torch_cuda.dll: Windows error %lu", e);
    return 0;
}
#elif defined(__APPLE__)
extern "C" int shim_load_cuda(char* why, unsigned length) {
    std::snprintf(why, length, "no CUDA on a Mac");
    return 0;
}
#else
extern "C" int shim_load_cuda(char* why, unsigned length) {
    if (dlopen("libtorch_cuda.so", RTLD_NOW | RTLD_GLOBAL)) return 1;
    const char* e = dlerror();
    std::snprintf(why, length, "%s", e ? e : "libtorch_cuda.so not loaded");
    return 0;
}
#endif

// Waits for the work queued on the GPU (used for the Mac's GPU; CUDA has its own call in tch-rs).
extern "C" void shim_synchronize(int device) {
    at::accelerator::synchronizeDevice(static_cast<c10::DeviceIndex>(device));
}

// 0 on success. index: NVML's device index (the same as CUDA's on a one-GPU machine).
extern "C" int shim_free_nvml(unsigned index, uint64_t* free_bytes) {
    struct Memory { unsigned long long total, free, used; };
    using Init = int (*)();
    using Handle = int (*)(unsigned, void**);
    using Info = int (*)(void*, Memory*);
    static Init init = reinterpret_cast<Init>(nvml_symbol("nvmlInit_v2"));
    static Handle handle = reinterpret_cast<Handle>(nvml_symbol("nvmlDeviceGetHandleByIndex_v2"));
    static Info info = reinterpret_cast<Info>(nvml_symbol("nvmlDeviceGetMemoryInfo"));
    if (!init || !handle || !info) return -1;
    static int started = init();
    if (started != 0) return started;
    void* d = nullptr;
    if (int e = handle(index, &d)) return e;
    Memory m{};
    if (int e = info(d, &m)) return e;
    *free_bytes = m.free;
    return 0;
}

// The card's name from NVML, as the driver reports it. 0 on success.
extern "C" int shim_device_name(unsigned index, char* name, unsigned length) {
    using Init = int (*)();
    using Handle = int (*)(unsigned, void**);
    using Name = int (*)(void*, char*, unsigned);
    static Init init = reinterpret_cast<Init>(nvml_symbol("nvmlInit_v2"));
    static Handle handle = reinterpret_cast<Handle>(nvml_symbol("nvmlDeviceGetHandleByIndex_v2"));
    static Name get = reinterpret_cast<Name>(nvml_symbol("nvmlDeviceGetName"));
    if (!init || !handle || !get) return -1;
    static int started = init();
    if (started != 0) return started;
    void* d = nullptr;
    if (int e = handle(index, &d)) return e;
    return get(d, name, length);
}

// Autocast on the card without tch-rs's deprecated calls (which warn on every use). Returns the previous state.
extern "C" int shim_autocast_cuda(int on) {
    bool prev = at::autocast::is_autocast_enabled(at::kCUDA);
    at::autocast::set_autocast_enabled(at::kCUDA, on != 0);
    return prev ? 1 : 0;
}
// The same on the processor, in bfloat16.
extern "C" int shim_autocast_cpu(int on) {
    bool prev = at::autocast::is_autocast_enabled(at::kCPU);
    at::autocast::set_autocast_dtype(at::kCPU, at::kBFloat16);
    at::autocast::set_autocast_enabled(at::kCPU, on != 0);
    return prev ? 1 : 0;
}
extern "C" int shim_autocast_nesting(int up) {
    return up ? at::autocast::increment_nesting() : at::autocast::decrement_nesting();
}
extern "C" void shim_autocast_clear_cache() { at::autocast::clear_cache(); }

// libtorch's warnings, each distinct one written to standard error once (some repeat on every call).
#include <c10/util/Exception.h>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
struct OnceHandler : c10::WarningHandler {
    std::set<std::string> seen;
    std::mutex m;
    void process(const c10::Warning& w) override {
        std::lock_guard<std::mutex> g(m);
        if (seen.insert(w.msg()).second) std::fprintf(stderr, "libtorch: %s\n", w.msg().c_str());
    }
};
extern "C" void shim_warn_once() {
    static OnceHandler h;
    c10::WarningUtils::set_warning_handler(&h);
}
