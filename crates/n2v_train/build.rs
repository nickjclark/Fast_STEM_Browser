// The program links only libtorch's CPU part (c10, torch_cpu), never its CUDA library, so the same program
// starts with either the CUDA or the CPU-only libraries on its path. src/gpu.rs loads the CUDA library at
// start-up when it is there. tch-rs asks to link torch_cuda when building against a CUDA libtorch; nothing
// uses its symbols, so the linker leaves it out (MSVC always, Linux with --as-needed, which Rust passes).
fn main() {
    // src/shim.cpp: libtorch settings tch-rs does not expose (bfloat16 autocast, TF32, GPU memory, card name,
    // loading the CUDA library)
    let lt = std::path::PathBuf::from(std::env::var("LIBTORCH").expect("set LIBTORCH"));
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let mut b = cc::Build::new();
    b.cpp(true).warnings(false).file("src/shim.cpp")
        .include(lt.join("include")).include(lt.join("include/torch/csrc/api/include"));
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        b.flag("/std:c++17").flag("/EHsc").define("NOMINMAX", None);
    } else {
        b.flag("-std=c++17");
        if os == "linux" { b.define("_GLIBCXX_USE_CXX11_ABI", "1"); }
    }
    b.compile("n2v_shim");
    println!("cargo:rerun-if-changed=src/shim.cpp");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rustc-link-search=native={}", lt.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=c10");
    println!("cargo:rustc-link-lib=dylib=torch_cpu");
    // dlopen and dlsym (in libc itself on newer Linux; libdl is then an empty stand-in)
    if os == "linux" { println!("cargo:rustc-link-lib=dylib=dl"); }
}
