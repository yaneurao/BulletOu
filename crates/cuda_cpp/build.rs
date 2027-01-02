use std::{env, path::PathBuf};

fn cuda_path() -> PathBuf {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH_V13_1");
    println!("cargo:rerun-if-env-changed=CUDA_PATH_V13_0");
    println!("cargo:rerun-if-env-changed=CUDA_PATH_V12_9");
    println!("cargo:rerun-if-env-changed=CUDA_PATH_V12_8");

    for name in ["CUDA_PATH", "CUDA_PATH_V13_1", "CUDA_PATH_V13_0", "CUDA_PATH_V12_9", "CUDA_PATH_V12_8"] {
        if let Ok(value) = env::var(name) {
            let path = PathBuf::from(value);
            if path.exists() {
                return path;
            }
        }
    }

    panic!("CUDA_PATH is not set; install the NVIDIA CUDA Toolkit or set CUDA_PATH to its install directory");
}

fn main() {
    let cuda = cuda_path();
    let include = cuda.join("include");
    let lib_dir = if cfg!(target_os = "windows") { cuda.join("lib/x64") } else { cuda.join("lib64") };

    if !include.exists() {
        panic!("CUDA include directory does not exist: {}", include.display());
    }
    if !lib_dir.exists() {
        panic!("CUDA library directory does not exist: {}", lib_dir.display());
    }

    println!("cargo:rerun-if-changed=cpp/bulletou_cuda_backend.cu");
    println!("cargo:rerun-if-changed=cpp/batch_norm.cuh");
    println!("cargo:rerun-if-changed=cpp/bn_qat.cuh");
    println!("cargo:rerun-if-changed=cpp/sfnn2_dense.cuh");
    println!("cargo:rerun-if-changed=cpp/sfnn2_ft.cuh");
    println!("cargo:rerun-if-changed=cpp/sfnn2_threat.cuh");
    println!("cargo:rerun-if-changed=cpp/sfnn2_sampling.cuh");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");

    let mut build = cc::Build::new();
    build.cuda(true);
    build.cudart("shared");
    build.cargo_warnings(false);
    build.include(include);
    build.file("cpp/bulletou_cuda_backend.cu");
    build.flag("-std=c++17");
    build.flag("-O3");
    build.flag("--use_fast_math");
    // cc's generic flag probe invokes nvcc as its own host compiler on Windows.
    // Query the actual compiler instead and retain compatibility with older toolkits.
    println!("cargo:rerun-if-env-changed=BULLETOU_NVCC_SPLIT_COMPILE");
    println!("cargo:rerun-if-env-changed=NVCC_PREPEND_FLAGS");
    println!("cargo:rerun-if-env-changed=NVCC_APPEND_FLAGS");
    let split = env::var("BULLETOU_NVCC_SPLIT_COMPILE").unwrap_or_else(|_| "0".to_string());
    if split != "off" {
        let threads = split.parse::<usize>().expect("BULLETOU_NVCC_SPLIT_COMPILE must be 'off' or a non-negative integer");
        let mut probe = build.get_compiler().to_command();
        let supports_split = probe.arg("--help").output().ok().is_some_and(|out| {
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("--split-compile <")
        });
        if supports_split {
            build.flag(format!("--split-compile={threads}"));
        }
    }
    build.compile("bulletou_cuda_cpp_backend");
}
