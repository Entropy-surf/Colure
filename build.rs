use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        let cuda_path = env::var("CUDA_PATH")
            .or_else(|_| env::var("CUDA_HOME"))
            .unwrap_or_else(|_| {
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5".to_string()
            });
        let lib_dir = PathBuf::from(&cuda_path).join("lib").join("x64");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=nvrtc");
        println!("cargo:rustc-link-lib=dylib=cublas");
    }
}
