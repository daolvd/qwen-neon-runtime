use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    let verify_metal_modules = [
        "qgemm",
        "moe_decode",
        "moe_prefill",
        "gdn",
        "qsa_ple_mtp",
        "hc_shexp",
        "dflash2",
    ];

    println!("cargo:rerun-if-changed=src/iq_exact.c");
    println!("cargo:rerun-if-changed=src/metal_bridge.m");
    println!("cargo:rerun-if-changed=src/vision_bridge.m");
    println!("cargo:rerun-if-changed=src/rag_bridge.m");
    println!("cargo:rerun-if-changed=shaders/qwen4_abi.h");
    println!("cargo:rerun-if-changed=shaders/verify/common_dequant.h");
    for module in verify_metal_modules {
        println!("cargo:rerun-if-changed=shaders/verify/{module}.metal");
    }
    println!("cargo:rerun-if-changed=shaders/qwen4_vision.metal");
    println!("cargo:rerun-if-changed=shaders/qwen35_rag.metal");
    println!("cargo:rerun-if-changed=specs/ggml_common_ref.h");
    println!("cargo:rerun-if-env-changed=QWEN4_C_MCPU");

    // 1) Compile bit-exact GGML IQ1_M..IQ3_S C/NEON kernels (`src/iq_exact.c`)
    let c_mcpu = env::var("QWEN4_C_MCPU").unwrap_or_else(|_| "native".to_string());
    let mcpu_flag = format!("-mcpu={c_mcpu}");
    let iq_obj = out_dir.join("iq_exact.o");
    let iq_lib = out_dir.join("libiq_exact.a");
    let st = Command::new("/usr/bin/clang")
        .args([
            "-O3",
            mcpu_flag.as_str(),
            "-ffast-math",
            "-I",
            manifest_dir.join("specs").to_str().unwrap(),
            "-c",
            manifest_dir.join("src/iq_exact.c").to_str().unwrap(),
            "-o",
            iq_obj.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke clang for iq_exact.c");
    assert!(st.success(), "clang failed compiling src/iq_exact.c");

    let st = Command::new("/usr/bin/ar")
        .args(["crus", iq_lib.to_str().unwrap(), iq_obj.to_str().unwrap()])
        .status()
        .expect("Failed to invoke ar for libiq_exact.a");
    assert!(st.success(), "ar failed creating libiq_exact.a");

    // 2) Compile Objective-C ARC Zero-Copy Metal Bridge (`src/metal_bridge.m`)
    let mtl_obj = out_dir.join("metal_bridge.o");
    let mtl_lib = out_dir.join("libmetal_bridge.a");
    let st = Command::new("/usr/bin/clang")
        .args([
            "-O3",
            "-fobjc-arc",
            "-I",
            manifest_dir.join("shaders").to_str().unwrap(),
            "-c",
            manifest_dir.join("src/metal_bridge.m").to_str().unwrap(),
            "-o",
            mtl_obj.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke clang for metal_bridge.m");
    assert!(st.success(), "clang failed compiling src/metal_bridge.m");

    let st = Command::new("/usr/bin/ar")
        .args(["crus", mtl_lib.to_str().unwrap(), mtl_obj.to_str().unwrap()])
        .status()
        .expect("Failed to invoke ar for libmetal_bridge.a");
    assert!(st.success(), "ar failed creating libmetal_bridge.a");

    // 2b) Compile Objective-C ARC Vision Metal + ImageIO/CoreGraphics Bridge (`src/vision_bridge.m`)
    let vis_obj = out_dir.join("vision_bridge.o");
    let vis_lib = out_dir.join("libvision_bridge.a");
    let st = Command::new("/usr/bin/clang")
        .args([
            "-O3",
            "-fobjc-arc",
            "-c",
            manifest_dir.join("src/vision_bridge.m").to_str().unwrap(),
            "-o",
            vis_obj.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke clang for vision_bridge.m");
    assert!(st.success(), "clang failed compiling src/vision_bridge.m");

    let st = Command::new("/usr/bin/ar")
        .args(["crus", vis_lib.to_str().unwrap(), vis_obj.to_str().unwrap()])
        .status()
        .expect("Failed to invoke ar for libvision_bridge.a");
    assert!(st.success(), "ar failed creating libvision_bridge.a");

    // 2c) Compile Objective-C ARC Qwen3.5-4B NeuralRAG Bridge (`src/rag_bridge.m`)
    let rag_obj = out_dir.join("rag_bridge.o");
    let rag_lib = out_dir.join("librag_bridge.a");
    let st = Command::new("/usr/bin/clang")
        .args([
            "-O3",
            "-fobjc-arc",
            "-c",
            manifest_dir.join("src/rag_bridge.m").to_str().unwrap(),
            "-o",
            rag_obj.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke clang for rag_bridge.m");
    assert!(st.success(), "clang failed compiling src/rag_bridge.m");

    let st = Command::new("/usr/bin/ar")
        .args(["crus", rag_lib.to_str().unwrap(), rag_obj.to_str().unwrap()])
        .status()
        .expect("Failed to invoke ar for librag_bridge.a");
    assert!(st.success(), "ar failed creating librag_bridge.a");

    // 3) Precompile modular Apple Metal 3.1 kernels (`shaders/verify/*.metal` -> `qwen4_verify.metallib`)
    let mut air_paths: Vec<PathBuf> = Vec::with_capacity(verify_metal_modules.len());
    for module in verify_metal_modules {
        let src_path = manifest_dir.join(format!("shaders/verify/{module}.metal"));
        let air_path = out_dir.join(format!("{module}.air"));
        let st = Command::new("/usr/bin/xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-O3",
                "-std=metal3.1",
                "-I",
                manifest_dir.join("shaders").to_str().unwrap(),
                "-I",
                manifest_dir.join("specs").to_str().unwrap(),
                "-c",
                src_path.to_str().unwrap(),
                "-o",
                air_path.to_str().unwrap(),
            ])
            .status()
            .unwrap_or_else(|e| panic!("Failed to invoke xcrun metal for {module}.metal: {e}"));
        assert!(
            st.success(),
            "xcrun metal failed compiling shaders/verify/{module}.metal"
        );
        air_paths.push(air_path);
    }

    let metallib_path = out_dir.join("qwen4_verify.metallib");
    let mut metallib_cmd = Command::new("/usr/bin/xcrun");
    metallib_cmd.args(["-sdk", "macosx", "metallib"]);
    for air_path in &air_paths {
        metallib_cmd.arg(air_path);
    }
    metallib_cmd.args(["-o", metallib_path.to_str().unwrap()]);
    let st = metallib_cmd
        .status()
        .expect("Failed to invoke xcrun metallib");
    assert!(
        st.success(),
        "xcrun metallib failed creating qwen4_verify.metallib"
    );

    // 3b) Precompile Native Vision Metal 3.1 Kernels (`shaders/qwen4_vision.metal` -> `qwen4_vision.metallib`)
    let vis_air_path = out_dir.join("qwen4_vision.air");
    let vis_metallib_path = out_dir.join("qwen4_vision.metallib");
    let st = Command::new("/usr/bin/xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-std=metal3.1",
            "-c",
            manifest_dir
                .join("shaders/qwen4_vision.metal")
                .to_str()
                .unwrap(),
            "-o",
            vis_air_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke xcrun metal for qwen4_vision.metal");
    assert!(
        st.success(),
        "xcrun metal failed compiling shaders/qwen4_vision.metal"
    );

    let st = Command::new("/usr/bin/xcrun")
        .args([
            "-sdk",
            "macosx",
            "metallib",
            vis_air_path.to_str().unwrap(),
            "-o",
            vis_metallib_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke xcrun metallib for qwen4_vision.metallib");
    assert!(
        st.success(),
        "xcrun metallib failed creating qwen4_vision.metallib"
    );

    // 3c) Precompile Qwen3.5-4B NeuralRAG Metal 3.1 Kernels (`shaders/qwen35_rag.metal` -> `qwen35_rag.metallib`)
    let rag_air_path = out_dir.join("qwen35_rag.air");
    let rag_metallib_path = out_dir.join("qwen35_rag.metallib");
    let st = Command::new("/usr/bin/xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-std=metal3.1",
            "-c",
            manifest_dir
                .join("shaders/qwen35_rag.metal")
                .to_str()
                .unwrap(),
            "-o",
            rag_air_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke xcrun metal for qwen35_rag.metal");
    assert!(
        st.success(),
        "xcrun metal failed compiling shaders/qwen35_rag.metal"
    );

    let st = Command::new("/usr/bin/xcrun")
        .args([
            "-sdk",
            "macosx",
            "metallib",
            rag_air_path.to_str().unwrap(),
            "-o",
            rag_metallib_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke xcrun metallib for qwen35_rag.metallib");
    assert!(
        st.success(),
        "xcrun metallib failed creating qwen35_rag.metallib"
    );

    println!(
        "cargo:rustc-env=QWEN4_METALLIB_PATH={}",
        metallib_path.display()
    );
    println!(
        "cargo:rustc-env=QWEN4_VISION_METALLIB_PATH={}",
        vis_metallib_path.display()
    );
    println!(
        "cargo:rustc-env=QWEN35_RAG_METALLIB_PATH={}",
        rag_metallib_path.display()
    );
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=iq_exact");
    println!("cargo:rustc-link-lib=static=metal_bridge");
    println!("cargo:rustc-link-lib=static=vision_bridge");
    println!("cargo:rustc-link-lib=static=rag_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=ImageIO");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
    println!("cargo:rustc-link-lib=framework=Vision");
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=objc");
}
