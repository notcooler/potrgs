//! End-to-end: synthetic COLMAP dataset whose ground-truth images are CPU-reference
//! renders of a synthetic model; `potr eval` must reproduce them almost exactly and
//! `potr render` must write PNGs. Skips if there is no Vulkan adapter.

use potr_io::colmap::{write_cameras_bin, write_images_bin, ColmapCamera, ColmapImage};
use potr_io::{save_png, write_ply};
use potr_render::reference::render_reference;
use potr_render::synthetic::{axis_angle, camera_at, random_splats, SceneParams};
use potr_render::{GpuContext, RenderOptions};
use std::path::PathBuf;
use std::process::Command;

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("potr-cli-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn eval_and_render_on_synthetic_dataset() {
    if let Err(e) = GpuContext::new() {
        eprintln!("SKIPPED: no Vulkan adapter available ({e})");
        return;
    }
    let root = tmp_dir("dataset");
    let splats = random_splats(
        &SceneParams {
            num_splats: 600,
            ..Default::default()
        },
        11,
    );
    let model = root.join("model.ply");
    write_ply(&model, &splats).unwrap();

    let (w, h, f) = (160u32, 120u32, 130.0);
    let cams = vec![ColmapCamera {
        id: 1,
        model: "PINHOLE".into(),
        width: w as u64,
        height: h as u64,
        params: vec![f, f, w as f64 / 2.0, h as f64 / 2.0],
    }];
    std::fs::create_dir_all(root.join("sparse/0")).unwrap();
    std::fs::create_dir_all(root.join("images")).unwrap();
    let mut images = Vec::new();
    for k in 0..16u32 {
        let a = 0.02 * (k as f64 - 8.0);
        let center = [0.05 * (k as f64 - 8.0), 0.02 * (k % 3) as f64, -0.1];
        let rot = axis_angle([0.0, 1.0, 0.0], a);
        let mut cam = camera_at(w, h, f, f, w as f64 / 2.0, h as f64 / 2.0, rot, center);
        let name = format!("view_{k:03}");
        cam.name = name.clone();
        let r = render_reference(&splats, &cam, &RenderOptions::default());
        let rgb: Vec<f32> = r.rgb.iter().map(|&v| v as f32).collect();
        save_png(&root.join("images").join(format!("{name}.png")), &rgb, w, h).unwrap();
        images.push(ColmapImage {
            id: k + 1,
            qvec: [(a / 2.0).cos(), 0.0, (a / 2.0).sin(), 0.0],
            tvec: cam.translation,
            camera_id: 1,
            name: format!("{name}.png"),
        });
    }
    write_cameras_bin(&root.join("sparse/0/cameras.bin"), &cams).unwrap();
    write_images_bin(&root.join("sparse/0/images.bin"), &images, 3).unwrap();

    let exe = env!("CARGO_BIN_EXE_potr");
    let out = Command::new(exe)
        .args(["eval", "--model"])
        .arg(&model)
        .arg("--dataset")
        .arg(&root)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success());
    let line = stdout.lines().find(|l| l.starts_with("mean PSNR")).unwrap();
    let psnr: f64 = line.split_whitespace().last().unwrap().parse().unwrap();
    assert!(psnr > 50.0, "PSNR {psnr}");
    let line = stdout.lines().find(|l| l.starts_with("mean SSIM")).unwrap();
    let ssim: f64 = line.split_whitespace().last().unwrap().parse().unwrap();
    assert!(ssim > 0.999, "SSIM {ssim}");
    assert!(stdout.contains("test views      2"));

    let render_out = root.join("renders");
    let out = Command::new(exe)
        .args(["render", "--model"])
        .arg(&model)
        .arg("--cameras")
        .arg(&root)
        .arg("--out")
        .arg(&render_out)
        .args(["--split", "all"])
        .output()
        .unwrap();
    println!("{}", String::from_utf8_lossy(&out.stdout));
    assert!(out.status.success());
    assert_eq!(std::fs::read_dir(&render_out).unwrap().count(), 16);

    // removal-cost over the 14 training views, CSV and binary output.
    for name in ["rc.csv", "rc.bin"] {
        let path = root.join(name);
        let out = Command::new(exe)
            .args(["removal-cost", "--model"])
            .arg(&model)
            .arg("--dataset")
            .arg(&root)
            .arg("--out")
            .arg(&path)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!(
            "{stdout}
{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success());
        assert!(stdout.contains("cameras (training)          14"));
        assert!(stdout.contains("negative ΔMSE               0"));
        let bytes = std::fs::read(&path).unwrap();
        if name.ends_with(".csv") {
            let text = String::from_utf8(bytes).unwrap();
            assert_eq!(text.lines().count(), 601);
        } else {
            assert_eq!(&bytes[..8], b"POTRRC01");
            assert_eq!(bytes.len(), 16 + 600 * 16);
        }
    }
}
