//! PLY, COLMAP, cameras.json, cfg_args and dataset tests on generated fixtures.

use potr_io::cameras_json::{read_cameras_json, write_cameras_json, JsonCamera};
use potr_io::colmap::*;
use potr_io::dataset::{image_name, py_round};
use potr_io::ply::{read_ply_from, write_ply_to};
use potr_io::*;
use potr_render::synthetic::{axis_angle, camera_at, random_splats, SceneParams};
use std::io::Cursor;
use std::path::PathBuf;

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("potr-io-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn ply_round_trip_all_degrees() {
    for deg in 0..=3 {
        let s = random_splats(
            &SceneParams {
                num_splats: 57,
                sh_degree: deg,
                ..Default::default()
            },
            deg as u64,
        );
        let mut buf = Vec::new();
        write_ply_to(&mut buf, &s).unwrap();
        let back = read_ply_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(back, s, "round trip failed for degree {deg}");
    }
    // Through the file system too.
    let s = random_splats(&SceneParams::default(), 9);
    let p = tmp_dir("ply").join("pc.ply");
    write_ply(&p, &s).unwrap();
    assert_eq!(read_ply(&p).unwrap(), s);
}

/// Build a PLY by hand: properties in arbitrary order, a double, no normals.
fn handmade_ply(props: &[(&str, &str)], rows: &[Vec<f64>]) -> Vec<u8> {
    let mut out = format!(
        "ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex {}\n",
        rows.len()
    );
    for (ty, name) in props {
        out.push_str(&format!("property {ty} {name}\n"));
    }
    out.push_str("end_header\n");
    let mut bytes = out.into_bytes();
    for row in rows {
        for ((ty, _), v) in props.iter().zip(row) {
            match *ty {
                "float" => bytes.extend_from_slice(&(*v as f32).to_le_bytes()),
                "double" => bytes.extend_from_slice(&v.to_le_bytes()),
                "uchar" => bytes.push(*v as u8),
                _ => unreachable!(),
            }
        }
    }
    bytes
}

#[test]
fn ply_reader_property_order_and_channel_major_f_rest() {
    // f_rest listed in reverse order; f_rest_i = 100 + i.
    let mut props: Vec<(&str, String)> = vec![
        ("float", "opacity".into()),
        ("double", "z".into()),
        ("float", "y".into()),
        ("float", "x".into()),
        ("float", "rot_3".into()),
        ("float", "rot_2".into()),
        ("float", "rot_1".into()),
        ("float", "rot_0".into()),
        ("float", "scale_2".into()),
        ("float", "scale_1".into()),
        ("float", "scale_0".into()),
        ("float", "f_dc_2".into()),
        ("float", "f_dc_1".into()),
        ("float", "f_dc_0".into()),
        ("uchar", "red".into()),
    ];
    for i in (0..45).rev() {
        props.push(("float", format!("f_rest_{i}")));
    }
    let values: Vec<f64> = props
        .iter()
        .map(|(_, n)| match n.as_str() {
            "opacity" => 0.5,
            "x" => 1.0,
            "y" => 2.0,
            "z" => 3.0,
            "rot_0" => 0.9,
            "rot_1" => 0.1,
            "rot_2" => 0.2,
            "rot_3" => 0.3,
            "scale_0" => -1.0,
            "scale_1" => -2.0,
            "scale_2" => -3.0,
            "f_dc_0" => 10.0,
            "f_dc_1" => 11.0,
            "f_dc_2" => 12.0,
            "red" => 7.0,
            n => 100.0 + n.strip_prefix("f_rest_").unwrap().parse::<f64>().unwrap(),
        })
        .collect();
    let props_ref: Vec<(&str, &str)> = props.iter().map(|(t, n)| (*t, n.as_str())).collect();
    let bytes = handmade_ply(&props_ref, &[values]);
    let s = read_ply_from(&mut Cursor::new(&bytes)).unwrap();
    assert_eq!(s.sh_degree, 3);
    assert_eq!(s.means[0], [1.0, 2.0, 3.0]);
    assert_eq!(s.rotations[0], [0.9, 0.1, 0.2, 0.3]);
    assert_eq!(s.log_scales[0], [-1.0, -2.0, -3.0]);
    assert_eq!(s.opacity_logits[0], 0.5);
    assert_eq!(&s.sh[0..3], &[10.0, 11.0, 12.0]);
    // Coefficient j (1..16) of channel ch is f_rest_{ch * 15 + j - 1}.
    for j in 1..16 {
        for ch in 0..3 {
            assert_eq!(s.sh[j * 3 + ch], 100.0 + (ch * 15 + j - 1) as f32);
        }
    }
}

#[test]
fn ply_reader_errors() {
    let ascii = b"ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nend_header\n";
    let e = read_ply_from(&mut Cursor::new(&ascii[..])).unwrap_err();
    assert!(format!("{e:#}").contains("binary_little_endian"), "{e:#}");

    let missing = handmade_ply(
        &[("float", "x"), ("float", "y"), ("float", "z")],
        &[vec![0.0, 0.0, 0.0]],
    );
    let e = read_ply_from(&mut Cursor::new(&missing)).unwrap_err();
    assert!(format!("{e:#}").contains("f_dc_0"), "{e:#}");

    let mut props: Vec<(&str, String)> = [
        "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    .iter()
    .map(|n| ("float", n.to_string()))
    .collect();
    props.extend((0..10).map(|i| ("float", format!("f_rest_{i}"))));
    let refs: Vec<(&str, &str)> = props.iter().map(|(t, n)| (*t, n.as_str())).collect();
    let bad = handmade_ply(&refs, &[vec![0.0; 24]]);
    let e = read_ply_from(&mut Cursor::new(&bad)).unwrap_err();
    assert!(format!("{e:#}").contains("f_rest"), "{e:#}");

    let big = b"ply\nformat binary_big_endian 1.0\nelement vertex 0\nend_header\n";
    assert!(read_ply_from(&mut Cursor::new(&big[..])).is_err());
}

fn fixture_sparse() -> (Vec<ColmapCamera>, Vec<ColmapImage>) {
    let cams = vec![
        ColmapCamera {
            id: 1,
            model: "PINHOLE".into(),
            width: 2000,
            height: 1000,
            params: vec![1500.0, 1490.0, 1001.5, 499.25],
        },
        ColmapCamera {
            id: 2,
            model: "SIMPLE_PINHOLE".into(),
            width: 2000,
            height: 1000,
            params: vec![1450.0, 1000.0, 500.0],
        },
    ];
    let mut images = Vec::new();
    for k in 0..17u32 {
        let a = 0.1 * k as f64;
        let (s, c) = (a / 2.0).sin_cos();
        images.push(ColmapImage {
            id: 100 + k,
            qvec: [c, 0.0, s, 0.0],
            tvec: [0.1 * k as f64, -0.2, 3.0],
            camera_id: 1 + k % 2,
            // Registration order differs from name order on purpose.
            name: format!("sub/IMG_{:04}.png", (k * 7) % 17),
        });
    }
    (cams, images)
}

#[test]
fn colmap_binary_and_text_round_trip() {
    let (cams, images) = fixture_sparse();
    let dir = tmp_dir("colmap");
    let bin = dir.join("bin/sparse/0");
    let txt = dir.join("txt/sparse/0");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(&txt).unwrap();
    write_cameras_bin(&bin.join("cameras.bin"), &cams).unwrap();
    write_images_bin(&bin.join("images.bin"), &images, 5).unwrap();
    write_cameras_txt(&txt.join("cameras.txt"), &cams).unwrap();
    write_images_txt(&txt.join("images.txt"), &images).unwrap();

    for root in [dir.join("bin"), dir.join("txt")] {
        let m = read_sparse_model(&root).unwrap();
        assert_eq!(m.cameras.values().cloned().collect::<Vec<_>>(), cams);
        assert_eq!(m.images, images);
    }
    // Pinhole intrinsics.
    assert_eq!(cams[0].pinhole().unwrap(), (1500.0, 1490.0, 1001.5, 499.25));
    assert_eq!(cams[1].pinhole().unwrap(), (1450.0, 1450.0, 1000.0, 500.0));
    let radial = ColmapCamera {
        id: 3,
        model: "OPENCV".into(),
        width: 10,
        height: 10,
        params: vec![1.0, 1.0, 5.0, 5.0, 0.1, 0.0, 0.0, 0.0],
    };
    assert!(radial.pinhole().is_err());
    let undistorted = ColmapCamera {
        params: vec![1.0, 1.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        ..radial
    };
    assert!(undistorted.pinhole().is_ok());
}

#[test]
fn qvec_rotation_is_orthonormal_and_matches_axis_angle() {
    let a: f64 = 0.7;
    let r = qvec_to_rotmat([(a / 2.0).cos(), 0.0, (a / 2.0).sin(), 0.0]);
    let expected = axis_angle([0.0, 1.0, 0.0], a);
    for i in 0..3 {
        for j in 0..3 {
            assert!((r[i][j] - expected[i][j]).abs() < 1e-12);
        }
    }
}

#[test]
fn inria_resolution_rules() {
    // Values checked against Python (INRIA loadCam arithmetic).
    assert_eq!(Resolution::Auto.apply(1957, 1091), (1600, 891));
    assert_eq!(Resolution::Auto.apply(1959, 1090), (1600, 890));
    assert_eq!(Resolution::Auto.apply(4946, 3286), (1600, 1063));
    assert_eq!(Resolution::Auto.apply(3000, 2000), (1600, 1066));
    assert_eq!(Resolution::Auto.apply(1600, 900), (1600, 900));
    assert_eq!(Resolution::Factor(2).apply(1957, 1091), (978, 546));
    assert_eq!(Resolution::Factor(4).apply(1957, 1091), (489, 273));
    assert_eq!(Resolution::Width(800).apply(1600, 900), (800, 450));
    assert_eq!(Resolution::from_arg(-1).unwrap(), Resolution::Auto);
    assert_eq!(Resolution::from_arg(4).unwrap(), Resolution::Factor(4));
    assert_eq!(Resolution::from_arg(1000).unwrap(), Resolution::Width(1000));
    assert_eq!(py_round(2.5), 2.0);
    assert_eq!(py_round(3.5), 4.0);
    assert_eq!(py_round(545.5), 546.0);
    assert_eq!(image_name("a/b/IMG_0001.JPG"), "IMG_0001");
    assert_eq!(image_name("frame.00012.png"), "frame");
}

#[test]
fn colmap_dataset_views_split_and_downscale() {
    let (cams, images) = fixture_sparse();
    let root = tmp_dir("dataset");
    let sparse = root.join("sparse/0");
    std::fs::create_dir_all(&sparse).unwrap();
    write_cameras_bin(&sparse.join("cameras.bin"), &cams).unwrap();
    write_images_bin(&sparse.join("images.bin"), &images, 0).unwrap();
    // Full-size images (2000 px wide -> auto-downscaled to 1600) and a /4 folder.
    for (folder, w, h) in [("images", 2000u32, 1000u32), ("images_4", 500, 250)] {
        let d = root.join(folder);
        std::fs::create_dir_all(&d).unwrap();
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 77])
        });
        for im in &images {
            let name = im.name.rsplit('/').next().unwrap();
            img.save(d.join(name)).unwrap();
        }
    }

    let views = colmap_views(&root, "images", Resolution::Auto).unwrap();
    assert_eq!(views.len(), 17);
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(names, sorted);
    let v0 = &views[0];
    assert_eq!((v0.camera.width, v0.camera.height), (1600, 800));
    // IMG_0000 is k = 0 -> camera 1 (PINHOLE fx 1500 at 2000 px) -> 1200 at 1600 px.
    assert!((v0.camera.fx - 1200.0).abs() < 1e-9);
    assert!((v0.camera.fy - 1490.0 * 0.8).abs() < 1e-9);
    assert_eq!((v0.camera.cx, v0.camera.cy), (800.0, 400.0));

    let split = llff_split(views, 8);
    let test_names: Vec<&str> = split.test.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(test_names, ["IMG_0000", "IMG_0008", "IMG_0016"]);
    assert_eq!(split.train.len(), 14);

    let v4 = colmap_views(&root, "images_4", Resolution::Auto).unwrap();
    assert_eq!((v4[0].camera.width, v4[0].camera.height), (500, 250));
    assert!((v4[0].camera.fx - 375.0).abs() < 1e-9);

    let r2 = colmap_views(&root, "images", Resolution::Factor(2)).unwrap();
    assert_eq!((r2[0].camera.width, r2[0].camera.height), (1000, 500));

    let px = load_image(v4[3].image_path.as_ref().unwrap(), 500, 250).unwrap();
    assert_eq!(px.len(), 500 * 250 * 3);
    assert_eq!(px[3 * (2 * 500 + 7)], 7.0 / 255.0);
    assert_eq!(px[3 * (2 * 500 + 7) + 2], 77.0 / 255.0);
    let small = load_image(v4[3].image_path.as_ref().unwrap(), 250, 125).unwrap();
    assert_eq!(small.len(), 250 * 125 * 3);
}

#[test]
fn cameras_json_round_trip() {
    let rot = axis_angle([0.2, 1.0, -0.4], 0.9);
    let mut cam = camera_at(
        1957,
        1091,
        1160.0,
        1158.0,
        978.5,
        545.5,
        rot,
        [1.0, -2.0, 0.5],
    );
    cam.name = "00001".into();
    let dir = tmp_dir("json");
    let p = dir.join("cameras.json");
    write_cameras_json(&p, &[JsonCamera::from_camera(0, &cam)]).unwrap();
    let back = read_cameras_json(&p).unwrap()[0].to_camera();
    for i in 0..3 {
        for j in 0..3 {
            assert!((back.rotation[i][j] - cam.rotation[i][j]).abs() < 1e-12);
        }
        assert!((back.translation[i] - cam.translation[i]).abs() < 1e-12);
    }
    assert_eq!((back.fx, back.fy), (cam.fx, cam.fy));
    let views = json_views(&p, None, Resolution::Auto).unwrap();
    assert_eq!((views[0].camera.width, views[0].camera.height), (1600, 891));
    assert!((views[0].camera.fov_x() - cam.fov_x()).abs() < 1e-12);
}

#[test]
fn cfg_args_parsing_and_model_dir() {
    let text = "Namespace(data_device='cuda', eval=True, images='images_4', model_path='./output/abc', resolution=-1, sh_degree=3, source_path='/data/tandt/truck', white_background=False)";
    let c = parse_cfg_args(text).unwrap();
    assert_eq!(c.resolution, Some(-1));
    assert_eq!(c.white_background, Some(false));
    assert_eq!(c.sh_degree, Some(3));
    assert_eq!(c.images.as_deref(), Some("images_4"));
    assert_eq!(c.eval, Some(true));
    assert_eq!(c.source_path.as_deref(), Some("/data/tandt/truck"));

    let root = tmp_dir("model");
    for it in [7000, 30000] {
        let d = root.join(format!("point_cloud/iteration_{it}"));
        std::fs::create_dir_all(&d).unwrap();
        write_ply(
            &d.join("point_cloud.ply"),
            &random_splats(&SceneParams::default(), it),
        )
        .unwrap();
    }
    std::fs::write(root.join("cfg_args"), text).unwrap();
    let m = resolve_model(&root).unwrap();
    assert!(m.ply.ends_with("iteration_30000/point_cloud.ply"));
    assert_eq!(m.cfg_args.unwrap().images.as_deref(), Some("images_4"));
    // --iteration forces one (D-ITER); a missing one or a file path is an error.
    let m = resolve_model_iteration(&root, Some(7000)).unwrap();
    assert!(m.ply.ends_with("iteration_7000/point_cloud.ply"));
    assert!(resolve_model_iteration(&root, Some(15000)).is_err());
    assert!(resolve_model_iteration(&m.ply, Some(7000)).is_err());
}

#[test]
fn derived_image_folder_sizes() {
    use potr_io::{derived_folder_size, images_folder_factor};
    assert_eq!(images_folder_factor("images"), Some(1));
    assert_eq!(images_folder_factor("images_4"), Some(4));
    assert_eq!(images_folder_factor("data/garden/images_2/"), Some(2));
    assert_eq!(images_folder_factor("imgs"), None);
    assert_eq!(images_folder_factor("images_0"), None);
    // Mip-NeRF 360 images_4 file sizes.
    assert_eq!(derived_folder_size(5187, 3361, 4), (1297, 840)); // garden
    assert_eq!(derived_folder_size(4946, 3286, 4), (1237, 822)); // bicycle
    assert_eq!(derived_folder_size(1957, 1091, 1), (1957, 1091));
}

/// NeRF-Synthetic loader (D-BLENDER): camera conversion, given split, compositing.
#[test]
fn blender_split_cameras_and_compositing() {
    let d = tmp_dir("blender");
    std::fs::create_dir_all(d.join("train")).unwrap();
    std::fs::create_dir_all(d.join("test")).unwrap();
    // Camera at (0, -4, 0.5) looking along +y in Blender convention: c2w columns are
    // the camera x (right), y (up) and z (back) axes.
    let c2w = "[[1,0,0,0],[0,0,-1,-4],[0,1,0,0.5],[0,0,0,1]]";
    let tf = |files: &[&str]| {
        let frames: Vec<String> = files
            .iter()
            .map(|f| format!("{{\"file_path\": \"./{f}\", \"transform_matrix\": {c2w}}}"))
            .collect();
        format!("{{\"camera_angle_x\": 0.6911112070083618, \"frames\": [{}]}}", frames.join(","))
    };
    std::fs::write(d.join("transforms_train.json"), tf(&["train/r_1", "train/r_0"])).unwrap();
    std::fs::write(d.join("transforms_test.json"), tf(&["test/r_0"])).unwrap();
    // 2x2 RGBA: opaque red, transparent, half-transparent grey, a = 1/255.
    let px: [[u8; 4]; 4] = [[255, 0, 0, 255], [10, 20, 30, 0], [100, 100, 100, 128], [255, 255, 255, 1]];
    let mut img = image::RgbaImage::new(2, 2);
    for (i, p) in img.pixels_mut().enumerate() {
        *p = image::Rgba(px[i]);
    }
    for f in ["train/r_1", "train/r_0", "test/r_0"] {
        img.save(d.join(format!("{f}.png"))).unwrap();
    }
    assert!(is_blender(&d));
    let split = dataset_split(&d, "images", Resolution::Auto, 8, [1.0; 3]).unwrap();
    assert_eq!(split.train.len(), 2);
    assert_eq!(split.test.len(), 1);
    assert_eq!(split.train[0].name, "r_1"); // frame order kept
    let cam = &split.test[0].camera;
    assert_eq!((cam.width, cam.height), (2, 2));
    let f = 2.0 / (2.0 * (0.6911112070083618f64 / 2.0).tan());
    assert!((cam.fx - f).abs() < 1e-12 && (cam.fy - f).abs() < 1e-12);
    // COLMAP axes: x right, y down, z forward (+y world).
    let c = cam.center();
    assert!((c[0]).abs() < 1e-12 && (c[1] + 4.0).abs() < 1e-12 && (c[2] - 0.5).abs() < 1e-12);
    let p = cam.world_to_cam([0.0, 0.0, 0.5]);
    assert!((p[2] - 4.0).abs() < 1e-12 && p[0].abs() < 1e-12 && p[1].abs() < 1e-12);
    let up = cam.world_to_cam([0.0, -4.0 + 1.0, 1.5]); // 1 above, 1 ahead: y < 0 (up)
    assert!(up[1] < 0.0 && up[2] > 0.0);
    // Compositing onto white, INRIA's byte truncation.
    let g = load_view_image(&split.test[0]).unwrap();
    let want = |rgba: [u8; 4], ch: usize| {
        let a = rgba[3] as f64 / 255.0;
        let v = (rgba[ch] as f64 / 255.0) * a + (1.0 - a);
        (v * 255.0) as i64 as f32 / 255.0
    };
    for (i, rgba) in px.iter().enumerate() {
        for ch in 0..3 {
            assert_eq!(g[i * 3 + ch], want(*rgba, ch), "pixel {i} channel {ch}");
        }
    }
    assert_eq!(&g[0..3], &[1.0, 0.0, 0.0]);
    assert_eq!(&g[3..6], &[1.0, 1.0, 1.0]);
    // Black background.
    let sb = dataset_split(&d, "images", Resolution::Auto, 8, [0.0; 3]).unwrap();
    let gb = load_view_image(&sb.test[0]).unwrap();
    assert_eq!(&gb[3..6], &[0.0, 0.0, 0.0]);
}
