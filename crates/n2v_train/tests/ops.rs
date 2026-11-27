//! The structN2V mask and the DecoNoising blur against n2v_stem's, on the fixed inputs of
//! check/make_reference.py (reference values in check/ref/).

use std::path::PathBuf;

use n2v_train::deco::gaussian_blur;
use n2v_train::mask::{Masking, mask_points};
use serde_json::Value;
use tch::{Device, Kind, Tensor};

fn reference(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("check/ref").join(name)
}

fn json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(reference(name)).unwrap()).unwrap()
}

/// The inputs of make_reference.py: a multiplicative hash of the flat index, in [-0.5, 0.5).
fn values(n: usize) -> Vec<f32> {
    (0..n as u64).map(|i| ((i * 2654435761) % (1u64 << 32)) as f64 / (1u64 << 32) as f64 - 0.5)
        .map(|v| v as f32).collect()
}

#[test]
fn struct_mask_matches_n2v_stem() {
    let r = json("mask.json");
    let s: Vec<usize> = serde_json::from_value(r["shape"].clone()).unwrap();
    let (b, h, w) = (s[0], s[1], s[2]);
    let x = values(b * h * w);
    let mut worst = 0f32;
    for case in r["cases"].as_array().unwrap() {
        let m = Masking {
            spacing: r["spacing"].as_u64().unwrap() as usize,
            jitter: r["jitter"].as_u64().unwrap() as usize,
            void: r["void"].as_u64().unwrap() as usize,
            struct_length: case["struct_length"].as_u64().unwrap() as usize,
        };
        let pts: Vec<Vec<usize>> = serde_json::from_value(case["points"].clone()).unwrap();
        let mut got = Vec::new();
        for bi in 0..b {
            let crop = &x[bi * h * w..(bi + 1) * h * w];
            let p: Vec<(usize, usize)> = pts.iter().filter(|p| p[0] == bi).map(|p| (p[1], p[2])).collect();
            got.push(mask_points(crop, h, w, &p, &m));
        }
        let mut changed = vec![false; b * h * w];
        for e in case["masked"].as_array().unwrap() {
            let (bi, rr, cc, v) = (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize,
                                   e[2].as_u64().unwrap() as usize, e[3].as_f64().unwrap() as f32);
            let g = got[bi][rr * w + cc];
            worst = worst.max((g - v).abs());
            assert!((g - v).abs() <= 1e-6, "struct {}: ({bi}, {rr}, {cc}) {g} against {v}", m.struct_length);
            changed[bi * h * w + rr * w + cc] = true;
        }
        for bi in 0..b {
            for i in 0..h * w {
                if !changed[bi * h * w + i] { assert_eq!(got[bi][i], x[bi * h * w + i], "pixel changed that shouldn't be"); }
            }
        }
    }
    eprintln!("mask: largest difference from n2v_stem {worst:e}");
}

#[test]
fn blur_matches_n2v_stem() {
    let r = json("blur.json");
    let s: Vec<i64> = serde_json::from_value(r["shape"].clone()).unwrap();
    let n = s.iter().product::<i64>() as usize;
    let t = Tensor::from_slice(&values(n)).view(s.as_slice());
    let sx: Vec<f32> = serde_json::from_value(r["sx"].clone()).unwrap();
    let sy: Vec<f32> = serde_json::from_value(r["sy"].clone()).unwrap();
    let sx = Tensor::from_slice(&sx).view([-1, 1]);
    let sy = Tensor::from_slice(&sy).view([-1, 1]);
    for case in r["cases"].as_array().unwrap() {
        let rad = case["r"].as_i64().unwrap();
        let want: Vec<f32> = std::fs::read(reference(case["file"].as_str().unwrap())).unwrap()
            .chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let y = gaussian_blur(&t, &sx, &sy, rad).to_kind(Kind::Float).to(Device::Cpu).contiguous();
        let mut got = vec![0f32; n];
        y.view([-1]).copy_data(&mut got, n);
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("blur radius {rad}: largest difference from n2v_stem {worst:e}");
        assert!(worst <= 1e-5, "blur radius {rad}: largest difference {worst}");
    }
}
