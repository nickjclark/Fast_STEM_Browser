//! Every step leaves out the pixels the scan leaves out: a left-out pixel made huge changes
//! nothing any box makes.

use std::sync::{Arc, Mutex};
use std::sync::atomic::AtomicU32;

use super::made_up::{read_scan, tiny_file};
use crate::fourd::{Detector, Held};
use crate::graph::{Boxes, Data, In, Job, Made, Pass, Scan, Slot, Wired};
use crate::filters::{NoChannels, Params, Quality, Stop, Value};

/// The scan's patterns as numbers, the left-out pixel's set to `hot` in every pattern.
fn with_hot(scan: &Scan, p: usize, hot: f32) -> Scan {
    let held = &scan.held;
    let mut runs = held.runs();
    let n = held.scan[0] * held.scan[1];
    runs[p * n..(p + 1) * n].fill(hot);
    Scan { held: Arc::new(Held::from_f32(held.scan, held.det, runs)), full: None, left_out_full: None, ..scan.clone() }
}

fn run(id: &str, scan: &Scan, set: &dyn Fn(&mut Params)) -> Made {
    let def = Boxes::builtin().get(id).expect("registered").clone();
    let mut v: Params = def.params(&[]).into_iter().map(|d| d.default).collect();
    set(&mut v);
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let outs = def.outputs(&v, &[]).len();
    let wanted = vec![true; outs];
    let (stop, progress, note, kept) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Slot::default());
    let job = Job { inputs: &wired, v: &v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &kept, room: &|_| true };
    def.run(&job, &mut |_: Made, _: Quality| {}).unwrap_or_else(|e| panic!("{id}: {e:?}"))
}

/// What a box made, as numbers: images as they are, a scan as its sum over the pixels kept.
fn numbers(made: &Made) -> Vec<Vec<f32>> {
    made.iter()
        .flatten()
        .map(|d| match d {
            Data::Image(i) => i.data.to_vec(),
            Data::FourD(s) => {
                let all = Detector { pixels: (0..(s.held.det[0] * s.held.det[1]) as u32).map(|p| (p, 1.0)).collect() };
                s.held.images(&[all.without(s.left_out.as_ref().map(|m| m.as_slice()))]).remove(0)
            }
            _ => Vec::new(),
        })
        .collect()
}

fn same(id: &str, a: &[Vec<f32>], b: &[Vec<f32>]) {
    assert_eq!(a.len(), b.len(), "{id}");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len(), "{id} output {k}");
        let range = y.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = x.iter().zip(y).map(|(p, q)| if p.is_nan() && q.is_nan() { 0.0 } else { (p - q).abs() }).fold(0f32, f32::max);
        assert!(worst <= 2e-4 * range, "{id} output {k}: worst difference {worst} of {range}");
    }
}

#[test]
fn a_huge_pixel_left_out_changes_nothing_any_step_makes() {
    let path = tiny_file("masked");
    let mut scan = read_scan(&path);
    // A convergence angle and scan step, for Parallax's Corrected.
    scan.microscope = Arc::new(crate::fourd::Microscope { volts: Some(80e3), semi_angle: Some(0.02), step_m: Some(1e-10), defocus_m: None });
    let p = 3 * 16 + 2;
    assert!(scan.left_out.as_ref().unwrap()[p]);
    let (a, b) = (with_hot(&scan, p, 7.0), with_hot(&scan, p, 1e7));
    let steps: Vec<(&str, Box<dyn Fn(&mut Params)>)> = vec![
        ("virtual_detector", Box::new(|_: &mut Params| {})),
        ("virtual_detector", Box::new(|v: &mut Params| v[0] = Value::Choice(1))),
        ("virtual_detector", Box::new(|v: &mut Params| v[0] = Value::Choice(3))),
        ("virtual_detector", Box::new(|v: &mut Params| {
            v[0] = Value::Choice(1);
            v[2] = Value::Choice(1);
        })),
        ("mean_pattern", Box::new(|_: &mut Params| {})),
        ("mean_pattern", Box::new(|v: &mut Params| v[0] = Value::Weights(vec![1.0, 1.0, 5.0, 4.0]))),
        ("centre_of_mass", Box::new(|_: &mut Params| {})),
        ("centre_of_mass", Box::new(|v: &mut Params| v[0] = Value::Choice(1))),
        ("centre_of_mass", Box::new(|v: &mut Params| {
            v[0] = Value::Choice(1);
            v[4] = Value::Choice(1);
        })),
        ("dpc", Box::new(|_: &mut Params| {})),
        ("fourd_pca", Box::new(|v: &mut Params| v[0] = Value::Num(3.0))),
        ("fourd_pca", Box::new(|v: &mut Params| {
            v[0] = Value::Num(3.0);
            v[4] = Value::Choice(1);
        })),
        ("fourd_pca", Box::new(|v: &mut Params| {
            v[0] = Value::Num(2.0);
            v[1] = Value::Choice(1);
        })),
        ("fourd_nmf", Box::new(|v: &mut Params| v[0] = Value::Num(3.0))),
        ("prepare", Box::new(|v: &mut Params| v[1] = Value::Choice(1))),
        ("parallax", Box::new(|_: &mut Params| {})),
        ("prepare", Box::new(|v: &mut Params| v[2] = Value::Choice(1))),
    ];
    for (id, set) in &steps {
        same(id, &numbers(&run(id, &a, set.as_ref())), &numbers(&run(id, &b, set.as_ref())));
    }
    // Healed, the huge pixel is gone from every pattern: the same patterns either way.
    let heal = |v: &mut Params| v[5] = Value::Choice(1);
    let (ha, hb) = (run("prepare", &a, &heal), run("prepare", &b, &heal));
    let all = |m: &Made| match &m[0] {
        Some(Data::FourD(s)) => s.held.images(&[Detector { pixels: (0..256).map(|p| (p, 1.0)).collect() }]).remove(0),
        _ => panic!("no scan"),
    };
    same("heal", &[all(&ha)], &[all(&hb)]);
    // Healed while centred and binned: healed in the binned copy, the same either way too.
    let heal_bin = |v: &mut Params| {
        v[5] = Value::Choice(1);
        v[1] = Value::Choice(1);
        v[2] = Value::Choice(1);
    };
    let (ha, hb) = (run("prepare", &a, &heal_bin), run("prepare", &b, &heal_bin));
    let all = |m: &Made| match &m[0] {
        Some(Data::FourD(s)) => s.held.images(&[Detector { pixels: (0..64).map(|p| (p, 1.0)).collect() }]).remove(0),
        _ => panic!("no scan"),
    };
    same("heal, centre and bin", &[all(&ha)], &[all(&hb)]);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
