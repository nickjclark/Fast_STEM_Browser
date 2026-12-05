//! EDS spectrum images from Velox detector streams, and DM spectrum images, on small synthetic
//! files: decoded counts, sums, windows, axes, and cubes rebuilt from components.

use std::path::{Path, PathBuf};

use fsb_engine::spectrum::*;
use rust_hdf5::{H5File, H5Group};

const GB: usize = 1 << 30;

fn tmp(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("spectrum_formats");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

/// A JSON record stored as Velox stores metadata: bytes, one column.
fn json(g: &H5Group, name: &str, text: &str) {
    let mut b = text.as_bytes().to_vec();
    b.resize(b.len() + 16, 0);
    g.new_dataset::<u8>().shape([b.len(), 1]).create(name).unwrap().write_raw(&b).unwrap();
}

// ---------------------------------------------------------------- EDS

const NX: usize = 5;
const NY: usize = 3;
const NE: usize = 16;
const FRAMES: usize = 2;
const DETS: usize = 2;

/// How many X-rays detector `d` saw in frame `f` at position `i`, channel `c`.
fn xrays(d: usize, f: usize, i: usize, c: usize) -> usize {
    (d * 7 + f * 3 + i * 5 + c * 11) % 4 * usize::from((c + i) % 3 != 0)
}

/// Each detector's stream: every frame, position after position, each X-ray its channel and each
/// position ended by 65535 (the very last one left off, as Velox does).
fn stream(d: usize) -> Vec<u16> {
    let mut v = Vec::new();
    for f in 0..FRAMES {
        for i in 0..NX * NY {
            for c in 0..NE {
                v.extend(std::iter::repeat_n(c as u16, xrays(d, f, i, c)));
            }
            v.push(65535);
        }
    }
    v.pop();
    // A value past the channels, which is left out.
    v.insert(1, NE as u16 + 3);
    v
}

fn expected(i: usize, c: usize) -> f64 {
    (0..DETS).flat_map(|d| (0..FRAMES).map(move |f| xrays(d, f, i, c))).sum::<usize>() as f64
}

fn write_eds(path: &Path) {
    let f = H5File::create(path).unwrap();
    let data = f.create_group("Data").unwrap();
    // The HAADF image recorded with it gives the scan's size: (rows, columns, frames).
    let g = data.create_group("Image").unwrap().create_group("haadf").unwrap();
    g.new_dataset::<u16>().shape([NY, NX, FRAMES]).create("Data").unwrap().write_raw(&vec![1u16; NX * NY * FRAMES]).unwrap();
    json(&g, "Metadata", r#"{"BinaryResult":{"Detector":"HAADF","PixelUnitX":"m","PixelSize":{"width":"2e-10","height":"2e-10"}}}"#);
    let si = data.create_group("SpectrumImage").unwrap().create_group("si").unwrap();
    json(&si, "SpectrumImageSettings", &format!(r#"{{"startFramePosition":"1","endFramePosition":"{FRAMES}"}}"#));
    let st = data.create_group("SpectrumStream").unwrap();
    for d in 0..DETS {
        let g = st.create_group(&format!("det{d}")).unwrap();
        let v = stream(d);
        g.new_dataset::<u16>().shape([v.len(), 1]).create("Data").unwrap().write_raw(&v).unwrap();
        json(&g, "AcquisitionSettings", &format!(r#"{{"encoding":"uint16","bincount":"{NE}","RasterScanDefinition":{{"Width":"64","Height":"64"}}}}"#));
        let meta = format!(
            r#"{{"BinaryResult":{{"Detector":"SuperXG2{d}","PixelUnitX":"m","PixelSize":{{"width":"3e-10","height":"3e-10"}}}},
"Detectors":{{"Detector-0":{{"DetectorName":"SuperXG20","Dispersion":"10","OffsetEnergy":"-50"}},"Detector-1":{{"DetectorName":"SuperXG21","Dispersion":"10","OffsetEnergy":"-50"}},"Detector-9":{{"DetectorName":"HAADF"}}}},
"Optics":{{"AccelerationVoltage":"200000"}}}}"#
        )
        .replace('\n', "");
        json(&g, "Metadata", &meta);
    }
    f.close().unwrap();
}

#[test]
fn eds_streams_decode_to_the_counts_recorded() {
    let p = tmp("eds.emd");
    write_eds(&p);
    let f = open(&p).unwrap();
    assert!(f.signals.is_empty());
    let e = f.eds_si.as_ref().expect("the streams are described");
    assert_eq!((e.nx, e.ny, e.ids.len()), (NX, NY, DETS));
    assert_eq!(e.energy, EnergyAxis { offset: -0.05, dispersion: 0.01, unit: "keV".into(), channels: NE, calibrated: true });
    assert!((e.spatial.dx - 0.3).abs() < 1e-12 && e.spatial.unit == "nm");
    assert_eq!(f.summary(), [format!("EDS: {NX} × {NY} px, -0.05 to 0.11 keV, {NE} channels, 2 detectors")]);

    let s = f.read_eds(GB, &Control::none()).unwrap();
    assert_eq!((s.kind, s.nx, s.ny, s.ne), (LossKind::Eds, NX, NY, NE));
    assert!(s.quick_windows());
    for y in 0..NY {
        for x in 0..NX {
            let want: Vec<f64> = (0..NE).map(|c| expected(y * NX + x, c)).collect();
            assert_eq!(s.spectrum(x, y).unwrap(), want, "({x}, {y})");
        }
    }
    let all = s.sum_spectrum(Rect::full(NX, NY), GB, &Control::none()).unwrap();
    assert_eq!(all, (0..NE).map(|c| (0..NX * NY).map(|i| expected(i, c)).sum()).collect::<Vec<f64>>());
    let r = Rect { x: 1, y: 1, w: 3, h: 2 };
    let part = s.sum_spectrum(r, GB, &Control::none()).unwrap();
    let want: Vec<f64> = (0..NE).map(|c| (1..3).flat_map(|y| (1..4).map(move |x| y * NX + x)).map(|i| expected(i, c)).sum()).collect();
    assert_eq!(part, want);
    let win = s.window_image(Rect::full(NX, NY), 3..9, GB, &Control::none()).unwrap();
    assert_eq!(win, (0..NX * NY).map(|i| (3..9).map(|c| expected(i, c)).sum()).collect::<Vec<f64>>());
    assert!(s.notes.iter().any(|n| n.contains("2 detectors and 2 frames")), "{:?}", s.notes);
    assert_eq!(s.notes.len(), 2, "{:?}", s.notes);
    assert!(s.notes.iter().any(|n| n.contains("2 values beyond")), "{:?}", s.notes);
    // Too little memory is refused with the sizes.
    assert!(matches!(f.read_eds(100, &Control::none()), Err(SpectrumError::OverMemory { .. })));
}

#[test]
fn a_cube_rebuilt_from_its_pca_reads_like_the_original() {
    let p = tmp("eds_pca.emd");
    write_eds(&p);
    let f = open(&p).unwrap();
    let s = f.read_eds(GB, &Control::none()).unwrap();
    let settings = SpectrumSettings { poisson: fsb_pca::Setting::Value(false), ..SpectrumSettings::default() };
    let d = decompose_binned(&s, &PcaRegion::full(&s), 2, &settings, &Control::none()).unwrap();
    assert_eq!(d.energy, binned_axis(&s.energy, &(0..NE), 2));
    assert_eq!((d.energy.channels, d.bin), (NE / 2, 2));
    // Every component: the binned cube itself.
    let r = d.rebuilt(&s, d.kept()).unwrap();
    assert_eq!((r.nx, r.ny, r.ne), (NX, NY, NE / 2));
    for (x, y) in [(0, 0), (4, 2), (2, 1)] {
        let a = s.spectrum(x, y).unwrap();
        let b = r.spectrum(x, y).unwrap();
        for (k, v) in b.iter().enumerate() {
            assert!((v - (a[2 * k] + a[2 * k + 1])).abs() < 1e-3, "({x}, {y}) bin {k}: {v}");
        }
    }
    let sum = r.sum_spectrum(Rect::full(NX, NY), GB, &Control::none()).unwrap();
    let win = r.window_image(Rect::full(NX, NY), 0..NE / 2, GB, &Control::none()).unwrap();
    assert!((sum.iter().sum::<f64>() - win.iter().sum::<f64>()).abs() < 1e-2);
    // Made from part of the scan, it can't stand for the whole.
    let part = PcaRegion { rect: Rect { x: 0, y: 0, w: 3, h: 3 }, channels: 0..NE };
    let d = decompose_binned(&s, &part, 1, &settings, &Control::none()).unwrap();
    assert!(d.rebuilt(&s, 1).is_err());
}

// ---------------------------------------------------------------- DM

/// A minimal little-endian DM3 file holding one image.
struct Dm3 {
    out: Vec<u8>,
}

impl Dm3 {
    fn name(&mut self, kind: u8, name: &str) {
        self.out.push(kind);
        self.out.extend((name.len() as u16).to_be_bytes());
        self.out.extend(name.as_bytes());
    }
    fn info(&mut self, info: &[u32]) {
        self.out.extend(b"%%%%");
        self.out.extend((info.len() as u32).to_be_bytes());
        for i in info {
            self.out.extend(i.to_be_bytes());
        }
    }
    fn group(&mut self, name: &str, n: u32) {
        self.name(20, name);
        self.out.extend([0, 0]);
        self.out.extend(n.to_be_bytes());
    }
    fn u32(&mut self, name: &str, v: u32) {
        self.name(21, name);
        self.info(&[5]);
        self.out.extend(v.to_le_bytes());
    }
    fn f32(&mut self, name: &str, v: f32) {
        self.name(21, name);
        self.info(&[6]);
        self.out.extend(v.to_le_bytes());
    }
    fn text(&mut self, name: &str, s: &str) {
        self.name(21, name);
        self.info(&[20, 4, s.encode_utf16().count() as u32]);
        for c in s.encode_utf16() {
            self.out.extend(c.to_le_bytes());
        }
    }
    fn floats(&mut self, name: &str, v: &[f32]) {
        self.name(21, name);
        self.info(&[20, 6, v.len() as u32]);
        for x in v {
            self.out.extend(x.to_le_bytes());
        }
    }
    fn calibration(&mut self, origin: f32, scale: f32, units: &str) {
        self.group("", 3);
        self.f32("Origin", origin);
        self.f32("Scale", scale);
        self.text("Units", units);
    }
}

/// A DM3 spectrum image as Gatan writes one: dimensions x, y, energy, each energy a whole image.
fn write_dm3(path: &Path, nx: usize, ny: usize, ne: usize, value: impl Fn(usize, usize, usize) -> f32) {
    let mut d = Dm3 { out: Vec::new() };
    d.out.extend([0, 0]);
    d.out.extend(1u32.to_be_bytes());
    d.group("ImageList", 1);
    d.group("", 3);
    d.text("Name", "EELS Spectrum Image");
    d.group("ImageTags", 1);
    d.group("Meta Data", 2);
    d.text("Format", "Spectrum image");
    d.text("Signal", "EELS");
    d.group("ImageData", 4);
    d.group("Calibrations", 1);
    d.group("Dimension", 3);
    d.calibration(0.0, 0.002, "µm");
    d.calibration(0.0, 0.002, "µm");
    // Energy = scale x (channel - origin): 150 eV at channel 0.
    d.calibration(-600.0, 0.25, "eV");
    d.u32("DataType", 2);
    d.group("Dimensions", 3);
    for n in [nx, ny, ne] {
        d.u32("", n as u32);
    }
    let mut data = Vec::with_capacity(nx * ny * ne);
    for e in 0..ne {
        for y in 0..ny {
            for x in 0..nx {
                data.push(value(x, y, e));
            }
        }
    }
    d.floats("Data", &data);
    let mut file = Vec::new();
    file.extend(3u32.to_be_bytes());
    file.extend((d.out.len() as u32).to_be_bytes());
    file.extend(1u32.to_be_bytes());
    file.extend(d.out);
    file.extend([0u8; 8]);
    std::fs::write(path, file).unwrap();
}

#[test]
fn a_dm_spectrum_image_reads_spectrum_by_spectrum() {
    let (nx, ny, ne) = (6, 4, 10);
    let v = |x: usize, y: usize, e: usize| (x * 100 + y * 10 + e) as f32 + 0.5;
    let p = tmp("si.dm3");
    write_dm3(&p, nx, ny, ne, v);
    let f = open(&p).unwrap();
    assert_eq!(f.signals.len(), 1);
    let s = &f.signals[0];
    assert_eq!((s.kind, s.nx, s.ny, s.ne), (LossKind::CoreLoss, nx, ny, ne));
    assert_eq!((s.energy.offset, s.energy.dispersion, s.energy.unit.as_str()), (150.0, 0.25, "eV"));
    assert!((s.spatial.dx - 2.0).abs() < 1e-6 && s.spatial.unit == "nm", "{:?}", s.spatial);
    for (x, y) in [(0, 0), (5, 3), (2, 1)] {
        assert_eq!(s.spectrum(x, y).unwrap(), (0..ne).map(|e| v(x, y, e) as f64).collect::<Vec<_>>());
    }
    let win = s.window_image(Rect::full(nx, ny), 2..5, GB, &Control::none()).unwrap();
    assert_eq!(win[nx + 3], (2..5).map(|e| v(3, 1, e) as f64).sum::<f64>());
    // The image reader shows it as each spectrum's total, and marks the file.
    let im = fsb_engine::reader::open(&p, 0).unwrap();
    assert_eq!((im.w, im.h, im.frames, im.spectra.clone()), (nx, ny, 1, vec!["EELS".to_string()]));
    let row = im.frame().unwrap();
    assert_eq!(row[nx + 3], (0..ne).map(|e| v(3, 1, e)).sum::<f32>());
    assert!(im.scale.is_some_and(|s| (s - 2.0).abs() < 1e-6) && im.unit == "nm");
}


// ---------------------------------------------------------------- NMF

/// Three known spectra (peaks at channels 10, 30 and 50 on a small background), each with a map.
fn known(c: usize, e: usize) -> f32 {
    let centre = [10.0, 30.0, 50.0][c];
    (100.0 * (-((e as f32 - centre) / 4.0).powi(2)).exp()) + 1.0
}

fn amount(c: usize, x: usize, y: usize) -> f32 {
    match c {
        0 => 1.0 + x as f32,
        1 => 1.0 + y as f32,
        _ => 1.0 + ((x * 7 + y * 3) % 5) as f32,
    }
}

#[test]
fn nmf_finds_the_spectra_a_cube_is_made_of() {
    let (nx, ny, ne) = (12, 10, 64);
    let v = |x: usize, y: usize, e: usize| (0..3).map(|c| amount(c, x, y) * known(c, e)).sum::<f32>();
    let p = tmp("nmf.dm3");
    write_dm3(&p, nx, ny, ne, v);
    let f = open(&p).unwrap();
    let s = &f.signals[0];
    let r = nmf(s, &PcaRegion::full(s), 1, 3, true, Floor::none(), GB, &fsb_engine::task::Stop::never()).unwrap();
    assert_eq!((r.spectra.len(), r.maps.len(), r.bin), (3, 3, 1));
    assert!(r.spectra.iter().all(|sp| sp.len() == ne && sp.iter().all(|v| *v >= 0.0)));
    assert!(r.maps.iter().all(|m| m.len() == nx * ny && m.iter().all(|v| *v >= 0.0)));
    // The cube is made again closely.
    let mut worst = 0f32;
    for y in 0..ny {
        for x in 0..nx {
            for e in 0..ne {
                let fit: f32 = (0..3).map(|k| r.maps[k][y * nx + x] * r.spectra[k][e]).sum();
                worst = worst.max((fit - v(x, y, e)).abs() / v(x, y, e));
            }
        }
    }
    assert!(worst < 0.05, "worst relative misfit {worst}");
    // Each component's peak is at one of the known peaks, each found once.
    let mut peaks: Vec<usize> = r.spectra.iter().map(|sp| (0..ne).max_by(|a, b| sp[*a].total_cmp(&sp[*b])).unwrap()).collect();
    peaks.sort();
    assert_eq!(peaks, [10, 30, 50]);
    // As components, the cube reads like the original.
    let c = s.from_components(r.energy.clone(), r.spectra.clone(), r.maps.clone(), "NMF").unwrap();
    let a = s.sum_spectrum(Rect::full(nx, ny), GB, &Control::none()).unwrap();
    let b = c.sum_spectrum(Rect::full(nx, ny), GB, &Control::none()).unwrap();
    assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() / a < 0.05));

    // On a rectangle and an energy range only, binned in pairs.
    let part = PcaRegion { rect: Rect { x: 2, y: 1, w: 6, h: 5 }, channels: 20..60 };
    let r = nmf(s, &part, 2, 2, true, Floor::none(), GB, &fsb_engine::task::Stop::never()).unwrap();
    assert_eq!((r.maps[0].len(), r.spectra[0].len(), r.energy.channels), (30, 20, 20));
    assert_eq!(r.energy, binned_axis(&s.energy, &(20..60), 2));
    // Too little memory is refused.
    assert!(matches!(nmf(s, &PcaRegion::full(s), 1, 3, true, Floor::none(), 1000, &fsb_engine::task::Stop::never()), Err(SpectrumError::OverMemory { .. })));
}
