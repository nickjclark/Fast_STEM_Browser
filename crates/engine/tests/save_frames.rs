//! A processed save covers every frame in the file, even those the viewer did not keep in memory.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fsb_engine::export::{self, Format, Look, Request, What};
use fsb_engine::filters::*;
use rust_hdf5::H5File;
use fsb_save::IfExists;

const H: usize = 6;
const W: usize = 8;

fn pixel(frame: usize, y: usize, x: usize) -> f32 {
    (frame * 1000 + y * 10 + x) as f32
}

/// A small Velox-style EMD: (rows, columns, frames).
fn write_emd(path: &Path, frames: usize, chunked: bool) {
    let f = H5File::create(path).unwrap();
    let images = f.create_group("Data").unwrap().create_group("Image").unwrap();
    let g = images.create_group("image0").unwrap();
    // A second channel: the first one's pixels plus 5000.
    let d: Vec<f32> = (0..H).flat_map(|y| (0..W).flat_map(move |x| (0..frames).map(move |k| pixel(k, y, x) + 5000.0))).collect();
    images.create_group("image1").unwrap().new_dataset::<f32>().shape([H, W, frames]).create("Data").unwrap().write_raw(&d).unwrap();
    if chunked {
        let ds = g.new_dataset::<f32>().shape([H, W, frames]).chunk(&[H, W, 1]).create("Data").unwrap();
        for k in 0..frames {
            let d: Vec<f32> = (0..H).flat_map(|y| (0..W).map(move |x| pixel(k, y, x))).collect();
            let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
            ds.write_chunk_at(&[0, 0, k], &bytes).unwrap();
        }
    } else {
        let d: Vec<f32> = (0..H).flat_map(|y| (0..W).flat_map(move |x| (0..frames).map(move |k| pixel(k, y, x)))).collect();
        g.new_dataset::<f32>().shape([H, W, frames]).create("Data").unwrap().write_raw(&d).unwrap();
    }
    f.close().unwrap();
}

/// Adds 100, and fails on the frame whose first pixel is `fail_on`.
struct Plus100 {
    fail_on: Option<f32>,
}

impl Filter for Plus100 {
    fn id(&self) -> &'static str {
        "plus_100"
    }
    fn name(&self) -> &'static str {
        "Plus 100"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        if self.fail_on == Some(p.data[0]) {
            return Err(FilterError::Msg("no peaks found".into()));
        }
        Ok(p.data.iter().map(|v| v + 100.0).collect())
    }
}

/// A request as the viewer makes it when only the first `held` frames fit in memory.
fn request(file: &Path, out: &Path, held: usize, format: Format, fail_on: Option<f32>) -> Request {
    let info = ImageInfo { w: W, h: H, channels: vec!["image".into()], ..Default::default() };
    let data: Vec<f32> = (0..held).flat_map(|k| (0..H).flat_map(move |y| (0..W).map(move |x| pixel(k, y, x)))).collect();
    let layers = vec![Layer::new(Arc::new(Plus100 { fail_on }), &info)];
    let mut r = Request {
        path: out.to_path_buf(),
        if_exists: IfExists::Refuse,
        format,
        what: What::Processed,
        all_channels: false,
        file: file.to_path_buf(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: held,
        info,
        data: Arc::new(data),
        graph: Default::default(),
        out: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        files: Arc::new(fsb_engine::graph::OnDisk::new()),
        following: None,
        finished: vec![None; held],
        look: Look { look: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 1.0), scale_bar: false, percentiles: None },
        threads: 2,
        made: None,
        pixel_size: None,
    };
    r.set_list(&layers);
    r
}

fn run(r: &Request) -> Result<export::Outcome, String> {
    export::run(r, Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new((0.0, String::new()))))
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("stem_save_frames_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn check_all_frames(chunked: bool, name: &str) {
    let d = folder(name);
    let (file, out) = (d.join("in.emd"), d.join("out.hspy"));
    write_emd(&file, 5, chunked);
    run(&request(&file, &out, 2, Format::Hspy, None)).unwrap();
    let f = hdf5_pure::File::open(&out).unwrap();
    let ds = f.dataset("Experiments/000_image/data").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![5, H as u64, W as u64], "every frame in the file must be saved");
    let raw = ds.read_raw().unwrap();
    let got: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let want: Vec<f32> = (0..5).flat_map(|k| (0..H).flat_map(move |y| (0..W).map(move |x| pixel(k, y, x) + 100.0))).collect();
    assert_eq!(got, want);
    drop(f);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_save_of_a_line_records_its_list_of_filters() {
    let d = folder("record");
    let file = d.join("in.emd");
    write_emd(&file, 2, false);
    let r = request(&file, &d.join("with.hspy"), 2, Format::Hspy, None);
    run(&r).unwrap();
    assert_eq!(fsb_save::read_recipes(&d.join("with.hspy")).unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_processed_save_covers_frames_beyond_those_in_memory() {
    check_all_frames(false, "plain");
    // A processed save covers frames beyond those in memory when chunked.
    {
        check_all_frames(true, "chunked");
    }
}

#[test]
fn a_processed_save_is_titled_with_the_channel_name() {
    let d = folder("title");
    let (file, out) = (d.join("in.emd"), d.join("out.hspy"));
    write_emd(&file, 2, false);
    let mut r = request(&file, &out, 2, Format::Hspy, None);
    r.info.channels = vec!["Filtered iDPC".into(), "HAADF".into()];
    run(&r).unwrap();
    let f = hdf5_pure::File::open(&out).unwrap();
    assert!(f.dataset("Experiments/000_Filtered iDPC/data").is_ok(), "the save should carry the channel's name");
    drop(f);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_layer_failing_on_a_frame_not_in_memory_stops_the_save_and_writes_nothing() {
    let d = folder("fails");
    let (file, out) = (d.join("in.emd"), d.join("out.hspy"));
    write_emd(&file, 5, false);
    let e = run(&request(&file, &out, 2, Format::Hspy, Some(pixel(4, 0, 0)))).err().expect("the save must stop");
    assert!(e.contains("Plus 100") && e.contains("frame 5 of 5") && e.contains("no peaks found"), "{e}");
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|x| x.unwrap().file_name()).collect();
    assert_eq!(left, vec![std::ffi::OsString::from("in.emd")], "nothing may be left behind");
    let _ = std::fs::remove_dir_all(&d);
}

/// Replaces the image with the file's other channel.
struct UsesOtherChannel;

impl Filter for UsesOtherChannel {
    fn id(&self) -> &'static str {
        "uses_other"
    }
    fn name(&self) -> &'static str {
        "Uses other channel"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        cx.channels.get(1).map(|p| p.data.to_vec()).map_err(FilterError::Msg)
    }
}

#[test]
fn a_layer_using_another_channel_gets_the_same_frame_beyond_those_in_memory() {
    let d = folder("channels");
    let (file, out) = (d.join("in.emd"), d.join("out.hspy"));
    write_emd(&file, 5, false);
    let mut r = request(&file, &out, 2, Format::Hspy, None);
    let layers = vec![Layer::new(Arc::new(UsesOtherChannel), &r.info)];
    r.set_list(&layers);
    run(&r).unwrap();
    let f = hdf5_pure::File::open(&out).unwrap();
    let raw = f.dataset("Experiments/000_image/data").unwrap().read_raw().unwrap();
    let got: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let want: Vec<f32> = (0..5).flat_map(|k| (0..H).flat_map(move |y| (0..W).map(move |x| pixel(k, y, x) + 5000.0))).collect();
    assert_eq!(got, want);
    drop(f);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn viewer_and_saved_file_read_the_same_calibration_from_a_velox_file() {
    let d = folder("calibration");
    let file = d.join("in.emd");
    {
        let f = H5File::create(&file).unwrap();
        let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
        let data: Vec<f32> = vec![0.0; H * W];
        g.new_dataset::<f32>().shape([H, W]).create("Data").unwrap().write_raw(&data).unwrap();
        let md = br#"{"BinaryResult":{"PixelSize":{"width":"2e-10","height":"3e-10"},"PixelUnitX":"m","Offset":{"x":"1e-9","y":"-1e-9"}}}"#;
        let mut column = md.to_vec();
        column.resize(200, 0);
        g.new_dataset::<u8>().shape([200, 1]).create("Metadata").unwrap().write_raw(&column).unwrap();
        f.close().unwrap();
    }
    let viewer = fsb_engine::reader::open(&file, 0).unwrap();
    let saved = export::source_info(&file, 0).unwrap();
    assert_eq!(viewer.unit, "m");
    let pixel = viewer.scale.unwrap();
    assert!((pixel * 1e9 - saved.x.scale).abs() < 1e-9 && saved.x.unit == "nm", "{pixel} m against {} {}", saved.x.scale, saved.x.unit);
    assert!((saved.y.scale - 0.3).abs() < 1e-9 && (saved.x.offset - 1.0).abs() < 1e-9 && (saved.y.offset + 1.0).abs() < 1e-9);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_tiff_of_a_processed_stack_has_every_frame() {
    let d = folder("tiff");
    let (file, out) = (d.join("in.emd"), d.join("out.tif"));
    write_emd(&file, 5, false);
    run(&request(&file, &out, 2, Format::Tiff { ty: fsb_engine::export::TiffType::Own }, None)).unwrap();
    // 5 frames of float32, after the header and directories.
    let size = std::fs::metadata(&out).unwrap().len() as usize;
    assert!(size >= 5 * H * W * 4, "only {size} bytes");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn each_bragg_output_is_saved_to_a_file_of_its_own() {
    use fsb_engine::lattice::LatticeKind;
    let d = folder("bragg_each");
    let n = 64;
    // Two waves, one per lattice, on a flat background.
    let wave = |fx: f64, fy: f64| (0..n * n).map(move |i| (std::f64::consts::TAU * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos()).collect::<Vec<f64>>();
    let (a, b) = (wave(8.0 / 64.0, 0.0), wave(0.0, 12.0 / 64.0));
    let img: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (10.0 + x + y) as f32).collect();
    let file = d.join("in.emd");
    let f = H5File::create(&file).unwrap();
    let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
    g.new_dataset::<f32>().shape([n, n, 1]).create("Data").unwrap().write_raw(&img).unwrap();
    f.close().unwrap();
    let info = ImageInfo { w: n, h: n, channels: vec!["image".into()], ..Default::default() };
    let mut layer = Layer::new(Registry::builtin().get("bragg").unwrap(), &info);
    let lattice = |g, keep| bragg::Object::lattice(LatticeKind::Rectangular, g, 1, keep);
    layer.params[bragg::OBJECTS] = bragg::to_value(&[lattice([[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], true), lattice([[0.0, 12.0 / 64.0], [40.0 / 64.0, 0.0]], false)]);
    let mut c = export::Capture {
        file: file.clone(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: 1,
        info,
        data: Arc::new(img),
        graph: Default::default(),
        out: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        files: Arc::new(fsb_engine::graph::OnDisk::new()),
        following: None,
        finished: vec![None],
        held: Vec::new(),
        total_frames: 1,
        shows_processed: true,
        look: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 1.0),
        unseen: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 0.0),
        percentiles: (1.0, 99.0),
        removed: fsb_engine::Look { map: fsb_engine::Colormap::ICEBURN, lo: 0.0, hi: 0.0, gamma: 1.0, mode: fsb_engine::Mode::Diverging },
        threads: 2,
        made: None,
        pixel_size: None,
        line_end: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        choices: Vec::new(),
        own_type: "uint16".into(),
    };
    c.set_list(&[layer]);
    let rs = c.each_output(Format::Hspy, d.join("out.hspy"), IfExists::Refuse, false);
    assert_eq!(rs.len(), 4);
    for r in &rs {
        run(r).unwrap();
    }
    let read = |name: &str| {
        let f = hdf5_pure::File::open(d.join(name)).unwrap();
        let raw = f.dataset("Experiments/000_image/data").unwrap().read_raw().unwrap();
        raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>()
    };
    let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
    // As set: lattice 1 kept, lattice 2 removed. Then each alone, then neither.
    for (name, want) in [("out.hspy", (1.0, 0.0)), ("out_lattice1.hspy", (1.0, 0.0)), ("out_lattice2.hspy", (0.0, 1.0)), ("out_rest.hspy", (0.0, 0.0))] {
        let o = read(name);
        let got = (corr(&o, &a), corr(&o, &b));
        assert!((got.0 - want.0).abs() < 0.1 && (got.1 - want.1).abs() < 0.1, "{name}: {got:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn each_output_of_strain_writes_all_eight_files() {
    let d = folder("gpa_each");
    let n = 64;
    let g = [[0.125, 0.0], [0.0, 0.125]];
    let img: Vec<f32> = (0..n * n).map(|i| (2.0 + (std::f64::consts::TAU * g[0][0] * (i % n) as f64).cos() + (std::f64::consts::TAU * g[1][1] * (i / n) as f64).cos()) as f32).collect();
    let file = d.join("in.emd");
    let f = H5File::create(&file).unwrap();
    let grp = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
    grp.new_dataset::<f32>().shape([n, n, 1]).create("Data").unwrap().write_raw(&img).unwrap();
    f.close().unwrap();
    let info = ImageInfo { w: n, h: n, channels: vec!["image".into()], ..Default::default() };
    let mut layer = Layer::new(Registry::builtin().get("gpa").unwrap(), &info);
    layer.params[gpa::SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
    let mut c = export::Capture {
        file: file.clone(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: 1,
        info,
        data: Arc::new(img),
        graph: Default::default(),
        out: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        files: Arc::new(fsb_engine::graph::OnDisk::new()),
        following: None,
        finished: vec![None],
        held: Vec::new(),
        total_frames: 1,
        shows_processed: true,
        look: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 1.0),
        unseen: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 0.0),
        percentiles: (1.0, 99.0),
        removed: fsb_engine::Look { map: fsb_engine::Colormap::ICEBURN, lo: 0.0, hi: 0.0, gamma: 1.0, mode: fsb_engine::Mode::Diverging },
        threads: 2,
        made: None,
        pixel_size: None,
        line_end: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        choices: Vec::new(),
        own_type: "uint16".into(),
    };
    c.set_list(&[layer]);
    let rs = c.each_output(Format::Hspy, d.join("out.hspy"), IfExists::Refuse, false);
    assert_eq!(rs.len(), 8);
    for r in &rs {
        run(r).unwrap();
    }
    for e in ["spot1", "spot2", "exx", "eyy", "exy", "rotation", "hydrostatic", "max_shear"] {
        assert!(d.join(format!("out_{e}.hspy")).exists(), "{e}");
    }
    // Max shear is written as its size, a number for each pixel.
    let f = hdf5_pure::File::open(d.join("out_max_shear.hspy")).unwrap();
    let shape = f.dataset("Experiments/000_image/data").unwrap().shape().unwrap();
    assert_eq!(shape.iter().product::<u64>(), (n * n) as u64);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_saved_picture_has_the_colours_on_screen_reversed_or_not() {
    use fsb_engine::{Colormap, GPU_WIDTH};
    let d = folder("colours");
    let file = d.join("in.emd");
    write_emd(&file, 1, false);
    let table = Colormap::gpu_table();
    let (lo, hi) = (100.0f32, 157.0f32);
    for m in [Colormap::GREY, Colormap::INFERNO, Colormap::TORCH, Colormap::TORCH.with_reversed(true), Colormap::from_key("ember_r").unwrap()] {
        let mut r = request(&file, &d.join("unused.png"), 1, Format::Clipboard, None);
        r.look = Look { look: fsb_engine::Look::plain(m, lo, hi), scale_bar: false, percentiles: None };
        let im = run(&r).unwrap().image.expect("a picture for the clipboard");
        assert_eq!((im.width, im.height), (W, H));
        let row = &table[(m.gpu_row() * GPU_WIDTH * 4) as usize..][..(GPU_WIDTH * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                // The entry the screen's shader picks for this pixel.
                let t = (pixel(0, y, x) + 100.0 - lo) / (hi - lo);
                let k = (t * 255.0 + 0.5) as usize * 4;
                assert_eq!(&im.rgba[(y * W + x) * 4..][..3], &row[k..k + 3], "{} at {x},{y}", m.key());
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_saved_picture_follows_a_log_scale_and_a_signed_result_s_map() {
    use fsb_engine::{Colormap, Mode};
    let d = folder("modes");
    let file = d.join("in.emd");
    write_emd(&file, 1, false);
    let picture = |look: fsb_engine::Look, percentiles: Option<(f64, f64)>| {
        let mut r = request(&file, &d.join("unused.png"), 1, Format::Clipboard, None);
        r.look = Look { look, scale_bar: false, percentiles };
        run(&r).unwrap().image.expect("a picture for the clipboard")
    };
    // Every pixel in the colour the screen gives its value.
    let same = |im: &fsb_save::render::RgbaImage, look: fsb_engine::Look, what: &str| {
        for y in 0..H {
            for x in 0..W {
                assert_eq!(&im.rgba[(y * W + x) * 4..][..3], &look.rgb(pixel(0, y, x) + 100.0), "{what} at {x},{y}");
            }
        }
    };
    // A log scale on screen: the limits are log10 of black and white.
    let log = fsb_engine::Look { map: Colormap::TORCH, lo: 2.0, hi: 2.2, gamma: 0.8, mode: Mode::Log };
    let im = picture(log, None);
    same(&im, log, "log");
    let plain = picture(fsb_engine::Look { lo: 100.0, hi: 10f32.powf(2.2), mode: Mode::Plain, ..log }, None);
    assert_ne!(im.rgba, plain.rgba, "a log picture is not the plain one");
    // A signed result: about zero in its diverging map.
    let signed = fsb_engine::Look { map: Colormap::ICEBURN, lo: -140.0, hi: 140.0, gamma: 1.0, mode: Mode::Diverging };
    same(&picture(signed, None), signed, "about zero");
    // Not on screen: the limits come from the data, on the log scale all the same.
    let unseen = fsb_engine::Look { map: Colormap::TORCH, lo: 0.0, hi: 0.0, gamma: 1.0, mode: Mode::Log };
    let (lo, hi) = fsb_engine::Look::log_limits(100.0, 157.0);
    same(&picture(unseen, Some((0.0, 100.0))), fsb_engine::Look { lo, hi, ..unseen }, "log at percentiles");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_image_made_from_a_4d_file_saves_from_memory_under_its_name() {
    // The MIB file doesn't exist: nothing may be read from it.
    let d = folder("made");
    let (file, out) = (d.join("scan.mib"), d.join("out.hspy"));
    for what in [What::Original, What::Processed] {
        let _ = std::fs::remove_file(&out);
        let mut r = request(&file, &out, 1, Format::Hspy, None);
        r.what = what;
        r.info.channels = vec!["Sum".into()];
        r.info.scale = Some(0.25);
        r.info.unit = "nm".into();
        r.made = Some("iDPC".into());
        let layers = if what == What::Original { Vec::new() } else { r.graph.list(&r.out) };
        r.set_list(&layers);
        run(&r).unwrap_or_else(|e| panic!("{what:?}: {e}"));
        let f = hdf5_pure::File::open(&out).unwrap();
        let ds = f.dataset("Experiments/000_iDPC/data").unwrap_or_else(|_| panic!("{what:?}: saved under its name"));
        let got: Vec<f32> = ds.read_raw().unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let add = if what == What::Processed { 100.0 } else { 0.0 };
        let want: Vec<f32> = (0..H).flat_map(|y| (0..W).map(move |x| pixel(0, y, x) + add)).collect();
        assert_eq!(got, want, "{what:?}");
        drop(f);
        let back = export::source_info(&out, 0).unwrap();
        assert!((back.x.scale - 0.25).abs() < 1e-9 && back.x.unit == "nm", "{what:?}: {} {}", back.x.scale, back.x.unit);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_pixel_size_set_by_hand_is_the_one_saved() {
    let d = folder("hand_scale");
    let (file, out) = (d.join("in.emd"), d.join("out.hspy"));
    write_emd(&file, 2, false);
    let mut r = request(&file, &out, 2, Format::Hspy, None);
    r.pixel_size = Some(0.0313);
    run(&r).unwrap();
    let im = fsb_engine::reader::open(&out, 0).unwrap();
    assert_eq!((im.scale, im.unit.as_str()), (Some(0.0313), "nm"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_compressed_velox_series_is_read_a_part_at_a_time() {
    // Rows, columns, frames, compressed in tiles of two frames each: frames 1 to 3 cross a tile
    // edge on both sides.
    let frames = 6;
    let dir = std::env::temp_dir().join(format!("stem_lazy_emd_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("series.emd");
    {
        let f = H5File::create(&path).unwrap();
        let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
        let d: Vec<f32> = (0..H).flat_map(|y| (0..W).flat_map(move |x| (0..frames).map(move |k| pixel(k, y, x)))).collect();
        g.new_dataset::<f32>().shape([H, W, frames]).chunk(&[H, W / 2 + 1, 2]).deflate(4).create("Data").unwrap().write_raw(&d).unwrap();
        f.close().unwrap();
    }
    let im = fsb_engine::reader::open(&path, 0).unwrap();
    assert_eq!((im.w, im.h, im.frames), (W, H, frames));
    assert!(!im.read_at_open(), "only the first frame is unpacked when opened");
    let want = |k: usize| -> Vec<f32> { (0..H).flat_map(|y| (0..W).map(move |x| pixel(k, y, x))).collect() };
    assert_eq!(im.frame().unwrap(), want(0));
    assert_eq!(im.frames_range(1, 3).unwrap(), [want(1), want(2), want(3)].concat());
    assert_eq!(im.frames_up_to(frames).unwrap(), (0..frames).flat_map(want).collect::<Vec<_>>());
    let raw = im.raw_frames(0).unwrap();
    let back: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(back, (0..frames).flat_map(want).collect::<Vec<_>>());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_processed_save_is_at_the_result_s_size_and_pixel_size() {
    use fsb_engine::filters::geometry::{Bin, Crop};
    let d = folder("sizes");
    let (file, out) = (d.join("in.emd"), d.join("out.hspy"));
    write_emd(&file, 3, false);
    let mut r = request(&file, &out, 1, Format::Hspy, None);
    // Crop to 6 x 4 at (1, 2), then bin 2 x 2: 3 x 2 pixels twice the size.
    let mut crop = Layer::new(Arc::new(Crop), &r.info);
    crop.params = vec![Value::Num(1.0), Value::Num(2.0), Value::Num(6.0), Value::Num(4.0)];
    let bin = Layer::new(Arc::new(Bin), &r.info);
    r.set_list(&[crop, bin]);
    r.pixel_size = Some(0.1);
    run(&r).unwrap();
    let im = fsb_engine::reader::open(&out, 0).unwrap();
    assert_eq!((im.w, im.h, im.frames), (3, 2, 3));
    assert!(im.scale.is_some_and(|s| (s - 0.2).abs() < 1e-9), "{:?} {}", im.scale, im.unit);
    let got = im.frames_range(2, 1).unwrap();
    let mean = |x: usize, y: usize| (0..2).flat_map(|dy| (0..2).map(move |dx| pixel(2, 2 + 2 * y + dy, 1 + 2 * x + dx))).sum::<f32>() / 4.0;
    assert_eq!(got, vec![mean(0, 0), mean(1, 0), mean(2, 0), mean(0, 1), mean(1, 1), mean(2, 1)]);
    let _ = std::fs::remove_dir_all(&d);
}

/// A saved file keeps what Info shows: dwell time, detector and when it was acquired, where
/// HyperSpy keeps them, and the viewer reads them back. They were once only in the copy of the
/// source file's own metadata, which Info doesn't read.
#[test]
fn a_saved_file_keeps_dwell_time_detector_and_date() {
    use fsb_save::{Hdf5Options, Job, Meta, Signal, save_hdf5};
    let d = folder("facts");
    let (file, out) = (d.join("in.hspy"), d.join("out.hspy"));
    let img: Vec<f32> = (0..H * W).map(|i| pixel(0, i / W, i % W)).collect();
    let mut s = Signal::image("HAADF", H, W, &img).calibrated(0.02, "nm");
    s.metadata.set("Acquisition_instrument.TEM.dwell_time", Meta::Float(3e-6));
    s.metadata.set("Acquisition_instrument.TEM.detector", Meta::Str("HAADF".into()));
    s.metadata.set("Acquisition_instrument.TEM.beam_energy", Meta::Float(80.0));
    s.metadata.set("General.date", Meta::Str("2025-04-05".into()));
    s.metadata.set("General.time", Meta::Str("17:19:19".into()));
    save_hdf5(&file, &[s], &Hdf5Options { if_exists: IfExists::Replace, ..Hdf5Options::default() }, &Job::new()).unwrap();

    run(&request(&file, &out, 1, Format::Hspy, None)).unwrap();
    let m = fsb_engine::metadata::read(&out).unwrap();
    let im = &m.images[0];
    assert_eq!(im.dwell_s, Some(3e-6));
    assert_eq!(im.detector.as_deref(), Some("HAADF"));
    assert_eq!(m.voltage_v, Some(80_000.0));
    let a = m.acquired.expect("acquired");
    assert_eq!((a.date.as_deref(), a.time.as_deref()), (Some("2025-04-05"), Some("17:19:19")));
    let _ = std::fs::remove_dir_all(&d);
}
