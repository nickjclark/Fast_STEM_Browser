//! The Noise2Void add-on downloaded for real, in a test program of its own: it sets where the
//! add-on is for the whole program, which would change what the tests in `n2v.rs` use.

use std::path::Path;
use std::time::Duration;

use browse_core::n2v::client::Session;

fn wait_until(s: &Session, what: impl Fn(&browse_core::n2v::client::State) -> bool) {
    let t0 = std::time::Instant::now();
    while !s.with_state(&what) {
        assert!(t0.elapsed() < Duration::from_secs(30), "timed out: {:?}", s.state());
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Downloads the processor-only add-on for this system from pytorch.org (196 MB on Windows) and
/// unpacks it: only the libraries are kept, and it is then found as installed. With
/// `STEM_N2V_TRAINER` set, the trainer also starts on it and reports the processor.
#[test]
#[ignore = "downloads about 200 MB from pytorch.org; run with --ignored"]
fn the_processor_only_add_on_downloads_and_unpacks() {
    use browse_core::n2v::addon;
    let pkg = addon::packages().into_iter().find(|p| p.kind == addon::Kind::Cpu || p.kind == addon::Kind::Mac).expect("a package");
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("n2v_addon");
    let _ = std::fs::remove_dir_all(&folder);
    let pr = addon::Progress::default();
    let t0 = std::time::Instant::now();
    let a = addon::install(&pkg, &folder, &pr).unwrap();
    eprintln!("installed in {:.0} s: {} bytes kept", t0.elapsed().as_secs_f64(), a.bytes());
    let names: Vec<String> = std::fs::read_dir(a.lib()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let lib = if cfg!(windows) { "torch_cpu.dll" } else if cfg!(target_os = "macos") { "libtorch_cpu.dylib" } else { "libtorch_cpu.so" };
    assert!(names.iter().any(|n| n == lib), "{names:?}");
    assert!(names.iter().all(|n| !n.ends_with(".lib") && !n.ends_with(".h")), "{names:?}");
    assert!(!folder.join("download.zip.part").exists() && !folder.join("lib.part").exists());
    assert_eq!(addon::read(&folder), Some(a.clone()));
    addon::set_chosen(Some(folder.clone()));
    assert_eq!(addon::installed().map(|i| i.folder), Some(folder.clone()));
    if std::env::var_os("STEM_N2V_TRAINER").is_some() {
        let t = browse_core::n2v::find_trainer().unwrap();
        assert_eq!(t.libs.as_deref(), Some(a.lib().as_path()));
        let s = Session::start(&t, || {}).unwrap();
        wait_until(&s, |st| st.device.is_some() || st.ended);
        let st = s.state();
        eprintln!("trainer on the add-on: {:?} {:?} {:?}", st.device, st.precision, st.error);
        assert_eq!(st.device.as_deref(), Some("CPU"));
    }
    addon::remove(&a).unwrap();
    assert!(!folder.exists());
}
