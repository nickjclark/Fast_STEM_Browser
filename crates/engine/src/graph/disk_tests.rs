use super::*;

/// An uncompressed 8-bit TIFF of `pages` pages of `side` x `side` px: one channel, a series.
fn tiff_pages(path: &Path, side: u32, pages: u32) {
    let entry = |tag: u16, kind: u16, value: u32| -> Vec<u8> { [tag.to_le_bytes().to_vec(), kind.to_le_bytes().to_vec(), 1u32.to_le_bytes().to_vec(), value.to_le_bytes().to_vec()].concat() };
    let (n, short, long) = (8u16, 3u16, 4u16);
    let ifd_len = 2 + 12 * n as u32 + 4;
    let page_len = ifd_len + side * side;
    let mut b: Vec<u8> = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    for k in 0..pages {
        let at = 8 + k * page_len;
        b.extend(n.to_le_bytes());
        for e in [entry(256, long, side), entry(257, long, side), entry(258, short, 8), entry(259, short, 1), entry(262, short, 1), entry(273, long, at + ifd_len), entry(278, long, side), entry(279, long, side * side)] {
            b.extend(e);
        }
        let next = if k + 1 < pages { at + page_len } else { 0 };
        b.extend(next.to_le_bytes());
        b.extend((0..side * side).map(|i| ((i + k * 7) % 251) as u8));
    }
    std::fs::write(path, b).unwrap();
}

fn pixel(k: u32, i: u32) -> f32 {
    ((i + k * 7) % 251) as f32
}

#[test]
fn a_file_is_read_by_its_path_with_what_is_held_handed_over() {
    let dir = std::env::temp_dir().join(format!("stem_on_disk_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("series.tif");
    tiff_pages(&path, 16, 4);
    let file = FileId { key: 7, path: path.clone(), version: 0 };
    let mut disk = OnDisk::new();
    // Read from the file: one channel, four frames, keyed by its name.
    let outs = disk.outputs(&file);
    assert_eq!(outs.len(), 1);
    let key = outs[0].0.key.clone();
    assert_eq!(key, keys_for(&reader::open(&path, 0).unwrap().channels, 1)[0]);
    let Shape::Image { info, frames, .. } = &outs[0].1 else { panic!("not an image") };
    assert_eq!((info.w, info.h, *frames), (16, 16, 4));
    assert_eq!(disk.image(&file, &key, 2).unwrap().data[5], pixel(2, 5));
    assert!(disk.image(&file, "nothing", 0).is_err());
    // A pixel size set by hand goes on channels of its size.
    disk.set_pixel_size(&path, 0.25, (16, 16));
    disk.found.lock().unwrap().clear();
    let Shape::Image { info, .. } = &disk.outputs(&file)[0].1 else { panic!("not an image") };
    assert_eq!((info.scale, info.unit.as_str()), (Some(0.25), "nm"));
    // Held frames are handed over as they are, the others read, a batch at a time.
    let mut disk = OnDisk::new().reading_ahead();
    let held = Arc::new(vec![-1.0f32; 16 * 16 * 2]);
    disk.hold_series(&file, &key, 16, 16, held.clone());
    let one = Plane::new(16, 16, vec![-3.0; 256]);
    disk.hold(&file, &key, 3, &one);
    assert!(disk.image(&file, &key, 1).unwrap().data.same(&PlaneData::frame(held.clone(), 256, 256)));
    assert!(disk.image(&file, &key, 3).unwrap().data.same(&one.data));
    assert_eq!(disk.image(&file, &key, 2).unwrap().data[9], pixel(2, 9));
    // Another file with the same path is another file: nothing held is given for it.
    let other = FileId { version: 1, ..file.clone() };
    assert_eq!(disk.image(&other, &key, 0).unwrap().data[9], pixel(0, 9));
    // A file told about is taken as told, and isn't opened.
    let mut told = OnDisk::new();
    let made = FileId { key: 8, path: dir.join("not there.emd"), version: 3 };
    let info = ImageInfo { w: 4, h: 2, channels: vec!["DF".into(), "DF".into()], ..Default::default() };
    told.tell_like(&made, &keys_for(&info.channels, 1), &info, 1);
    told.hold(&made, "DF 2", 0, &Plane::new(4, 2, vec![1.0; 8]));
    assert_eq!(told.outputs(&made).iter().map(|o| o.0.key.as_str()).collect::<Vec<_>>(), ["DF", "DF 2"]);
    assert_eq!(told.image(&made, "DF 2", 0).unwrap().data.to_vec(), vec![1.0; 8]);
    assert!(told.image(&made, "DF", 0).is_err(), "not held, and not on disk");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_mix_of_a_channel_of_each_of_two_files_names_the_file_box_that_is_gone() {
    use super::super::{Asked, Engine, Graph, InRef, Mix, Node, OutRef, Picture, Request, What};
    use crate::filters::Value;
    let dir = std::env::temp_dir().join(format!("stem_two_files_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b) = (dir.join("a.tif"), dir.join("b.tif"));
    tiff_pages(&a, 16, 1);
    tiff_pages(&b, 16, 1);
    let (fa, fb) = (FileId { key: 1, path: a.clone(), version: 0 }, FileId { key: 2, path: b.clone(), version: 0 });
    let (na, nb) = (Node::new(What::File(super::super::FileSpec::Fixed(fa.clone())), Vec::new()), Node::new(What::File(super::super::FileSpec::Fixed(fb.clone())), Vec::new()));
    let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(1)]);
    let (ida, idb, idm) = (na.id, nb.id, mix.id);
    let mut g = Graph::default();
    g.add(na);
    g.add(nb);
    g.add(mix);
    let (ka, kb) = (OnDisk::new().outputs(&fa)[0].0.key.clone(), OnDisk::new().outputs(&fb)[0].0.key.clone());
    for (id, k) in [(ida, &ka), (idb, &kb)] {
        g.connect(OutRef::new(id, k), DataKind::Image, InRef { node: idm, input: Mix::IN }).unwrap();
    }
    let g = Arc::new(g);
    let ask = |files: OnDisk| Request { graph: g.clone(), files: Arc::new(files), following: None, pictures: vec![Picture { asks: vec![Asked::Output(OutRef::new(idm, Mix::RESULT))], frame: 0, on_screen: None }], settled: true };
    let wait = |e: &Engine| {
        let t = std::time::Instant::now();
        loop {
            if let Some(r) = e.poll().filter(|r| r.shown.len() == 1 && r.shown[0].full) {
                return r;
            }
            assert!(t.elapsed() < std::time::Duration::from_secs(60), "gave up waiting");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let e = Engine::new(1 << 28, Box::new(|| {}));
    e.submit(ask(OnDisk::new()));
    assert!(wait(&e).shown[0].data.is_ok(), "both files are read");
    // The second file gone: it is told as having no outputs, and the Mix names its box.
    std::fs::remove_file(&b).unwrap();
    let mut told = OnDisk::new();
    told.tell(&fa, OnDisk::new().outputs(&fa));
    told.tell(&fb, Vec::new());
    assert!(told.outputs(&fb).is_empty());
    let e = Engine::new(1 << 28, Box::new(|| {}));
    e.submit(ask(told));
    let r = wait(&e);
    assert_eq!(r.shown[0].data.as_ref().err(), Some(&super::super::Absent::NoInput { because: idb }));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_scan_told_after_the_channels_takes_the_place_of_its_rough_picture() {
    let file = FileId { key: 3, path: "not there.mib".into(), version: 0 };
    let info = ImageInfo { w: 4, h: 2, ..Default::default() };
    let scan = (OutputDef { key: SCAN_KEY.into(), name: SCAN_KEY.into(), kind: DataKind::FourD }, Shape::Unknown(DataKind::FourD));
    let mut disk = OnDisk::new();
    disk.tell_like(&file, &[SCAN_KEY.to_string(), "HAADF".to_string()], &info, 1);
    disk.tell_also(&file, std::slice::from_ref(&scan));
    let kinds: Vec<(String, DataKind)> = disk.outputs(&file).into_iter().map(|o| (o.0.key, o.0.kind)).collect();
    assert_eq!(kinds, [(SCAN_KEY.to_string(), DataKind::FourD), ("HAADF".to_string(), DataKind::Image)]);
    // Told again, nothing is added.
    disk.tell_also(&file, &[scan]);
    assert_eq!(disk.outputs(&file).len(), 2);
}
