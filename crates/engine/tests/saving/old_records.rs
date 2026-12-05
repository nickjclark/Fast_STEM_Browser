//! A list record (the filters of an older saved file) on a file with fewer channels than it needs.

use crate::list_engine;

use fsb_engine::filters::{ImageInfo, Plane, Registry};

#[test]
fn a_list_record_that_mixes_a_channel_the_file_lacks_is_refused() {
    let reg = Registry::builtin();
    let one = ImageInfo { w: 8, h: 8, channels: vec!["HAADF".into()], ..Default::default() };
    let text = serde_json::json!({"recipe_version": 2, "layers": [
        {"filter": "mix", "on": true, "settings": {"weights": {"weights": [0.25, 0.75]}}},
    ]});
    let layers = fsb_engine::export::layers_of_recipe(&fsb_save::Recipe::from_json(&text).unwrap(), &reg, &one).unwrap();
    let (_, failure) = list_engine::run_list(Plane::new(8, 8, vec![1.0; 64]), &one, &layers, true, true);
    let failure = failure.expect("refused");
    assert_eq!(failure.to_string(), "Channel mix: the file has no channel 2");
}
