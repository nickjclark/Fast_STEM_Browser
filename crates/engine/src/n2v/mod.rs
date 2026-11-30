//! Noise2Void: training a denoising network on the image itself. The training and denoising are
//! done by a separate program, `n2v_train`, which uses libtorch; this module starts it and talks
//! to it (`client`), holds the settings and presets, and the filter that applies a model
//! (`filter`). The messages are described in `crates/n2v_train/README.md` ("Messages").

pub mod addon;
pub mod client;
pub mod filter;
pub mod queue;
pub mod stand_in;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Every setting of a training run, as the trainer takes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub depth: u32,
    pub first_channels: u32,
    pub first_kernel: u32,
    pub spacing: u32,
    pub jitter: u32,
    pub void: u32,
    /// Pixels masked along the scan line around each blind pixel: 1 is plain Noise2Void.
    pub struct_length: u32,
    /// The most steps a run takes; the learning rate falls to `lr_final` over them.
    pub steps: u32,
    pub batch: u32,
    pub crop: u32,
    pub lr: f64,
    pub lr_final: f64,
    pub flips: bool,
    /// Share of each frame's rows, at the bottom, kept back for the held-out loss.
    pub holdout: f64,
    pub eval_every: u32,
    pub seed: u64,
    pub deco: bool,
    pub base_nm: f64,
    pub target_nm: f64,
    pub learn_widths: bool,
    pub widths_lr: f64,
    /// "denoised" (with DecoNoising: blurred back) or "deconvolved".
    pub output: String,
    pub average_flips: bool,
    pub update_seconds: f64,
}

impl Default for Settings {
    /// n2v_stem's Noise2Void preset.
    fn default() -> Self {
        Settings {
            depth: 3,
            first_channels: 32,
            first_kernel: 5,
            spacing: 24,
            jitter: 8,
            void: 16,
            struct_length: 1,
            steps: 1000,
            batch: 16,
            crop: 256,
            lr: 1e-4,
            lr_final: 0.0,
            flips: true,
            holdout: 0.1,
            eval_every: 100,
            seed: 0,
            deco: false,
            base_nm: 0.08,
            target_nm: 0.025,
            learn_widths: true,
            widths_lr: 0.01,
            output: "denoised".into(),
            average_flips: false,
            update_seconds: 1.0,
        }
    }
}

impl Settings {
    /// The settings that make up a preset: all but how results are shown and how often.
    fn training_part(&self) -> Settings {
        Settings { output: String::new(), average_flips: false, update_seconds: 0.0, ..self.clone() }
    }
    /// Why these settings can't run on an image with this pixel size, if they can't.
    pub fn problem(&self, nm: Option<f64>, w: usize, h: usize) -> Option<String> {
        if self.deco && nm.is_none() {
            return Some("DecoNoising needs a pixel size".into());
        }
        if self.deco && self.base_nm <= self.target_nm {
            return Some("DecoNoising: the base width must be larger than the target".into());
        }
        if self.deco && !(self.target_nm > 0.0) {
            return Some("DecoNoising: the target width must be above 0".into());
        }
        let crop = self.crop as usize;
        let mult = 1usize << self.depth;
        // A crop holds at least one blind pixel with its margin, as the trainer checks.
        let blind = 2 * (self.spacing + self.jitter) as usize + 1;
        if crop < blind || crop % mult != 0 {
            return Some(format!("Crops must be a multiple of {mult} px and at least {} px", blind.div_ceil(mult) * mult));
        }
        // As the trainer (and n2v_stem): at least one held-out crop's height is kept back.
        let least = blind.div_ceil(mult) * mult;
        let held = if self.holdout > 0.0 { ((self.holdout * h as f64).round() as usize).max(least) } else { 0 };
        let rows = h.saturating_sub(held);
        if w < crop || rows < crop {
            return Some(format!("Image too small for {crop} px crops"));
        }
        if self.struct_length % 2 == 0 || self.struct_length >= self.void {
            return Some("Struct length must be odd and shorter than the void box".into());
        }
        None
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    pub settings: Settings,
}

/// The presets that come with the viewer.
pub fn builtin_presets() -> Vec<Preset> {
    let base = Settings::default();
    let s5 = Settings { struct_length: 5, ..base.clone() };
    let deco = Settings { deco: true, ..base.clone() };
    vec![
        Preset { name: "Quick".into(), settings: Settings { steps: 500, lr: 1e-3, ..base.clone() } },
        Preset { name: "Noise2Void".into(), settings: base.clone() },
        Preset { name: "structN2V 5".into(), settings: s5.clone() },
        Preset { name: "DecoNoising".into(), settings: deco },
        Preset { name: "structN2V 5 + DecoNoising".into(), settings: Settings { deco: true, ..s5 } },
    ]
}

/// The name of the preset these settings are, or None (Custom). How results are shown doesn't
/// count.
pub fn preset_of<'a>(s: &Settings, presets: &'a [Preset]) -> Option<&'a str> {
    let t = s.training_part();
    presets.iter().find(|p| p.settings.training_part() == t).map(|p| p.name.as_str())
}

/// Presets the user saved, from `path` (a JSON list). Missing file: none.
pub fn read_presets(path: &Path) -> Result<Vec<Preset>, String> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Write the user's presets to `path`, replacing the file.
pub fn write_presets(path: &Path, presets: &[Preset]) -> Result<(), String> {
    let s = serde_json::to_string_pretty(presets).map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
}

/// The header a model file carries (`__metadata__`, key `n2v`), from the file's bytes.
pub fn model_meta(bytes: &[u8]) -> Option<serde_json::Value> {
    let n = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?) as usize;
    let h: serde_json::Value = serde_json::from_slice(bytes.get(8..8usize.checked_add(n)?)?).ok()?;
    serde_json::from_str(h["__metadata__"]["n2v"].as_str()?).ok()
}

/// Where the trainer is: the program, and the folder of libtorch's libraries to put on its PATH.
#[derive(Clone, Debug)]
pub struct Trainer {
    pub program: PathBuf,
    pub libs: Option<PathBuf>,
}

const PROGRAM: &str = if cfg!(windows) { "n2v_train.exe" } else { "n2v_train" };
const MARKER: &str = if cfg!(windows) { "torch_cpu.dll" } else if cfg!(target_os = "macos") { "libtorch_cpu.dylib" } else { "libtorch_cpu.so" };

/// The trainer, which comes with the viewer, and libtorch's libraries: the installed add-on
/// (`addon`), or for development a `libtorch` folder beside the trainer (its `lib` folder up to
/// three levels down). `STEM_N2V_TRAINER` names another trainer, for development.
pub fn find_trainer() -> Result<Trainer, String> {
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).ok_or("Can't tell where the viewer is")?;
    let program = std::env::var_os("STEM_N2V_TRAINER").map(PathBuf::from).unwrap_or_else(|| dir.join(PROGRAM));
    if !program.is_file() {
        return Err(format!("The Noise2Void trainer ({PROGRAM}) is missing from the viewer's folder"));
    }
    let near = program.parent().map(Path::to_path_buf).unwrap_or(dir);
    let libs = addon::installed().map(|a| a.lib()).or_else(|| find_libs(&near.join("libtorch"), 4));
    if libs.is_none() {
        return Err("Needs the Noise2Void add-on".into());
    }
    Ok(Trainer { libs, program })
}

/// libtorch's libraries can be found: the add-on is installed, or a development copy is there.
pub fn ready() -> bool {
    find_trainer().is_ok()
}

/// A development copy of libtorch's libraries under `dir`: the folder holding them, up to `depth`
/// levels down. With several copies (NVIDIA and processor-only), the NVIDIA one.
fn find_libs(dir: &Path, depth: usize) -> Option<PathBuf> {
    let mut found = Vec::new();
    all_libs(dir, depth, &mut found);
    let cuda = if cfg!(windows) { "torch_cuda.dll" } else { "libtorch_cuda.so" };
    found.iter().find(|d| d.join(cuda).is_file()).or(found.first()).cloned()
}

fn all_libs(dir: &Path, depth: usize, found: &mut Vec<PathBuf>) {
    if dir.join(MARKER).is_file() {
        found.push(dir.to_path_buf());
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut subs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    subs.sort();
    for s in subs {
        all_libs(&s, depth - 1, found);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_recognised_and_display_settings_dont_count() {
        let p = builtin_presets();
        assert_eq!(p.len(), 5);
        let mut s = p[2].settings.clone();
        assert_eq!(preset_of(&s, &p), Some("structN2V 5"));
        s.output = "deconvolved".into();
        s.average_flips = true;
        assert_eq!(preset_of(&s, &p), Some("structN2V 5"));
        s.steps = 700;
        assert_eq!(preset_of(&s, &p), None);
        assert_eq!(preset_of(&p[0].settings, &p), Some("Quick"));
    }

    #[test]
    fn settings_round_trip_and_fill_missing_values() {
        let s = Settings { struct_length: 7, deco: true, ..Default::default() };
        let j = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<Settings>(&j).unwrap(), s);
        let partial: Settings = serde_json::from_str(r#"{"steps": 20}"#).unwrap();
        assert_eq!(partial, Settings { steps: 20, ..Default::default() });
    }

    #[test]
    fn problems_are_explained() {
        let s = Settings { deco: true, ..Default::default() };
        assert!(s.problem(None, 1024, 1024).unwrap().contains("pixel size"));
        assert!(s.problem(Some(0.02), 1024, 1024).is_none());
        assert!(Settings::default().problem(None, 200, 1024).unwrap().contains("small"));
        // 256 rows less the 72 held out is too few for 256 px crops; without holding out it fits.
        assert!(Settings::default().problem(None, 256, 256).is_some());
        assert!(Settings { holdout: 0.0, ..Default::default() }.problem(None, 256, 256).is_none());
        assert!(Settings::default().problem(None, 328, 328).is_none());
        assert!(Settings { struct_length: 4, ..Default::default() }.problem(None, 512, 512).is_some());
    }

}
