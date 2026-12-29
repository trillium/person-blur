//! Every efficiency lever is a config value, so a variant is data rather than a code branch.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// wgpu compute shaders (Metal, Vulkan, DX12).
    Gpu,
    /// Portable Rust fallback, threaded with rayon.
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DebugView {
    Off,
    /// The blurred result with the person mask tinted over it.
    Overlay,
    /// The mask alone, white for person and black for background.
    Mask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kernel {
    Box,
    Gaussian,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlurScale {
    Full,
    Half,
    Quarter,
}

impl BlurScale {
    pub fn divisor(self) -> u32 {
        match self {
            BlurScale::Full => 1,
            BlurScale::Half => 2,
            BlurScale::Quarter => 4,
        }
    }
}

/// What runs the segmentation model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Runtime {
    /// The best runtime this build and machine have: Core ML on macOS builds with the `coreml`
    /// feature (on by default), tract everywhere else. If Core ML fails to load or to run, the
    /// model moves to tract with one message on stderr.
    Auto,
    /// tract, a pure-Rust ONNX runtime, on the CPU. Works everywhere.
    Tract,
    /// Apple's Core ML only, which can use the Neural Engine: an error if it is missing or
    /// fails, rather than a quiet move to tract. macOS only, in builds with the `coreml`
    /// feature.
    Coreml,
}

/// Which processors Core ML may use, as `MLComputeUnits`. Ignored by tract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeUnits {
    /// Core ML picks among the CPU, the GPU and the Neural Engine.
    All,
    /// The CPU and the Neural Engine, leaving the GPU to the blur.
    CpuAndNeuralEngine,
    CpuAndGpu,
    CpuOnly,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SegmentationConfig {
    /// Long side of the model input and of the mask, in pixels; the short side follows the
    /// frame's aspect ratio, rounded to a multiple of 16 because the model halves the input
    /// four times before its decoder adds the skip connections back.
    pub long_side: u32,
    /// Run the model on every Nth frame and reuse the smoothed mask in between.
    pub every_n_frames: u32,
    /// Weight of the newest model output when it is blended into the running mask each frame.
    /// 1.0 turns temporal smoothing off.
    pub temporal_alpha: f32,
    /// What runs the model: `auto` (the default), `tract` or `coreml`. Core ML runs only the
    /// size its model was converted for; every other size runs on tract.
    pub runtime: Runtime,
    /// Processors Core ML may use when it runs the model.
    pub compute_units: ComputeUnits,
}

impl Default for SegmentationConfig {
    fn default() -> Self {
        Self {
            long_side: 256,
            every_n_frames: 1,
            temporal_alpha: 0.6,
            runtime: Runtime::Auto,
            compute_units: ComputeUnits::CpuAndNeuralEngine,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BlurConfig {
    pub scale: BlurScale,
    pub kernel: Kernel,
    /// Taps on each side of the centre, in blur-resolution texels.
    pub radius: u32,
    /// Separable horizontal-then-vertical iterations. Two box passes approach a Gaussian.
    pub passes: u32,
    /// Sampling step on person pixels as a fraction of the background step, so the blur
    /// gathers from a narrower footprint where the subject is.
    pub person_step: f32,
}

impl Default for BlurConfig {
    fn default() -> Self {
        Self { scale: BlurScale::Half, kernel: Kernel::Gaussian, radius: 8, passes: 1, person_step: 0.25 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct EdgeConfig {
    pub softening: bool,
    /// Radius of the mask blur used for edge softening, in mask pixels.
    pub radius: u32,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        Self { softening: true, radius: 2 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Config {
    pub backend: Backend,
    pub debug: DebugView,
    /// The segmentation model; the repository keeps it in `assets/`.
    pub model_path: PathBuf,
    /// The same model converted for Core ML by `scripts/coreml/convert.py`, used when Core ML
    /// runs the model.
    pub coreml_model_path: PathBuf,
    pub segmentation: SegmentationConfig,
    pub blur: BlurConfig,
    pub edge: EdgeConfig,
    pub background: BackgroundConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: Backend::Gpu,
            debug: DebugView::Off,
            model_path: PathBuf::from("assets/selfie_segmentation_landscape.onnx"),
            coreml_model_path: PathBuf::from("assets/selfie_segmentation_landscape_256x144.mlpackage"),
            segmentation: SegmentationConfig::default(),
            blur: BlurConfig::default(),
            edge: EdgeConfig::default(),
            background: BackgroundConfig::default(),
        }
    }
}

/// What takes the background's place behind the person.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackgroundMode {
    /// The mask-aware blur of the frame's own background.
    Blur,
    /// A solid colour, `background.color`.
    Color,
    /// A still image, `background.image`, scaled to cover the frame and centred.
    Image,
    /// The person alone: the frame's colours with the person mask as alpha (straight, not
    /// premultiplied). Keep it in a PNG or in a video format that holds alpha.
    Transparent,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BackgroundConfig {
    pub mode: BackgroundMode,
    /// The colour of `mode = "color"`, as 8-bit `[r, g, b]`.
    pub color: [u8; 3],
    /// The picture of `mode = "image"`, any still image ffmpeg reads. A program can hand over
    /// the pixels instead with [`crate::Blur::set_background_image`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<PathBuf>,
}

impl Default for BackgroundConfig {
    fn default() -> Self {
        // A chroma-key green, so a colour background can also be keyed out downstream.
        Self { mode: BackgroundMode::Blur, color: [0, 177, 64], image: None }
    }
}

impl BackgroundConfig {
    /// The colour as floats in [0, 1].
    pub fn color_f32(&self) -> [f32; 3] {
        self.color.map(|c| c as f32 / 255.0)
    }
}

/// The largest blur radius the GPU kernel-weight buffer holds.
pub const MAX_RADIUS: u32 = 32;

impl Config {
    pub fn validate(&self) -> Result<()> {
        let s = &self.segmentation;
        if s.long_side < 32 || !s.long_side.is_multiple_of(16) {
            bail!("segmentation.long_side must be a multiple of 16 and at least 32, got {}", s.long_side);
        }
        if s.every_n_frames == 0 {
            bail!("segmentation.every_n_frames must be at least 1");
        }
        if !(s.temporal_alpha > 0.0 && s.temporal_alpha <= 1.0) {
            bail!("segmentation.temporal_alpha must be in (0, 1], got {}", s.temporal_alpha);
        }
        let b = &self.blur;
        if b.radius == 0 || b.radius > MAX_RADIUS {
            bail!("blur.radius must be in 1..={MAX_RADIUS}, got {}", b.radius);
        }
        if b.passes == 0 || b.passes > 4 {
            bail!("blur.passes must be in 1..=4, got {}", b.passes);
        }
        if !(b.person_step > 0.0 && b.person_step <= 1.0) {
            bail!("blur.person_step must be in (0, 1], got {}", b.person_step);
        }
        if self.edge.radius > MAX_RADIUS {
            bail!("edge.radius must be at most {MAX_RADIUS}, got {}", self.edge.radius);
        }
        Ok(())
    }

    pub fn from_toml(text: &str) -> Result<Config> {
        let config: Config = toml::from_str(text).context("parsing config")?;
        config.validate()?;
        Ok(config)
    }
}

/// A named variant: the base table with one lever overridden.
#[derive(Clone, Debug)]
pub struct Variant {
    pub name: String,
    pub note: String,
    pub config: Config,
}

/// Reads a variants file: a `[base]` table and `[[variant]]` entries whose other keys
/// override the base, for example `blur.scale = "quarter"`.
pub fn load_variants(path: &Path) -> Result<Vec<Variant>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    parse_variants(&text)
}

pub fn parse_variants(text: &str) -> Result<Vec<Variant>> {
    let doc: toml::Table = toml::from_str(text).context("parsing variants")?;
    let base = doc.get("base").and_then(|v| v.as_table()).cloned().unwrap_or_default();
    let Some(list) = doc.get("variant").and_then(|v| v.as_array()) else {
        bail!("variants file has no [[variant]] entries");
    };
    let mut out = Vec::new();
    for entry in list {
        let mut table = entry.as_table().cloned().context("[[variant]] must be a table")?;
        let name = table
            .remove("name")
            .and_then(|v| v.as_str().map(str::to_owned))
            .context("every [[variant]] needs a name")?;
        let note = table.remove("note").and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default();
        let mut merged = base.clone();
        merge(&mut merged, table);
        let config: Config = toml::Value::Table(merged)
            .try_into()
            .with_context(|| format!("variant {name}"))?;
        config.validate().with_context(|| format!("variant {name}"))?;
        out.push(Variant { name, note, config });
    }
    Ok(out)
}

fn merge(into: &mut toml::Table, from: toml::Table) {
    for (key, value) in from {
        match (into.get_mut(&key), value) {
            (Some(toml::Value::Table(dst)), toml::Value::Table(src)) => merge(dst, src),
            (_, value) => {
                into.insert(key, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Leaf values of a config as dotted paths, for comparing two configs field by field.
    fn leaves(config: &Config) -> Vec<(String, toml::Value)> {
        fn walk(prefix: &str, value: &toml::Value, out: &mut Vec<(String, toml::Value)>) {
            match value {
                toml::Value::Table(t) => {
                    for (k, v) in t {
                        let path = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                        walk(&path, v, out);
                    }
                }
                v => out.push((prefix.to_owned(), v.clone())),
            }
        }
        let mut out = Vec::new();
        walk("", &toml::Value::try_from(config).unwrap(), &mut out);
        out
    }

    #[test]
    fn each_shipped_variant_changes_exactly_one_lever() {
        // Source: the build request, "configuration for these levers is data, not code
        // branches, so a variant is a config value", one change per variant.
        let variants = load_variants(&Path::new(env!("CARGO_MANIFEST_DIR")).join("variants.toml")).unwrap();
        let base = &variants.iter().find(|v| v.name == "baseline").expect("a baseline variant").config;
        let base_leaves = leaves(base);
        for v in variants.iter().filter(|v| v.name != "baseline") {
            let changed: Vec<String> = leaves(&v.config)
                .into_iter()
                .zip(&base_leaves)
                .filter(|(a, b)| a.1 != b.1)
                .map(|(a, _)| a.0)
                .collect();
            assert_eq!(changed.len(), 1, "variant {} changes {changed:?}", v.name);
        }
        let quarter = variants.iter().find(|v| v.name == "blur-quarter").unwrap();
        assert_eq!(quarter.config.blur.scale, BlurScale::Quarter);
        assert_eq!(quarter.config.segmentation, base.segmentation);
    }

    #[test]
    fn invalid_lever_values_are_refused() {
        let bad = "[segmentation]\nlong_side = 100\n";
        assert!(Config::from_toml(bad).unwrap_err().to_string().contains("multiple of 16"));
        let bad = "[blur]\nradius = 64\n";
        assert!(Config::from_toml(bad).is_err());
        let bad = "[blur]\nscale = \"eighth\"\n";
        assert!(Config::from_toml(bad).is_err());
        assert_eq!(Config::from_toml("").unwrap(), Config::default());
    }

    #[test]
    fn background_modes_read_from_a_config_file() {
        assert_eq!(Config::default().background.mode, BackgroundMode::Blur);
        let c = Config::from_toml("[background]\nmode = \"color\"\ncolor = [10, 20, 30]\n").unwrap();
        assert_eq!((c.background.mode, c.background.color), (BackgroundMode::Color, [10, 20, 30]));
        assert_eq!(c.background.color_f32(), [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0]);
        let c = Config::from_toml("[background]\nmode = \"image\"\nimage = \"office.jpg\"\n").unwrap();
        assert_eq!(c.background.image, Some(PathBuf::from("office.jpg")));
        assert_eq!(Config::from_toml("background.mode = \"transparent\"\n").unwrap().background.mode, BackgroundMode::Transparent);
        assert!(Config::from_toml("[background]\nmode = \"green\"\n").is_err());
        assert!(Config::from_toml("[background]\ncolor = [300, 0, 0]\n").is_err());
        // A config written back out reads the same.
        let text = toml::to_string(&c).unwrap();
        assert_eq!(Config::from_toml(&text).unwrap(), c);
    }
}
