//! DiceBear avatars, generated offline from the bundled style definitions:
//! the same style, seed and background always give the same SVG.
use super::avatars::{self, Rgba, SIZE};
use dicebear_core::{Avatar, Style};
use serde_json::json;
use std::sync::Arc;

/// The styles in picker order: the name the picker shows, the definition.
const STYLES: [(&str, &str); 7] = [
    (
        "Lorelei",
        include_str!("../../../../../assets/ui/avatars/lorelei.json"),
    ),
    (
        "Notionists",
        include_str!("../../../../../assets/ui/avatars/notionists.json"),
    ),
    (
        "Open Peeps",
        include_str!("../../../../../assets/ui/avatars/open-peeps.json"),
    ),
    (
        "Pixel Art",
        include_str!("../../../../../assets/ui/avatars/pixel-art.json"),
    ),
    (
        "Thumbs",
        include_str!("../../../../../assets/ui/avatars/thumbs.json"),
    ),
    (
        "Rings",
        include_str!("../../../../../assets/ui/avatars/rings.json"),
    ),
    (
        "Waves",
        include_str!("../../../../../assets/ui/avatars/waves.json"),
    ),
];

pub(super) fn names() -> Vec<&'static str> {
    STYLES.iter().map(|(name, _)| *name).collect()
}

pub(super) const COUNT: usize = STYLES.len();

/// The styles, each parsed once when first used.
#[derive(Default)]
pub(super) struct Generated {
    parsed: [Option<Style>; COUNT],
}
impl Generated {
    /// The avatar of `style` as a static SVG document.
    pub(super) fn svg(
        &mut self,
        style: usize,
        seed: &str,
        background: u32,
    ) -> Result<Arc<str>, String> {
        let parsed = match &mut self.parsed[style] {
            Some(parsed) => parsed,
            empty => empty.insert(Style::from_str(STYLES[style].1).map_err(|e| e.to_string())?),
        };
        let options = json!({
            "seed": seed,
            "backgroundColor": format!("{:06x}", background & 0xff_ffff),
            "animation": false,
        });
        let avatar = Avatar::new(parsed, options).map_err(|e| e.to_string())?;
        Ok(avatar.to_svg().into())
    }
    /// Every style with the same seed and background, in picker order. A
    /// style that fails shows its placeholder.
    pub(super) fn all(&mut self, seed: &str, background: u32) -> Vec<Arc<str>> {
        (0..COUNT)
            .map(|style| {
                self.svg(style, seed, background).unwrap_or_else(|error| {
                    log::error!(target: "Application", "Couldn't generate the {} avatar: {error}", STYLES[style].0);
                    Arc::from("")
                })
            })
            .collect()
    }
}

/// The avatar rasterised on its background as the 256 × 256 JPEG.
pub(super) fn picture(svg: &str, background: u32) -> Result<Vec<u8>, String> {
    let rgba = jinnxd_rmlui::rasterize_svg(svg, SIZE as u32).map_err(|e| e.to_string())?;
    let picture = Rgba {
        pixels: &rgba,
        width: SIZE,
        height: SIZE,
    };
    avatars::from_rgba(&picture, background)
}

/// A random seed: 8 bytes as 16 lower-case hex digits.
pub(super) fn new_seed() -> String {
    let mut bytes = [0; 8];
    if let Err(error) = getrandom::getrandom(&mut bytes) {
        log::error!(target: "Application", "Couldn't make a random avatar seed: {error}");
    }
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avatar_styles_are_repeatable_for_seed_and_background() {
        let mut generated = Generated::default();
        let first = generated.all("0123456789abcdef", 0xf0b44c);
        assert_eq!(first.len(), COUNT);
        assert!(
            first
                .iter()
                .all(|svg| svg.starts_with("<svg") && svg.contains("f0b44c"))
        );
        assert_eq!(generated.all("0123456789abcdef", 0xf0b44c), first);
        assert_ne!(generated.all("fedcba9876543210", 0xf0b44c), first);
        assert_eq!(new_seed().len(), 16);
    }
}
