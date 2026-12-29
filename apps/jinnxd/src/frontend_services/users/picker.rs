//! The one open avatar picker: whose avatar it chooses and what is chosen in
//! each source.
use super::{
    READ_FAILED, SAVE_FAILED,
    avatars::{self, Rgba, SIZE},
    firmware::SwitchAvatar,
    generated::{self, Generated},
};
use jinnxd_host::frontend::services::{AvatarSource, AvatarView, PickerFor, PickerOperation};
use std::{path::Path, sync::Arc};

/// The background colours, 0xRRGGBB.
pub(super) const BACKGROUNDS: [u32; 9] = [
    0xF0B44C, 0xEF7A6A, 0xE8463A, 0xB39DDB, 0x7CC4F5, 0x3A8BE8, 0x8FD19E, 0xF3F2E9, 0x4A5146,
];

pub(super) struct Picker {
    /// The request that opened it.
    pub(super) id: u64,
    pub(super) target: PickerFor,
    source: AvatarSource,
    switch: Option<usize>,
    style: usize,
    background: usize,
    seed: String,
    /// One SVG per style for the seed and background.
    svgs: Vec<Arc<str>>,
    /// The chosen image file as the JPEG it saves, and its file name.
    file: Option<(Arc<[u8]>, String)>,
}
impl Picker {
    /// Starts on the Switch avatars when the firmware has them, else on
    /// Generated, with a new seed.
    pub(super) fn new(id: u64, target: PickerFor, switch: bool, generated: &mut Generated) -> Self {
        let seed = generated::new_seed();
        Self {
            id,
            target,
            source: if switch {
                AvatarSource::Switch
            } else {
                AvatarSource::Generated
            },
            switch: None,
            style: 0,
            background: 0,
            svgs: generated.all(&seed, BACKGROUNDS[0]),
            seed,
            file: None,
        }
    }
    pub(super) fn view(&self, name: String, switch: &[SwitchAvatar]) -> AvatarView {
        let chosen = self.switch.filter(|&index| index < switch.len());
        AvatarView {
            picker: self.id,
            name,
            source: self.source,
            switch: switch.iter().map(|avatar| avatar.tga.clone()).collect(),
            switch_chosen: chosen,
            styles: generated::names(),
            style_svgs: self.svgs.clone(),
            style: self.style,
            picture: match self.source {
                AvatarSource::Switch => chosen.map(|index| switch[index].tga.clone()),
                AvatarSource::ImageFile => self.file.as_ref().map(|(jpeg, _)| jpeg.clone()),
                AvatarSource::Generated => None,
            },
            file_name: self
                .file
                .as_ref()
                .map(|(_, name)| name.clone())
                .unwrap_or_default(),
            backgrounds: &BACKGROUNDS,
            background: self.background,
        }
    }
    /// Applies `operation`; an index out of range changes nothing.
    pub(super) fn apply(
        &mut self,
        operation: PickerOperation,
        switch: usize,
        generated: &mut Generated,
    ) -> Result<(), String> {
        match operation {
            PickerOperation::Source(source) => self.source = source,
            PickerOperation::PickSwitch(index) if index < switch => {
                self.switch = Some(index);
                self.source = AvatarSource::Switch;
            }
            PickerOperation::Style(index) if index < generated::COUNT => {
                self.style = index;
                self.source = AvatarSource::Generated;
            }
            PickerOperation::Shuffle => {
                self.seed = generated::new_seed();
                self.source = AvatarSource::Generated;
                self.svgs = generated.all(&self.seed, BACKGROUNDS[self.background]);
            }
            PickerOperation::Background(index) if index < BACKGROUNDS.len() => {
                self.background = index;
                self.svgs = generated.all(&self.seed, BACKGROUNDS[index]);
            }
            PickerOperation::PickFile(path) => {
                let jpeg = avatars::from_file(&path).map_err(|error| {
                    log::error!(target: "Application", "Couldn't read the avatar image {}: {error}", path.display());
                    READ_FAILED.to_owned()
                })?;
                let name = path.file_name().map(Path::new).unwrap_or(&path);
                self.file = Some((jpeg.into(), name.to_string_lossy().into_owned()));
                self.source = AvatarSource::ImageFile;
            }
            PickerOperation::PickSwitch(_)
            | PickerOperation::Style(_)
            | PickerOperation::Background(_) => {}
        }
        Ok(())
    }
    /// The JPEG `source` saves; an error when nothing is chosen there.
    pub(super) fn picture(
        &self,
        source: AvatarSource,
        switch: &[SwitchAvatar],
        generated: &mut Generated,
    ) -> Result<Vec<u8>, String> {
        let background = BACKGROUNDS[self.background];
        let picture = match source {
            AvatarSource::Switch => {
                let avatar = self
                    .switch
                    .and_then(|index| switch.get(index))
                    .ok_or("no Switch avatar is chosen")?;
                let rgba = Rgba {
                    pixels: &avatar.rgba,
                    width: SIZE,
                    height: SIZE,
                };
                avatars::from_rgba(&rgba, background)
            }
            AvatarSource::Generated => generated
                .svg(self.style, &self.seed, background)
                .and_then(|svg| generated::picture(&svg, background)),
            AvatarSource::ImageFile => self
                .file
                .as_ref()
                .map(|(jpeg, _)| jpeg.to_vec())
                .ok_or_else(|| "no image file is chosen".to_owned()),
        };
        picture.map_err(|error| {
            log::error!(target: "Application", "Couldn't make the avatar: {error}");
            SAVE_FAILED.to_owned()
        })
    }
}
