//! The shading rate image and the sixteen palettes selected by viewport or shader output.
use crate::{
    entries::Entry,
    executor::Executor,
    image_table::{Backing, Rebacking},
    record::{Charge, Command, Dispatch, Length, Recorded, Run},
    texture::{self, Registration, View},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::graphics::ImageView;
use std::sync::Arc;

const BIND: &str = "nvnCommandBufferBindShadingRateImage";
const FULL_RATE: u64 = 0x5555_5555_5555_5555;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        BIND,
        Entry::Record(&Recorded {
            charge: Charge::Texture {
                bound: 40,
                unbound: 28,
            },
            ..Recorded::with(
                &[
                    (1, Length::Texture),
                    (2, Length::Fixed(texture::VIEW_SIZE as u32)),
                ],
                Run::Write(bind),
            )
            .taking(0, 0)
        }),
    ),
    (
        "nvnCommandBufferShadingRateImagePalette",
        Entry::Record(
            &Recorded {
                charge: Charge::Fixed(16),
                ..Recorded::with(
                    &[(3, Length::RatePalette)],
                    Run::State(Dispatch::Call(palette)),
                )
            }
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetShadingRatePaletteMode",
        Entry::Record(
            &Recorded {
                charge: Charge::Fixed(4),
                ..Recorded::plain(Run::State(Dispatch::Call(mode)))
            }
            .taking(1, 0),
        ),
    ),
];

pub(crate) struct ShadingRate {
    texture: Option<Registration>,
    source: Option<Arc<ImageView>>,
    palettes: [u64; 16],
    non_full_tables: u16,
    viewport_index: bool,
}
impl Default for ShadingRate {
    fn default() -> Self {
        Self {
            texture: None,
            source: None,
            palettes: [FULL_RATE; 16],
            non_full_tables: 0,
            viewport_index: false,
        }
    }
}
impl ShadingRate {
    pub(crate) fn restore(
        &self,
        recorder: &mut jinnxd_vulkan::driver::DriverRecorder,
        recorder_has_rates: &mut bool,
    ) {
        let has_rates = self.non_full_tables != 0;
        if has_rates || *recorder_has_rates {
            recorder.set_shading_rate(self.source.as_ref(), &self.palettes, self.viewport_index);
        }
        *recorder_has_rates = has_rates;
    }
    pub(crate) fn sampled_image(&self) -> Option<u32> {
        if self.non_full_tables == 0 || self.source.is_none() {
            return None;
        }
        self.texture.as_ref().map(|r| r.texture.image)
    }
    pub(crate) fn drop_released(&mut self, ids: &[u32]) -> bool {
        if self
            .texture
            .as_ref()
            .is_some_and(|binding| ids.binary_search(&binding.texture.image).is_ok())
        {
            self.texture = None;
            self.source = None;
            true
        } else {
            false
        }
    }
    pub(crate) fn resolve_again(
        &mut self,
        draws: &mut crate::draw::DrawState,
    ) -> Result<bool, HostDriverError> {
        let (Some(binding), Some(old)) = (&self.texture, &self.source) else {
            return Ok(false);
        };
        let view = draws.attachment_view(&binding.texture, &binding.view, BIND)?;
        if Arc::ptr_eq(old, &view) {
            return Ok(false);
        }
        self.source = Some(view);
        Ok(true)
    }
    pub(crate) fn remap(
        &mut self,
        change: &Rebacking,
        draws: &mut crate::draw::DrawState,
    ) -> Result<bool, HostDriverError> {
        let Some(binding) = &self.texture else {
            return Ok(false);
        };
        if change.backing == Backing::Paged
            || draws.images.listed_surface(binding.texture.image) != Some(change.id)
        {
            return Ok(false);
        }
        self.source = match change.backing {
            Backing::Storage(_) => {
                Some(draws.attachment_view(&binding.texture, &binding.view, BIND)?)
            }
            _ => None,
        };
        Ok(true)
    }
}

fn bind(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let (texture, view) = data.split_at(texture::RECORD_SIZE);
    let texture = texture::read_record(texture.try_into().unwrap());
    let view = View::from_bytes(view.try_into().unwrap());
    let binding = texture.map(|texture| Registration { texture, view });
    let source = binding
        .as_ref()
        .map(|binding| {
            executor
                .draws
                .attachment_view(&binding.texture, &binding.view, BIND)
        })
        .transpose()?;
    executor.shading_rate.texture = binding;
    executor.shading_rate.source = source;
    executor.restore_shading_rate();
    Ok(())
}
fn palette(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let index = command.argument(0) as usize & 15;
    let mut table = FULL_RATE;
    for (slot, word) in data.chunks_exact(4).enumerate() {
        let code = u32::from_le_bytes(word.try_into().unwrap()) & 15;
        let shift = slot * 4;
        table = (table & !(15 << shift)) | (u64::from(code) << shift);
    }
    if executor.shading_rate.palettes[index] != table {
        executor.shading_rate.palettes[index] = table;
        let bit = 1 << index;
        executor.shading_rate.non_full_tables &= !bit;
        if table != FULL_RATE {
            executor.shading_rate.non_full_tables |= bit;
        }
        executor.restore_shading_rate();
    }
    Ok(())
}
fn mode(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let viewport = command.argument(0) as u32 == 1;
    if executor.shading_rate.viewport_index != viewport {
        executor.shading_rate.viewport_index = viewport;
        executor.restore_shading_rate();
    }
    Ok(())
}
