//! Program replacements (`jinnxd_mods::ProgramReplacements`): the rules of the game's enabled mods
//! name program stages by stage hash, the SHA-256 of a stage's code and constant data. A dispatch
//! of a named compute stage is not executed, or is replaced by an image operation into the image
//! its rule's output handle names, from the texture its input handle names: an FSR 1 upscale into
//! a larger output, otherwise a filtered copy into the output's full extent, which converts
//! between linear light and its square roots where the rule's encodings differ. A rule that
//! cannot run as written leaves the dispatch to run as issued, with one warning for the program;
//! after a conversion the device or the views' formats refuse, the program's later dispatches run
//! as issued without trying the rule again. A `shader` rule, for a stage of any kind, replaces the
//! stage's code where its program is created (`jinnxd_vulkan::compute::StageReplacements`), so
//! its dispatches and draws run as issued here.
//!
//! Each compute stage is looked up at its first dispatch, and logged then at `debug` with its
//! hash, local size, whether it has matrix multiply-adds, where its declared images and textures
//! read their handles, which is what a rule names, and the size of the texture each handle names
//! at that dispatch.
use super::{
    COMPUTE, Dispatch, DrawState, Outcome, pool_arrays::pool_reads, programs,
    programs::FoundProgram, resources::StageSlots,
};
use crate::{
    images::Access,
    texture::{Texture, View},
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_mods::{DispatchReplacement, Encoding, Handle, Replacement, RuleImages};
use jinnxd_shader::{
    HandleWord, HashText, PoolTextureHandle, Stage, StageHash, TextureDescriptor,
    spirv::ShaderMetadata,
};
use jinnxd_vulkan::{
    driver::{LightEncoding, rect_corners},
    graphics::ImageView,
};
use smallvec::SmallVec;
use std::{fmt, fmt::Write, sync::Arc};

/// A compute program's rule, looked up at its first dispatch.
pub(super) struct ProgramRule {
    rule: Option<DispatchReplacement>,
    /// The program's stage hash, when the lookup computed it.
    hash: Option<StageHash>,
    /// The device or the formats of the views refused the rule's conversion; later dispatches run
    /// as issued.
    refused: bool,
    /// A warning named the program.
    warned: bool,
}

/// Why a dispatch with a rule runs as issued.
#[derive(Clone, Copy)]
enum Kept {
    UnnamedOutput,
    UnnamedInput,
    SameImage,
    ConversionUnavailable,
}
impl fmt::Display for Kept {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::UnnamedOutput => "its output handle names no registered 2D texture",
            Self::UnnamedInput => "its input handle names no registered 2D texture",
            Self::SameImage => "its input and output handles name the same image",
            Self::ConversionUnavailable => {
                "its encodings differ, and the device or the views cannot convert between them"
            }
        })
    }
}

/// Which image operation a rule asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    Copy,
    Upscale,
}

/// A registered texture with its single-level view and that level's width and height.
type Named = (Texture, View, [u32; 2]);

impl DrawState {
    /// Whether the bound compute program's rule, as an earlier dispatch looked it up, skips its
    /// dispatches.
    pub(super) fn skips_dispatch(&mut self) -> bool {
        self.compute_program_rule()
            .is_some_and(|found| matches!(found.rule, Some(DispatchReplacement::Skip)))
    }

    /// Runs, skips or replaces a dispatch of `program` as its rule says.
    pub(super) fn dispatch_replaced(
        &mut self,
        program: &FoundProgram,
        dispatch: Dispatch,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Outcome, HostDriverError> {
        let replaced = match self.compute_rule(program) {
            None => return self.dispatch_program(program, dispatch, entry, context),
            Some(DispatchReplacement::Skip) => return Ok(Outcome::Recorded),
            Some(DispatchReplacement::Copy(rule)) => self.replace(rule, Operation::Copy, entry)?,
            Some(DispatchReplacement::Upscale(rule)) => {
                self.replace(rule, Operation::Upscale, entry)?
            }
        };
        match replaced {
            Ok(outcome) => Ok(outcome),
            Err(kept) => {
                if let (Kept::ConversionUnavailable, Some(found)) =
                    (kept, self.compute_program_rule())
                {
                    found.refused = true;
                }
                self.warn_kept(kept, entry);
                self.dispatch_program(program, dispatch, entry, context)
            }
        }
    }

    /// The dispatch rule of the bound compute program, `program`, looked up at its first
    /// dispatch; none once the device or the views refused its conversion.
    fn compute_rule(&mut self, program: &FoundProgram) -> Option<DispatchReplacement> {
        if let Some(found) = self.compute_program_rule() {
            return found.rule.filter(|_| !found.refused);
        }
        let logged = log::log_enabled!(target: "Nvn", log::Level::Debug);
        let hash =
            (logged || !self.program_replacements.is_empty()).then(|| self.compute_stage_hash());
        if let Some(hash) = &hash
            && logged
        {
            self.log_compute_stage(program, hash);
        }
        let rule = hash
            .as_ref()
            .and_then(|hash| match self.program_replacements.find(hash)? {
                Replacement::Dispatch(rule) => Some(*rule),
                Replacement::Shader(_) => None,
            });
        self.set_compute_program_rule(ProgramRule {
            rule,
            hash,
            refused: false,
            warned: false,
        });
        rule
    }

    /// Logs the bound compute program, `program`, with stage hash `hash` for mod authors.
    #[cold]
    fn log_compute_stage(&self, program: &FoundProgram, hash: &StageHash) {
        let (Some(shader), Some(metadata)) = (
            self.queue.programs.shaders[COMPUTE],
            program.linked.guest_metadata(Stage::Compute),
        ) else {
            return;
        };
        let matrix = self
            .family
            .control
            .isa()
            .has_matrix_multiply_add(self.compute_code(metadata.source_code_bytes));
        let mut slots = StageSlots::new(COMPUTE, &shader);
        log::debug!(
            target: "Nvn",
            "Compute stage {}: local size {:?}, {}, images [{}], textures [{}]",
            HashText(hash),
            shader.local_size,
            if matrix {
                "matrix multiply-adds"
            } else {
                "no matrix multiply-adds"
            },
            self.handle_list(&mut slots, metadata, &metadata.images, true),
            self.handle_list(&mut slots, metadata, &metadata.textures, false),
        );
    }

    /// The handle places of `descriptors` as `bank:offset`, each written image marked when
    /// `images`, with the width, height and view format of the texture the handle names now.
    fn handle_list(
        &self,
        slots: &mut StageSlots<'_>,
        metadata: &ShaderMetadata,
        descriptors: &[TextureDescriptor],
        images: bool,
    ) -> String {
        let mut list = String::new();
        for descriptor in descriptors {
            let written = images && (descriptor.usage.image_store || descriptor.usage.image_atomic);
            for handle in self.handle_places(metadata, descriptor) {
                if !list.is_empty() {
                    list.push_str(", ");
                }
                write!(list, "{}:{:#x}", handle.bank, handle.offset).expect("String formatting");
                if written {
                    list.push_str(" written");
                }
                if let Ok(Some((texture, view, [width, height]))) = self.named(slots, handle) {
                    let format = crate::formats::renderer(view.format_of(&texture));
                    write!(list, " {width}x{height} {format:?}").expect("String formatting");
                }
            }
        }
        list
    }

    /// Where `descriptor` of `metadata` reads its handles: the texture word of a bound handle,
    /// the constant word of a pool-indexed one; none for a handle the program computes or combines
    /// from two words, either of which can be the sampler's.
    fn handle_places(
        &self,
        metadata: &ShaderMetadata,
        descriptor: &TextureDescriptor,
    ) -> SmallVec<[Handle; 1]> {
        let handle = |bank: u16, word: u32| {
            Some(Handle {
                bank: u8::try_from(bank).ok()?,
                offset: word.checked_mul(4)?,
            })
        };
        if programs::pool_indexed(descriptor.key) {
            return pool_reads(metadata, descriptor)
                .unwrap_or_default()
                .iter()
                .filter_map(|source| match *source {
                    PoolTextureHandle::Word(HandleWord { slot, word }) => {
                        handle(u16::from(slot), word)
                    }
                    PoolTextureHandle::Immediate(_) | PoolTextureHandle::Combined(_) => None,
                })
                .collect();
        }
        // A bound handle's resolution reads its texture word first; only that place is kept.
        let mut place = None;
        let resolved =
            crate::stage_queries::texture_ids(descriptor.key, self.family.handles, |slot, word| {
                place.get_or_insert((slot, word));
                Ok(0)
            });
        if resolved.is_err() {
            return SmallVec::new();
        }
        place
            .and_then(|(bank, word)| handle(bank, word))
            .into_iter()
            .collect()
    }

    /// Records the image operation of `rule` that replaces a dispatch of the bound compute
    /// program; what keeps the dispatch when the handles do not name two images or the
    /// encodings cannot be converted.
    fn replace(
        &mut self,
        rule: RuleImages,
        operation: Operation,
        entry: &'static str,
    ) -> Result<Result<Outcome, Kept>, HostDriverError> {
        let shader = self.queue.programs.shaders[COMPUTE].expect("a dispatch has a compute stage");
        let mut slots = StageSlots::new(COMPUTE, &shader);
        let Some((output_texture, output_view, output_extent)) =
            self.named(&mut slots, rule.output)?
        else {
            return Ok(Err(Kept::UnnamedOutput));
        };
        let Some((input_texture, input_view, input_extent)) = self.named(&mut slots, rule.input)?
        else {
            return Ok(Err(Kept::UnnamedInput));
        };
        if input_texture.image == output_texture.image {
            return Ok(Err(Kept::SameImage));
        }
        let corners = |[width, height]: [u32; 2]| {
            rect_corners([0, 0, width, height])
                .ok_or_else(|| unsupported(entry, "a replaced image past the coordinate range"))
        };
        let regions = (corners(input_extent)?, corners(output_extent)?);
        let input = self.image_view(&input_texture, &input_view, Access::Read, entry)?;
        self.admit_resolve(&input, output_texture.image)?;
        let output_rect = [0, 0, output_extent[0], output_extent[1]];
        let output = self.image_region_view(
            &output_texture,
            &output_view,
            Access::Written,
            (Some(output_rect), None),
            entry,
        )?;
        if self.images.widened() {
            return Ok(Ok(Outcome::Widened));
        }
        let encodings = [
            light_encoding(rule.input_encoding, &input),
            light_encoding(rule.output_encoding, &output),
        ];
        let larger = output_extent != input_extent
            && output_extent[0] >= input_extent[0]
            && output_extent[1] >= input_extent[1];
        let upscaled = operation == Operation::Upscale
            && larger
            && self.recorder().upscale((&input, &output), encodings);
        if !upscaled {
            if encodings[0] == encodings[1] {
                self.copy_filtered(&input, &output, regions)?;
            } else if !self.recorder().copy_converted((&input, &output), encodings) {
                return Ok(Err(Kept::ConversionUnavailable));
            }
        }
        self.discard_unmapped_copy(output_texture.image, &output, (output_rect, None))?;
        Ok(Ok(Outcome::Recorded))
    }

    /// The registered texture whose handle the bound compute program reads at `handle`, with its
    /// view narrowed to a single level.
    fn named(
        &self,
        slots: &mut StageSlots<'_>,
        handle: Handle,
    ) -> Result<Option<Named>, HostDriverError> {
        let source = PoolTextureHandle::Word(HandleWord {
            slot: handle.bank,
            word: handle.offset / 4,
        });
        let Some(handle) = self.pool_handle(slots, source)? else {
            return Ok(None);
        };
        let Some((texture, view)) = self.registered(handle & self.family.encoding.texture_id_mask)
        else {
            return Ok(None);
        };
        Ok(view
            .single_level(&texture)
            .map(|(view, extent)| (texture, view, extent)))
    }

    /// Warns once for the bound compute program that its dispatches run as issued, and why.
    #[cold]
    fn warn_kept(&mut self, kept: Kept, entry: &'static str) {
        let Some(found) = self.compute_program_rule() else {
            return;
        };
        if std::mem::replace(&mut found.warned, true) {
            return;
        }
        if let Some(hash) = &found.hash {
            log::warn!(target: "Nvn", "{entry}: compute stage {} runs as issued: {kept}", HashText(hash));
        }
    }
}

/// How `view`'s values encode light under the rule's `encoding`.
fn light_encoding(encoding: Encoding, view: &Arc<ImageView>) -> LightEncoding {
    match encoding {
        Encoding::SquareRootLinear | Encoding::Perceptual => LightEncoding::SquareRoots,
        Encoding::Linear => LightEncoding::LinearLight,
        Encoding::Format => LightEncoding::of(view),
    }
}
