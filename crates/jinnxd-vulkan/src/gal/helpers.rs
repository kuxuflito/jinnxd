use crate::{
    compute::ComputeCompiler,
    graphics::{
        HelperSamplers, ImageHelper, ImageHelperKind, ImageHelperPrepareError,
        MemoryAllocationDomain,
    },
};
use std::sync::Arc;

pub(super) fn image_helpers(
    compiler: &ComputeCompiler,
    staging: &Arc<MemoryAllocationDomain>,
) -> crate::Result<ImageHelpers> {
    let samplers = HelperSamplers::new(staging.device())?;
    let mut helpers = ImageHelpers {
        natives: Vec::new(),
        by_kind: [usize::MAX; ImageHelperKind::COUNT],
    };
    for kind in ImageHelperKind::supported(staging.device()) {
        let ticket = match ImageHelper::prepare(compiler, kind, staging.clone(), samplers.clone()) {
            Ok(ticket) => ticket,
            Err(ImageHelperPrepareError::Unsupported(message)) => {
                return Err(crate::Error::Unsupported(message));
            }
            Err(ImageHelperPrepareError::Compile) => {
                return Err(crate::Error::Unsupported("backend image helper admission"));
            }
        };
        helpers.by_kind[kind as usize] = helpers.natives.len();
        helpers.natives.push(Arc::new(ticket.into_pending_helper()));
    }
    Ok(helpers)
}

pub(super) fn conversions(
    compiler: &ComputeCompiler,
    staging: &Arc<MemoryAllocationDomain>,
) -> crate::Result<super::conversion::ConversionState> {
    let index = crate::graphics::IndexConversionTicket::prepare(compiler, staging.clone())
        .map_err(|_| crate::Error::Unsupported("backend index helper admission"))?;
    let stride = crate::graphics::BufferConversions::prepare(compiler, staging.clone())
        .map_err(|_| crate::Error::Unsupported("backend stride helper admission"))?;
    Ok(super::conversion::ConversionState::new(index, stride))
}

/// Immutable canonical helpers, indexed at admission and enumerated in
/// admission order.
pub(crate) struct ImageHelpers {
    natives: Vec<Arc<ImageHelper>>,
    by_kind: [usize; ImageHelperKind::COUNT],
}
impl ImageHelpers {
    pub(super) fn kinds(&self) -> impl Iterator<Item = ImageHelperKind> + '_ {
        self.natives.iter().map(|helper| helper.kind())
    }
    pub(crate) fn native(&self, kind: ImageHelperKind) -> crate::Result<&ImageHelper> {
        self.owner(kind).map(Arc::as_ref)
    }
    pub(super) fn owner(&self, kind: ImageHelperKind) -> crate::Result<&Arc<ImageHelper>> {
        self.natives
            .get(self.by_kind[kind as usize])
            .ok_or(crate::Error::Unsupported("image helper missing"))
    }
}
