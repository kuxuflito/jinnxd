//! The guest nnSdk's `NvRmMem` handles, which `nvnMemoryPoolBuilderSetNativeHandleNVX` names a
//! pool's memory by. The SDK keeps each handle in a search tree whose nodes point to the handle
//! records; the tree root and the record fields are recorded per build (`release::build`), and a
//! build without a record resolves no handle.
use crate::{
    entries::Driver,
    guest::{self, Result},
    memory::STORAGE_ALIGNMENT,
    module::Export,
    release::build::{NvRmMem, NvRmMemHandle},
};
use jinnxd_cpu::guest::HostCall;

/// The export whose module offset ties a recorded layout to the loaded nnSdk.
const NATIVE_IMAGE_HANDLE_EXPORT: &str = "NvRmMemGetNativeImageHandle";
/// A tree node, read in 19.3.3 (`nvbtree_search`), 20.5.15, 21.4.4 and 22.2.0: the handle
/// record it holds, then the handle range `[KEY_FIRST, KEY_LAST]` it covers and its children.
const NODE_RECORD: u64 = 0x00;
const NODE_KEY_FIRST: u64 = 0x08;
const NODE_KEY_LAST: u64 = 0x10;
const NODE_LEFT: u64 = 0x28;
const NODE_RIGHT: u64 = 0x30;
const NODE_END: u64 = NODE_RIGHT + FIELD_BYTES;
/// The widest field read from a node or record.
const FIELD_BYTES: u64 = 8;
/// Nodes a search visits at most; deeper trees are refused.
const MAX_TREE_DEPTH: usize = 64;
/// The kinds of a tagged handle record: memory the SDK allocates, memory the caller supplies,
/// and a native image.
const KIND_ALLOCATED: u32 = 1;
const KIND_USER_MEMORY: u32 = 2;
const KIND_NATIVE_IMAGE: u32 = 4;

/// The handle tree of the process's nnSdk.
pub(crate) struct Tree {
    /// The process address of the variable that holds the tree's root node.
    root: u64,
    handle: NvRmMemHandle,
}

/// What a handle record names.
enum Backing {
    /// CPU memory at `address`.
    Memory { address: u64 },
    /// A graphics system native image.
    NativeImage(u32),
}

impl Tree {
    /// The tree of an nnSdk whose module starts at `module_base`, or None when the module's
    /// `NvRmMemGetNativeImageHandle` export is not where the recorded build has it: another
    /// link of the same NVN build, whose layout is not recorded.
    pub(crate) fn bind(facts: NvRmMem, module_base: u64, exports: &[Export]) -> Option<Self> {
        let export = exports
            .iter()
            .find(|export| export.name == NATIVE_IMAGE_HANDLE_EXPORT)?;
        if export.address.checked_sub(module_base)? != facts.native_image_handle {
            return None;
        }
        Some(Self {
            root: module_base.checked_add(facts.tree_root)?,
            handle: facts.handle,
        })
    }

    /// The storage address and size of the memory `handle` names: memory the handle owns, or
    /// the backing of a native image. None for a handle the tree does not hold, a kind no pool
    /// takes, or a native image the graphics system does not know.
    pub(crate) fn resolve(
        &self,
        call: &HostCall<'_>,
        driver: &Driver,
        handle: u32,
    ) -> Result<Option<(u64, u64)>> {
        let Some(record) = self.find(call, u64::from(handle))? else {
            return Ok(None);
        };
        let size = guest::read_u64(call, record + self.handle.size)?;
        Ok(match self.backing(call, record)? {
            Some(Backing::Memory { address }) => (address != 0).then_some((address, size)),
            Some(Backing::NativeImage(image)) => driver
                .gsv()
                .and_then(|gsv| gsv.native_image_backing(driver.process_id(), image))
                .and_then(|(address, backing_size)| {
                    let size = if size == 0 { backing_size } else { size };
                    let size = size.checked_next_multiple_of(STORAGE_ALIGNMENT)?;
                    Some((address, size))
                }),
            None => None,
        })
    }

    /// The handle record of `key`. A node or record whose fields would wrap the address space
    /// ends the search, so the field addresses below cannot overflow.
    fn find(&self, call: &HostCall<'_>, key: u64) -> Result<Option<u64>> {
        let mut node = guest::read_u64(call, self.root)?;
        for _ in 0..MAX_TREE_DEPTH {
            if node == 0 || node.checked_add(NODE_END).is_none() {
                return Ok(None);
            }
            if key < guest::read_u64(call, node + NODE_KEY_FIRST)? {
                node = guest::read_u64(call, node + NODE_LEFT)?;
            } else if key > guest::read_u64(call, node + NODE_KEY_LAST)? {
                node = guest::read_u64(call, node + NODE_RIGHT)?;
            } else {
                let record = guest::read_u64(call, node + NODE_RECORD)?;
                let fits = record.checked_add(self.record_end()).is_some();
                return Ok((record != 0 && fits).then_some(record));
            }
        }
        Ok(None)
    }

    /// The end of the furthest field read from a handle record.
    fn record_end(&self) -> u64 {
        let fields = [
            self.handle.address,
            self.handle.size,
            self.handle.native_image,
            self.handle.kind.unwrap_or(0),
        ];
        fields.into_iter().max().unwrap_or(0) + FIELD_BYTES
    }

    /// What `record` names, as its kind field or, untagged, its native image id tells.
    fn backing(&self, call: &HostCall<'_>, record: u64) -> Result<Option<Backing>> {
        let native_image = || guest::read_u32(call, record + self.handle.native_image);
        let memory = || {
            guest::read_u64(call, record + self.handle.address)
                .map(|address| Backing::Memory { address })
        };
        let Some(kind) = self.handle.kind else {
            let image = native_image()?;
            return Ok(Some(if image != 0 {
                Backing::NativeImage(image)
            } else {
                memory()?
            }));
        };
        Ok(match guest::read_u32(call, record + kind)? {
            KIND_ALLOCATED | KIND_USER_MEMORY => Some(memory()?),
            KIND_NATIVE_IMAGE => Some(Backing::NativeImage(native_image()?)),
            _ => None,
        })
    }
}
