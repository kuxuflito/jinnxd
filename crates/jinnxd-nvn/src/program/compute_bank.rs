//! The compute program's bank 0. Control version 201 selects the fixed layout or
//! packs the bindings and push blocks used by this program after its workgroup counts
//! (`jinnxd_shader::nvn_control::PackedBank`).
pub(crate) use jinnxd_shader::nvn_control::{
    GROUP_HEADER_BYTES, HANDLE_BYTES, PUSH_BLOCKS, PUSH_BYTES, PackedBank,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ComputeBank {
    #[default]
    Fixed,
    Packed(PackedBank),
}

impl ComputeBank {
    pub(crate) const RECORD_SIZE: usize = PUSH_BLOCKS + 7 * size_of::<u16>();

    pub(crate) fn write(self, bytes: &mut [u8]) {
        let Self::Packed(bank) = self else {
            bytes.fill(0);
            return;
        };
        bytes[..PUSH_BLOCKS].copy_from_slice(&bank.push_words);
        let offsets = [
            bank.uniforms,
            bank.storage,
            bank.textures,
            bank.separate_textures,
            bank.samplers,
            bank.images,
            bank.end,
        ];
        for (word, offset) in bytes[PUSH_BLOCKS..].chunks_exact_mut(2).zip(offsets) {
            word.copy_from_slice(&offset.to_le_bytes());
        }
    }

    pub(crate) fn from_record(bytes: &[u8]) -> Self {
        let offset = |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap());
        let [
            uniforms,
            storage,
            textures,
            separate_textures,
            samplers,
            images,
            end,
        ] = std::array::from_fn(|i| offset(PUSH_BLOCKS + i * 2));
        if end == 0 {
            Self::Fixed
        } else {
            Self::Packed(PackedBank {
                push_words: bytes[..PUSH_BLOCKS].try_into().unwrap(),
                uniforms,
                storage,
                textures,
                separate_textures,
                samplers,
                images,
                end,
            })
        }
    }
}
