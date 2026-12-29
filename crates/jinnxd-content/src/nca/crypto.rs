use super::NcaError;
use aes::{
    Aes128,
    cipher::{Array, BlockCipherDecrypt, KeyInit, KeyIvInit, StreamCipher, StreamCipherSeek},
};
use xts_mode::Xts128;
use zeroize::Zeroizing;

pub(super) fn unwrap_key(key: &[u8; 16], encrypted: &[u8; 16]) -> Zeroizing<[u8; 16]> {
    let mut plain = Zeroizing::new(*encrypted);
    Aes128::new(key.into()).decrypt_block(Array::slice_as_mut_array(&mut plain[..]).unwrap());
    plain
}
pub(super) fn xts_cipher(key1: &[u8], key2: &[u8]) -> Xts128<Aes128> {
    // Only fixed 16-byte header halves or unwrapped slots reach this helper.
    Xts128::new(
        Aes128::new_from_slice(key1).unwrap(),
        Aes128::new_from_slice(key2).unwrap(),
    )
}
pub(super) fn decrypt_sector(cipher: &Xts128<Aes128>, sector: u64, bytes: &mut [u8; 512]) {
    cipher.decrypt_sector(bytes, Array((sector as u128).to_be_bytes()));
}

#[expect(
    clippy::large_enum_variant,
    reason = "keeping the cipher schedules inline avoids a second allocation per reader"
)]
pub(crate) enum Transform {
    None,
    Xts(Xts128<Aes128>),
    Ctr {
        stream: ctr::Ctr64BE<Aes128>,
        key: Zeroizing<[u8; 16]>,
        upper: u64,
    },
}
impl Transform {
    pub(crate) fn new_ctr(key: &[u8; 16], upper: u64) -> Self {
        let mut iv = [0; 16];
        iv[..8].copy_from_slice(&upper.to_be_bytes());
        Self::Ctr {
            stream: ctr::Ctr64BE::<Aes128>::new(key.into(), &iv.into()),
            key: Zeroizing::new(*key),
            upper,
        }
    }
    pub(super) fn set_upper(&mut self, value: u64) -> Result<(), NcaError> {
        if let Self::Ctr { key, upper, stream } = self
            && *upper != value
        {
            let mut iv = [0; 16];
            iv[..8].copy_from_slice(&value.to_be_bytes());
            *stream = ctr::Ctr64BE::<Aes128>::new((&**key).into(), &iv.into());
            *upper = value;
        }
        Ok(())
    }
    pub(crate) fn ctr(&mut self, absolute_offset: u64, bytes: &mut [u8]) -> Result<(), NcaError> {
        let end = absolute_offset
            .checked_add(u64::try_from(bytes.len()).map_err(|_| NcaError::OutOfRange)?)
            .ok_or(NcaError::OutOfRange)?;
        if end > i64::MAX as u64 {
            return Err(NcaError::OutOfRange);
        }
        match self {
            Self::None => Ok(()),
            Self::Ctr { stream, .. } => {
                // Seeking from suffix zero reconstructs the absolute block index
                // and skips the bytes preceding an unaligned random read.
                stream
                    .try_seek(absolute_offset)
                    .map_err(|_| NcaError::OutOfRange)?;
                stream
                    .try_apply_keystream(bytes)
                    .map_err(|_| NcaError::OutOfRange)
            }
            Self::Xts(_) => Err(NcaError::InvalidLayout),
        }
    }
    pub(super) fn xts(&self, sector: u64, bytes: &mut [u8; 512]) -> Result<(), NcaError> {
        if sector >= i64::MAX as u64 / 512 {
            return Err(NcaError::OutOfRange);
        }
        match self {
            Self::None => Ok(()),
            Self::Xts(cipher) => {
                decrypt_sector(cipher, sector, bytes);
                Ok(())
            }
            Self::Ctr { .. } => Err(NcaError::InvalidLayout),
        }
    }
}
