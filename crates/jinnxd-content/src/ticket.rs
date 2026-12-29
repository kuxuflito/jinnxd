//! Common and personalized title tickets. Ticket signatures are not enforced.
use crate::{
    keys::KeySet,
    metadata::{MetadataError, bytes, string, u32_at},
};
use zeroize::Zeroizing;

pub struct Ticket<'a> {
    data: &'a [u8],
    body: &'a [u8],
    pub signature_type: u32,
}
impl<'a> Ticket<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, MetadataError> {
        bytes(data, 0, 4)?;
        let signature_type = u32_at(data, 0);
        let start = match signature_type {
            0x10000 | 0x10003 => 0x240,
            0x10001 | 0x10004 => 0x140,
            0x10002 | 0x10005 => 0x80,
            _ => return Err(MetadataError::InvalidLayout),
        };
        let body = bytes(data, start, 0x180)?;
        Ok(Self {
            data,
            body,
            signature_type,
        })
    }
    pub fn issuer(&self) -> String {
        string(&self.body[..0x40])
    }
    pub fn rights_id(&self) -> [u8; 16] {
        self.body[0x160..0x170].try_into().unwrap()
    }
    pub fn title_key_type(&self) -> u8 {
        self.body[0x141]
    }
    pub fn as_bytes(&self) -> &'a [u8] {
        self.data
    }
    /// Returns the encrypted title key, which NCA decryption unwraps using the title KEK.
    /// Missing console RSA keys and OAEP failures return None: the content
    /// then has no title key.
    pub fn title_key(&self, keys: &KeySet) -> Option<Zeroizing<[u8; 16]>> {
        if self.title_key_type() == 0 {
            return Some(Zeroizing::new(self.body[0x40..0x50].try_into().unwrap()));
        }
        let key = keys.ticket_rsa()?;
        let plain = Zeroizing::new(
            key.decrypt(
                rsa::Oaep::new::<sha2_legacy::Sha256>(),
                &self.body[0x40..0x140],
            )
            .ok()?,
        );
        plain.as_slice().try_into().ok().map(Zeroizing::new)
    }
}
