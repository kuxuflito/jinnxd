//! Retail key derivation, dump authentication and AES counter transform.
use aes::Aes128;
use ctr::cipher::{KeyIvInit, StreamCipher};
use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;
use std::io;

type HmacSha256 = Hmac<Sha256>;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The two 80-byte keys in `key_retail.bin`, data first and tag second.
pub struct RetailKeys([u8; 160]);
impl RetailKeys {
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        Ok(Self(
            bytes
                .try_into()
                .map_err(|_| invalid("retail keys must be 160 bytes"))?,
        ))
    }
    fn derive(&self, key: usize, dump: &[u8; 540], counter: u8) -> io::Result<[u8; 32]> {
        let key = &self.0[key * 80..(key + 1) * 80];
        let magic_size = usize::from(key[31]);
        if magic_size > 16 {
            return Err(invalid("retail key magic exceeds 16 bytes"));
        }
        let mut seed = [0; 80];
        seed[1] = counter;
        seed[2..16].copy_from_slice(&key[16..30]);
        let mut extract = [0; 16];
        extract[..2].copy_from_slice(&dump[0x11..0x13]);
        seed[16..32 - magic_size].copy_from_slice(&extract[..16 - magic_size]);
        seed[32 - magic_size..32].copy_from_slice(&key[32..32 + magic_size]);
        seed[32..40].copy_from_slice(&dump[..8]);
        seed[40..48].copy_from_slice(&dump[..8]);
        for i in 0..32 {
            seed[48 + i] = dump[0x60 + i] ^ key[48 + i];
        }
        Ok(hmac(&key[..16], &[&seed]))
    }
    fn transform(&self, data: &mut [u8; 540]) -> io::Result<()> {
        let cipher = self.derive(0, data, 0)?;
        let mut block = [0; 0x188];
        block[..0x20].copy_from_slice(&data[0x14..0x34]);
        block[0x20..].copy_from_slice(&data[0xa0..0x208]);
        let mut cipher = ctr::Ctr128BE::<Aes128>::new_from_slices(&cipher[..16], &cipher[16..])
            .map_err(|_| invalid("invalid AES key or counter"))?;
        cipher.apply_keystream(&mut block);
        data[0x14..0x34].copy_from_slice(&block[..0x20]);
        data[0xa0..0x208].copy_from_slice(&block[0x20..]);
        Ok(())
    }
    fn macs(&self, data: &[u8; 540]) -> io::Result<([u8; 32], [u8; 32])> {
        let tag_key = self.derive(1, data, 1)?;
        let data_key = self.derive(0, data, 1)?;
        let tag = hmac(&tag_key[..16], &[&data[..8], &data[0x54..0x80]]);
        let content = hmac(
            &data_key[..16],
            &[
                &data[0x11..0x34],
                &data[0xa0..0x208],
                &tag,
                &data[..8],
                &data[0x54..0x80],
            ],
        );
        Ok((tag, content))
    }
    /// Authentication is required before exposing a scanned dump.
    pub fn decrypt(&self, bytes: &[u8]) -> io::Result<[u8; 540]> {
        let mut data = normalize_dump(bytes)?;
        self.transform(&mut data)?;
        // Verify both stored MACs through the crate's constant-time verifier.
        let tag_key = self.derive(1, &data, 1)?;
        verify(
            &tag_key[..16],
            &[&data[..8], &data[0x54..0x80]],
            &data[0x34..0x54],
        )?;
        let data_key = self.derive(0, &data, 1)?;
        verify(
            &data_key[..16],
            &[
                &data[0x11..0x34],
                &data[0xa0..0x208],
                &data[0x34..0x54],
                &data[..8],
                &data[0x54..0x80],
            ],
            &data[0x80..0xa0],
        )?;
        Ok(data)
    }
    pub fn encrypt(&self, mut data: [u8; 540]) -> io::Result<[u8; 540]> {
        let (tag, content) = self.macs(&data)?;
        data[0x34..0x54].copy_from_slice(&tag);
        data[0x80..0xa0].copy_from_slice(&content);
        self.transform(&mut data)?;
        Ok(data)
    }
}
fn hmac(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    for part in parts {
        mac.update(part);
    }
    mac.finalize().into_bytes().into()
}
fn verify(key: &[u8], parts: &[&[u8]], expected: &[u8]) -> io::Result<()> {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    for part in parts {
        mac.update(part);
    }
    mac.verify_slice(expected)
        .map_err(|_| invalid("amiibo HMAC verification failed"))
}
pub fn normalize_dump(bytes: &[u8]) -> io::Result<[u8; 540]> {
    if !matches!(bytes.len(), 532 | 540) {
        return Err(invalid("amiibo dump must be 532 or 540 bytes"));
    }
    let mut data = [0; 540];
    data[..bytes.len()].copy_from_slice(bytes);
    Ok(data)
}
pub fn nickname(data: &[u8; 540]) -> String {
    let units: Vec<_> = data[0x20..0x34]
        .chunks_exact(2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
        .collect();
    String::from_utf16_lossy(&units)
        .trim_end_matches('\0')
        .to_owned()
}
pub fn set_nickname(data: &mut [u8; 540], name: &str) -> io::Result<()> {
    let units: Vec<_> = name.encode_utf16().collect();
    if units.len() > 10 {
        return Err(invalid("amiibo nickname exceeds ten UTF-16 units"));
    }
    data[0x20..0x34].fill(0);
    for (slot, unit) in data[0x20..0x34].chunks_exact_mut(2).zip(units) {
        slot.copy_from_slice(&unit.to_be_bytes());
    }
    Ok(())
}
