#[path = "support/synthetic_rng.rs"]
mod synthetic_rng;
use jinnxd_content::{
    NroAssetType,
    cnmt::*,
    keys::{KeyError, KeySet},
    metadata::MetadataError,
    nacp::Nacp,
    ticket::Ticket,
};
use std::io::Write;
fn put16(b: &mut [u8], at: usize, n: u16) {
    b[at..at + 2].copy_from_slice(&n.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, n: u32) {
    b[at..at + 4].copy_from_slice(&n.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, n: u64) {
    b[at..at + 8].copy_from_slice(&n.to_le_bytes());
}
#[test]
fn nacp_titles_preserve_embedded_nuls_and_replace_invalid_utf8() {
    let mut b = vec![0; 0x4000];
    b[..5].copy_from_slice(b"A\0B\xffC");
    b[0x200..0x204].copy_from_slice(b"Pub\0");
    b[0x3060..0x3066].copy_from_slice(b"1.2.3\0");
    put64(&mut b, 0x3078, 0x1234);
    put64(&mut b, 0x3080, 0x8888);
    let metadata = Nacp::parse(&b).unwrap();
    let titles = metadata.titles().unwrap();
    assert_eq!(titles.len(), 32);
    assert_eq!(titles[0].name, "A\0B\u{fffd}C");
    assert_eq!(titles[0].publisher, "Pub");
    assert_eq!(metadata.title(31).unwrap().unwrap(), titles[0]);
    assert_eq!(metadata.display_version(), "1.2.3");
    assert_eq!(metadata.save_data_owner_id(), 0x1234);
    assert_eq!(metadata.user_save_size(), 0x8888);
    assert_eq!(metadata.as_bytes()[0], b'A');
    assert!(matches!(
        Nacp::parse(&b[..0x3fff]),
        Err(MetadataError::Truncated)
    ));
}
#[test]
fn nacp_accessors_preserve_signed_fields_and_identifier_arrays() {
    let mut bytes = [0x5a; 0x4000];
    bytes[0x3026] = 0xa7;
    put32(&mut bytes, 0x3030, 0x8877_6655);
    let ages: [i8; 32] = std::array::from_fn(|i| match i {
        0 => i8::MIN,
        1 => -1,
        31 => i8::MAX,
        _ => i as i8,
    });
    for (i, age) in ages.iter().enumerate() {
        bytes[0x3040 + i] = *age as u8;
    }
    let version = [
        b'A', 0, b'B', 0xff, b'C', b'D', b'E', b'F', b'G', b'H', b'I', b'J', b'K', b'L', b'M', 0,
    ];
    bytes[0x3060..0x3070].copy_from_slice(&version);
    let local_ids: [u64; 8] = [0, u64::MAX, 0x1122_3344_5566_7788, 3, 4, 5, 6, 7];
    for (i, id) in local_ids.iter().enumerate() {
        put64(&mut bytes, 0x30b0 + 8 * i, *id);
    }
    put64(&mut bytes, 0x3170, 0x1234);
    put64(&mut bytes, 0x3178, i64::MAX as u64);
    put64(&mut bytes, 0x3180, (i64::MIN + 37) as u64);
    put16(&mut bytes, 0x3188, 0xbeef);
    let query_ids: [u64; 16] = std::array::from_fn(|i| match i {
        0 => 0,
        1 => u64::MAX,
        _ => 0x8877_6655_4433_2200 + i as u64,
    });
    for (i, id) in query_ids.iter().enumerate() {
        put64(&mut bytes, 0x3190 + 8 * i, *id);
    }
    bytes[0x3210] = 0xe3;
    let metadata = Nacp::parse(&bytes).unwrap();
    assert_eq!(metadata.user_account_switch_lock(), 0xa7);
    assert_eq!(metadata.parental_control_flags(), 0x8877_6655);
    assert_eq!(metadata.rating_ages(), ages);
    assert_eq!(metadata.display_version_bytes(), &version);
    assert_eq!(metadata.display_version(), "A");
    assert_eq!(
        metadata.local_communication_ids().collect::<Vec<_>>(),
        local_ids
    );
    assert_eq!(metadata.cache_storage_size(), 0x1234);
    assert_eq!(metadata.cache_storage_journal_size(), i64::MAX);
    assert_eq!(
        metadata.cache_storage_data_and_journal_size_max(),
        i64::MIN + 37
    );
    assert_eq!(metadata.cache_storage_index_max(), 0xbeef);
    assert_eq!(
        metadata
            .play_log_queryable_application_ids()
            .collect::<Vec<_>>(),
        query_ids
    );
    assert_eq!(metadata.play_log_query_capability(), 0xe3);
    assert_eq!(metadata.as_bytes(), &bytes);
}

#[test]
fn compressed_nacp_requires_complete_title_stream() {
    let mut decoded = vec![0; 0x6000];
    for i in 0..32 {
        decoded[i * 0x300] = b'A' + i as u8;
    }
    let mut encoder =
        flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(&decoded).unwrap();
    let compressed = encoder.finish().unwrap();
    let mut b = vec![0; 0x4000];
    put16(&mut b, 0, compressed.len() as u16);
    b[2..2 + compressed.len()].copy_from_slice(&compressed);
    b[0x3215] = 1;
    let titles = Nacp::parse(&b).unwrap().titles().unwrap();
    assert_eq!(titles[31].name.as_bytes(), &[b'A' + 31]);
    put16(&mut b, 0, 1);
    assert_eq!(
        Nacp::parse(&b).unwrap().titles().unwrap_err(),
        MetadataError::InvalidCompression
    );
    put16(&mut b, 0, 0x3000);
    assert_eq!(
        Nacp::parse(&b).unwrap().titles().unwrap_err(),
        MetadataError::Truncated
    );
}
#[test]
fn nro_assets_keep_narrow_fields_and_ignore_empty_offsets() {
    use jinnxd_content::{ContentError, NroReadError, NroReader};
    use std::io::Cursor;
    let mut bytes = vec![0; 0xbc];
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    put32(&mut bytes, 0x18, 0x80);
    bytes[0x80..0x84].copy_from_slice(b"ASET");
    put64(&mut bytes, 0x88, (1u64 << 32) | 0x38);
    put64(&mut bytes, 0x90, (1u64 << 32) | 4);
    put64(&mut bytes, 0x98, u64::MAX);
    put64(&mut bytes, 0xa0, 1u64 << 32);
    bytes[0xb8..].copy_from_slice(b"ICON");
    let mut reader = NroReader::open(Cursor::new(&bytes)).unwrap();
    let assets = reader.assets().unwrap().unwrap();
    assert_eq!(assets.section(NroAssetType::Icon), 0xb8..0xbc);
    assert!(assets.section(NroAssetType::Nacp).is_empty());
    put64(&mut bytes, 0x88, u64::MAX);
    let mut reader = NroReader::open(Cursor::new(&bytes)).unwrap();
    assert!(matches!(
        reader.assets(),
        Err(NroReadError::Content(ContentError::SizeOverflow))
    ));
}
fn table(kind: u8) -> Vec<u8> {
    let extension = if kind == 0x81 { 0x1c } else { 0 };
    let mut b = vec![0; 0x30 + 0x38 + 0x10 + extension + 32];
    put64(&mut b, 0, 0x101234);
    put32(&mut b, 8, 65536);
    b[0xc] = kind;
    put16(&mut b, 0xe, 0x10);
    put16(&mut b, 0x10, 1);
    put16(&mut b, 0x12, 1);
    put64(&mut b, 0x20, 0x109abc);
    put32(&mut b, 0x28, 0x12345);
    b[0x30..0x50].fill(0x22);
    b[0x50..0x60].fill(0x33);
    put32(&mut b, 0x60, 0x9876);
    put16(&mut b, 0x64, 2);
    b[0x66] = 1;
    b[0x67] = 3;
    put64(&mut b, 0x68, 0xdead);
    put32(&mut b, 0x70, 10);
    b[0x74] = 0x81;
    let length = b.len();
    b[length - 32..].fill(0x55);
    b
}
#[test]
fn cnmt_decodes_selection_fields_ids_sizes_and_patch_extension() {
    for kind in [0x80, 0x81, 0x82] {
        let b = table(kind);
        let t = Cnmt::parse(&b, 100).unwrap();
        assert_eq!(t.title_id, 0x101234);
        assert_eq!(t.version, 65536);
        assert_eq!(
            t.application_id,
            if kind == 0x80 { 0x101234 } else { 0x109abc }
        );
        assert_eq!(t.patch_id, if kind == 0x80 { 0x109abc } else { 0 });
        let e = t.content_entries().next().unwrap();
        assert_eq!(e.size, 0x2_0000_9876);
        assert_eq!(e.id, [0x33; 16]);
        assert_eq!(e.hash, [0x22; 32]);
        assert_eq!(e.content_type, ContentType::PROGRAM);
        assert_eq!(e.id_offset, 3);
        assert_eq!(t.meta_entries().next().unwrap().title_id, 0xdead);
        assert_eq!(*t.digest, [0x55; 32]);
        assert_eq!(t.extended_data.len(), if kind == 0x81 { 0x1c } else { 0 });
        assert_eq!(
            Cnmt::parse(&b, 1).unwrap_err(),
            MetadataError::ResourceLimit
        );
        assert!(Cnmt::parse(&b[..b.len() - 1], 100).is_err());
    }
    let mut b = table(0x81);
    put32(&mut b, 0x78, u32::MAX);
    assert_eq!(
        Cnmt::parse(&b, 100).unwrap_err(),
        MetadataError::ResourceLimit
    );
}
#[test]
fn common_ticket_import_distinguishes_format_and_key_errors() {
    let mut b = vec![0; 0x2c0];
    put32(&mut b, 0, 0x10004);
    b[0x180..0x190].fill(0x55);
    b[0x2a0..0x2b0].fill(0x44);
    let ticket = Ticket::parse(&b).unwrap();
    let mut keys = KeySet::default();
    assert_eq!(&*ticket.title_key(&keys).unwrap(), &[0x55; 16]);
    assert_eq!(ticket.rights_id(), [0x44; 16]);
    keys.add_title_key(ticket.rights_id(), *ticket.title_key(&keys).unwrap())
        .unwrap();
    assert_eq!(
        keys.add_title_key([0x44; 16], [0x56; 16]),
        Err(KeyError::Conflict)
    );
    b[0x281] = 1;
    assert!(Ticket::parse(&b).unwrap().title_key(&keys).is_none());
    put32(&mut b, 0, 0x99999);
    assert!(matches!(
        Ticket::parse(&b),
        Err(MetadataError::InvalidLayout)
    ));
}
#[test]
fn key_text_parser_skips_invalid_lines_and_redacts_diagnostics() {
    let mut keys = KeySet::default();
    let text = "header_key = 1111111111111111111111111111111111111111111111111111111111111111\nBAD NAME = ffee\nkey = zz\n# ignored";
    let diagnostics = keys.read_main(text, 4096).unwrap();
    assert_eq!(keys.key::<32>("header_key"), Some(&[0x11; 32]));
    assert_eq!(diagnostics.len(), 2);
    assert!(!format!("{keys:?}{diagnostics:?}").contains("11111111"));
    assert_eq!(keys.read_main(text, 4), Err(KeyError::ResourceLimit));
    keys.read_titles(
        "00000000000000000000000000000000, 22222222222222222222222222222222",
        1024,
    )
    .unwrap();
}
#[test]
fn personalized_ticket_oaep_rejects_bad_padding() {
    use rsa::{
        RsaPrivateKey, RsaPublicKey,
        traits::{PrivateKeyParts, PublicKeyParts},
    };
    let mut rng = synthetic_rng::TestRng(0x123456789abcdef);
    let rsa = RsaPrivateKey::new(&mut rng, 2048).unwrap();
    let mut pair = [0; 0x210];
    let d = rsa.d().to_bytes_be();
    let n = rsa.n().to_bytes_be();
    let e = rsa.e().to_bytes_be();
    pair[256 - d.len()..256].copy_from_slice(&d);
    pair[512 - n.len()..512].copy_from_slice(&n);
    pair[516 - e.len()..516].copy_from_slice(&e);
    let encrypted = RsaPublicKey::from(&rsa)
        .encrypt(
            &mut rng,
            rsa::Oaep::new::<sha2_legacy::Sha256>(),
            &[0x5c; 16],
        )
        .unwrap();
    let mut b = vec![0; 0x2c0];
    put32(&mut b, 0, 0x10004);
    b[0x180..0x280].copy_from_slice(&encrypted);
    b[0x281] = 1;
    let mut keys = KeySet::default();
    keys.insert("eticket_rsa_keypair", &pair).unwrap();
    assert_eq!(
        &*Ticket::parse(&b).unwrap().title_key(&keys).unwrap(),
        &[0x5c; 16]
    );
    b[0x184] ^= 1;
    assert!(Ticket::parse(&b).unwrap().title_key(&keys).is_none());
}
