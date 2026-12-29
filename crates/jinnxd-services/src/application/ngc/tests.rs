use super::*;
use jinnxd_filesystem::{FileSystem, HostFileSystem};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
struct Fixture {
    path: PathBuf,
    fs: Arc<dyn FileSystem>,
}
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "ngc-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        let fs = Arc::new(HostFileSystem::open(&path, false).unwrap());
        Self { path, fs }
    }
    fn put(&self, name: &str, data: &[u8]) {
        std::fs::write(self.path.join(name), data).unwrap();
    }
    fn dictionaries(&self, region: &str, partial: &[u8]) {
        self.put(&format!("ac_{region}_not_b_nx"), &fixture::gzip(partial));
        self.put(
            &format!("ac_{region}_b1_nx"),
            &fixture::gzip(&fixture::empty()),
        );
        self.put(
            &format!("ac_{region}_b2_nx"),
            &fixture::gzip(&fixture::empty()),
        );
    }
    fn filter(&self) -> ProfanityFilter {
        let fs = self.fs.clone();
        ProfanityFilter::new(Arc::new(move || Ok(Some(fs.clone())))).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.path).unwrap();
    }
}
#[test]
fn ngc_version_defaults_to_zero_and_decodes_big_endian() {
    let fixture = Fixture::new();
    let filter = fixture.filter();
    assert_eq!(filter.version(), Ok(0));
    fixture.put("version.dat", &[0, 0, 1, 7]);
    assert_eq!(filter.version(), Ok(263));
}
#[test]
fn check_utf8_precedes_dictionary_access_and_stops_at_nul() {
    let fixture = Fixture::new();
    let filter = fixture.filter();
    assert_eq!(
        filter.check(&[0xff], 1, FilterOption::default()),
        Err(NgcError::Result(INVALID_UTF8))
    );
    fixture.dictionaries("common", &fixture::bad());
    fixture.dictionaries("0", &fixture::empty());
    assert_eq!(
        filter.check(
            b"BAD\0\xff",
            1,
            FilterOption {
                system_region_mask: 1,
                ..FilterOption::default()
            }
        ),
        Ok(1)
    );
    // Common matches use the system region mask first; zero does not mark requested regions.
    assert_eq!(filter.check(b"bad", 1, FilterOption::default()), Ok(0));
}
#[test]
fn email_mask_is_retained_when_dictionary_access_fails() {
    let fixture = Fixture::new();
    let filter = fixture.filter();
    let mut text = b"abc@domain.example!\0".to_vec();
    assert_eq!(
        filter.mask(&mut text, 0, FilterOption::default()),
        (Err(NgcError::Result(DATA_ACCESS)), 1)
    );
    assert_eq!(&text[..19], b"******************!");
}
#[test]
fn regional_masks_count_utf8_and_compress_to_one_star() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::empty());
    fixture.dictionaries("2", &fixture::bad());
    let filter = fixture.filter();
    let mut text = b"some BAD text\0".to_vec();
    assert_eq!(
        filter.mask(&mut text, 4, FilterOption::default()),
        (Ok(()), 1)
    );
    assert_eq!(&text[..14], b"some *** text\0");
    let mut text = b"some BAD text\0".to_vec();
    assert_eq!(
        filter.mask(
            &mut text,
            4,
            FilterOption {
                mask_mode: 1,
                ..FilterOption::default()
            }
        ),
        (Ok(()), 1)
    );
    assert_eq!(&text[..12], b"some * text\0");
}
#[test]
fn ngc_reload_drops_mount_and_failure_keeps_unmounted() {
    let fixture = Fixture::new();
    fixture.put("version.dat", &[0, 0, 0, 9]);
    let fs = fixture.fs.clone();
    let mounted = Arc::downgrade(&fs);
    let source = Arc::new(std::sync::Mutex::new(Some(fs)));
    let resource = source.clone();
    let mut filter = ProfanityFilter::new(Arc::new(move || {
        resource
            .lock()
            .unwrap()
            .clone()
            .map(Some)
            .ok_or(NgcError::Result(2 | (1002 << 9)))
    }))
    .unwrap();
    assert_eq!(filter.version(), Ok(9));
    source.lock().unwrap().take();
    assert_eq!(filter.reload(), Err(NgcError::Result(2 | (1002 << 9))));
    assert_eq!(filter.version(), Ok(0));
    drop(filter);
    drop(fixture);
    assert!(mounted.upgrade().is_none());
}
#[test]
fn canonical_mask_handles_nfkc_and_supplementary_utf8() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::bad());
    let filter = fixture.filter();
    let mut text = "ＢＡＤ!\0".as_bytes().to_vec();
    assert_eq!(
        filter.mask(
            &mut text,
            0,
            FilterOption {
                flags: 1,
                ..FilterOption::default()
            }
        ),
        (Ok(()), 1)
    );
    assert_eq!(&text[..5], b"***!\0");
    let mut text = "😀\0".as_bytes().to_vec();
    assert_eq!(
        filter.mask(
            &mut text,
            0,
            FilterOption {
                flags: 1,
                ..FilterOption::default()
            }
        ),
        (Err(NgcError::Result(INVALID_UTF8)), 0)
    );
}
#[derive(Default)]
struct Host {
    memory: Vec<u8>,
}
impl jinnxd_ipc::ServiceHost for Host {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        output.copy_from_slice(&self.memory[address as usize..address as usize + output.len()]);
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        self.memory[address as usize..address as usize + input.len()].copy_from_slice(input);
        Ok(())
    }
    fn export_session(
        &mut self,
        _session: jinnxd_ipc::ServiceSession,
        _kind: jinnxd_ipc::SessionExport,
    ) -> Result<u32, jinnxd_ipc::ServiceFault> {
        unreachable!()
    }
}
fn wire_call(
    session: &mut jinnxd_ipc::ServiceSession,
    host: &mut dyn jinnxd_ipc::ServiceHost,
    id: u32,
    data: &[u8],
    input: usize,
    output: usize,
) -> jinnxd_ipc::DispatchOutcome {
    let descriptors = usize::from(input != 0) + usize::from(output != 0);
    let raw = 8 + 12 * descriptors;
    let mut bytes = vec![0; raw + (32 + data.len()).next_multiple_of(4)];
    let first = 4u32 | if input != 0 { 1 << 20 } else { 0 } | if output != 0 { 1 << 24 } else { 0 };
    let words = (bytes.len() - raw) as u32 / 4;
    bytes[..4].copy_from_slice(&first.to_le_bytes());
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    let mut offset = 8;
    for (length, address) in [(input, 128u32), (output, 256u32)] {
        if length != 0 {
            bytes[offset..offset + 4].copy_from_slice(&(length as u32).to_le_bytes());
            bytes[offset + 4..offset + 8].copy_from_slice(&address.to_le_bytes());
            offset += 12;
        }
    }
    let cmif = raw.next_multiple_of(16);
    bytes[cmif..cmif + 4].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[cmif + 8..cmif + 12].copy_from_slice(&id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    let message = jinnxd_ipc::Message::decode(&bytes).unwrap();
    session.dispatch(&message, jinnxd_ipc::CmifAlignment::MessageStart, host)
}
#[test]
fn absent_installed_dictionary_filters_real_corpus_through_ipc() {
    use crate::filesystem::ContentAccess;
    use jinnxd_catalog::InstalledCatalog;
    use jinnxd_content::keys::KeySet;
    use jinnxd_ipc::*;
    use std::sync::{Mutex, RwLock};

    let fixture = Fixture::new();
    let content = Arc::new(ContentAccess::new(
        Arc::new(Mutex::new(InstalledCatalog::new(&fixture.path).unwrap())),
        Arc::new(RwLock::new(KeySet::default())),
        Default::default(),
    ));
    let mut session = ServiceSession::new(
        Arc::new(NgcService::from_content(content).unwrap()),
        ServiceProfile::Horizon,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(4, 0),
    );
    let mut host = Host {
        memory: vec![0; 512],
    };
    for (word, regions, expected) in [
        ("sunflower", 2u32, 0u32),
        ("fuck buttons", 2, 2),
        ("arschloch", 2, 0),
        ("arschloch", 64, 64),
        ("下三烂", 1 << 11, 1 << 11),
        ("下三爛", 1 << 15, 1 << 15),
    ] {
        host.memory.fill(0);
        host.memory[128..128 + word.len()].copy_from_slice(word.as_bytes());
        let mut option = [0; 24];
        option[..4].copy_from_slice(&regions.to_le_bytes());
        let DispatchOutcome::Reply(reply) =
            wire_call(&mut session, &mut host, 1, &option, word.len() + 1, 0)
        else {
            panic!("expected Check reply")
        };
        assert_eq!(reply.reply.result, 0);
        assert_eq!(reply.reply.data, expected.to_le_bytes());
    }
    for (input, regions, flags, expected, count) in [
        ("class", 2u32, 0u32, "class", 0i32),
        ("f.u.c.k!", 2, 0, "*******!", 1),
        ("fucking", 2, 0, "*******", 1),
        ("motherfucker", 0, 0, "************", 1),
        ("fυck!", 2, 2, "****!", 1),
    ] {
        host.memory.fill(0);
        host.memory[128..128 + input.len()].copy_from_slice(input.as_bytes());
        let mut option = [0; 24];
        option[..4].copy_from_slice(&regions.to_le_bytes());
        option[12..16].copy_from_slice(&flags.to_le_bytes());
        let DispatchOutcome::Reply(reply) =
            wire_call(&mut session, &mut host, 2, &option, input.len() + 1, 96)
        else {
            panic!("expected Mask reply")
        };
        assert_eq!(reply.reply.result, 0);
        assert_eq!(reply.reply.data, count.to_le_bytes());
        let output = &host.memory[256..352];
        let length = output.iter().position(|&byte| byte == 0).unwrap();
        assert_eq!(&output[..length], expected.as_bytes());
    }
}

#[test]
fn horizon_ngc_check_and_mask_write_only_output() {
    use jinnxd_ipc::*;
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::bad());
    fixture.dictionaries("0", &fixture::empty());
    let fs = fixture.fs.clone();
    let object = Arc::new(NgcService::new(Arc::new(move || Ok(Some(fs.clone())))).unwrap());
    let mut session = ServiceSession::new(
        object,
        ServiceProfile::Horizon,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(4, 0),
    );
    let mut host = Host {
        memory: vec![0; 512],
    };
    host.memory[128..132].copy_from_slice(b"BAD\0");
    host.memory[256..264].copy_from_slice(b"xxxxxxxx");
    let mut option = vec![0; 24];
    option[..4].copy_from_slice(&1u32.to_le_bytes());
    option[16..20].copy_from_slice(&1u32.to_le_bytes());
    let DispatchOutcome::Reply(check) = wire_call(&mut session, &mut host, 1, &option, 4, 0) else {
        panic!("expected Horizon Check reply")
    };
    assert_eq!(check.reply.result, 0);
    assert_eq!(check.reply.data, 1u32.to_le_bytes());
    let DispatchOutcome::Reply(mask) = wire_call(&mut session, &mut host, 2, &option, 4, 8) else {
        panic!("expected Horizon Mask reply")
    };
    assert_eq!(mask.reply.result, 0);
    assert_eq!(mask.reply.data, 1i32.to_le_bytes());
    assert_eq!(&host.memory[256..264], b"***\0xxxx");
    assert_eq!(&host.memory[128..132], b"BAD\0");
}
#[test]
fn complete_words_require_delimiters_and_match_obfuscation() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::empty());
    fixture.put("ac_common_b1_nx", &fixture::gzip(&fixture::bad()));
    fixture.put(
        "ac_common_b2_nx",
        &fixture::gzip(&fixture::word(b"\\bbad\\b")),
    );
    let filter = fixture.filter();
    let mut text = b"badger b.a.d!\0".to_vec();
    assert_eq!(
        filter.mask(&mut text, 0, FilterOption::default()),
        (Ok(()), 1)
    );
    assert_eq!(&text[..14], b"badger *****!\0");
}
#[test]
fn ngc_gzip_error_maps_to_data_access_and_missing_file_keeps_fs() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::empty());
    let filter = fixture.filter();
    fixture.put("ac_common_not_b_nx", b"not gzip");
    assert_eq!(
        filter.check(b"plain", 0, FilterOption::default()),
        Err(NgcError::Result(DATA_ACCESS))
    );
    fixture.dictionaries("common", &fixture::empty());
    std::fs::remove_file(fixture.path.join("ac_common_b2_nx")).unwrap();
    assert_eq!(
        filter.check(b"plain", 0, FilterOption::default()),
        Err(NgcError::Result(514))
    );
}
#[test]
fn ngc_similar_words_and_width_table_drive_canonical_mask() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::bad());
    fixture.put("ac_similar_form_nx", &fixture::gzip(&fixture::word(b"4")));
    let mut table = Vec::new();
    for number in [2u32, 2, 1] {
        table.extend(number.to_le_bytes());
    }
    table.extend(b"4\0a\0");
    fixture.put("table_similar_form_nx", &fixture::gzip(&table));
    let filter = fixture.filter();
    let mut text = b"b4d!\0".to_vec();
    assert_eq!(
        filter.mask(
            &mut text,
            0,
            FilterOption {
                flags: 2,
                ..FilterOption::default()
            }
        ),
        (Ok(()), 1)
    );
    assert_eq!(&text, b"***!\0");
}
#[test]
fn canonical_output_keeps_tail_and_next_region_extent() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::bad());
    fixture.dictionaries("0", &fixture::empty());
    let filter = fixture.filter();
    let mut text = "ＢＡＤ!\0".as_bytes().to_vec();
    assert_eq!(
        filter.mask(
            &mut text,
            0,
            FilterOption {
                flags: 1,
                ..FilterOption::default()
            }
        ),
        (Ok(()), 1)
    );
    assert_eq!(
        text,
        [0x2a, 0x2a, 0x2a, 0x21, 0, 0xa1, 0xef, 0xbc, 0xa4, 0x21, 0]
    );
    let mut text = "ＢＡＤ!\0".as_bytes().to_vec();
    assert_eq!(
        filter.mask(
            &mut text,
            1,
            FilterOption {
                flags: 1,
                ..FilterOption::default()
            }
        ),
        (Err(NgcError::Result(INVALID_UTF8)), 1)
    );
}
#[test]
fn negative_dictionary_array_length_preserves_native_failure() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::empty());
    fixture.put("ac_common_not_b_nx", &fixture::gzip(&[255, 255, 255, 255]));
    assert!(matches!(
        fixture.filter().check(b"plain", 0, FilterOption::default()),
        Err(NgcError::Host(_))
    ));
}
#[test]
fn complete_word_delimiter_overflow_keeps_native_failure() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::empty());
    fixture.put(
        "ac_common_b1_nx",
        &fixture::gzip(&fixture::word(&[b'x'; 61])),
    );
    let mut text = vec![b'x'; 61];
    text.push(0);
    assert!(matches!(
        fixture
            .filter()
            .mask(&mut text, 0, FilterOption::default())
            .0,
        Err(NgcError::Host(_))
    ));
}
#[test]
fn reload_after_native_mount_failure_retries_and_can_recover() {
    let fixture = Fixture::new();
    fixture.put("version.dat", &[0, 0, 0, 9]);
    let fs = fixture.fs.clone();
    let failing = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let switch = failing.clone();
    let mut filter = ProfanityFilter::new(Arc::new(move || {
        if switch.load(Ordering::Relaxed) {
            Err(NgcError::Host(ServiceFault::Native(Box::new(
                std::io::Error::other("mount failure"),
            ))))
        } else {
            Ok(Some(fs.clone()))
        }
    }))
    .unwrap();
    failing.store(true, Ordering::Relaxed);
    assert!(matches!(filter.reload(), Err(NgcError::Host(_))));
    assert_eq!(filter.version(), Ok(0));
    failing.store(false, Ordering::Relaxed);
    assert!(filter.reload().is_ok());
    assert_eq!(filter.version(), Ok(9));
}
#[test]
fn canonical_overlength_restores_bytes_at_first_new_nul() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::bad());
    let filter = fixture.filter();
    let mut input = "ＢＡＤ".as_bytes().to_vec();
    input.extend(vec![b'x'; 520]);
    input.push(0);
    assert_eq!(
        filter.mask(
            &mut input,
            0,
            FilterOption {
                flags: 1,
                ..FilterOption::default()
            }
        ),
        (Ok(()), 1)
    );
    assert_eq!(&input[..3], b"***");
    assert_eq!(&input[3..523], vec![b'x'; 520]);
    assert_eq!(input[523], 0);
    assert_eq!(&input[524..], b"xxxxx\0");
}
#[test]
fn truncated_gzip_tail_keeps_decoded_dictionary() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::bad());
    fixture.dictionaries("0", &fixture::empty());
    let filter = fixture.filter();
    let compressed = fixture::gzip(&fixture::bad());
    for removed in [1, 4, 8, 9] {
        fixture.put(
            "ac_common_not_b_nx",
            &compressed[..compressed.len() - removed],
        );
        assert_eq!(
            filter.check(
                b"bad",
                0,
                FilterOption {
                    system_region_mask: 1,
                    ..FilterOption::default()
                }
            ),
            Ok(1)
        );
    }
}
#[test]
fn invalid_lead_byte_keeps_conversion_capacity_failure() {
    let fixture = Fixture::new();
    let mut text = vec![b'x'; 2049];
    text[0] = 255;
    assert!(matches!(
        fixture
            .filter()
            .mask(
                &mut text,
                0,
                FilterOption {
                    skip_at_sign_check: 1,
                    ..FilterOption::default()
                }
            )
            .0,
        Err(NgcError::Host(_))
    ));
}
#[test]
fn canonical_expansion_exceeds_separator_capacity() {
    let fixture = Fixture::new();
    fixture.dictionaries("common", &fixture::empty());
    let mut text = "\u{fdfa}\0".as_bytes().to_vec();
    assert!(matches!(
        fixture
            .filter()
            .mask(
                &mut text,
                0,
                FilterOption {
                    flags: 1,
                    ..FilterOption::default()
                }
            )
            .0,
        Err(NgcError::Host(_))
    ));
}
#[test]
fn ngc_version_reads_four_bytes_despite_declared_size() {
    use std::io::{Cursor, Read, Seek, SeekFrom};
    struct TailFailure {
        bytes: Cursor<Vec<u8>>,
        payload: u64,
    }
    impl Read for TailFailure {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            if self.bytes.position() >= self.payload
                && self.bytes.position() + output.len() as u64 > self.payload + 4
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "unreadable version tail",
                ));
            }
            self.bytes.read(output)
        }
    }
    impl jinnxd_filesystem::ReadInto for TailFailure {}
    impl Seek for TailFailure {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            self.bytes.seek(position)
        }
    }
    let mut bytes = Vec::new();
    bytes.extend(b"PFS0");
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(12u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(16u64.to_le_bytes());
    bytes.extend([0; 8]);
    bytes.extend(b"version.dat\0");
    let payload = bytes.len() as u64;
    bytes.extend([0, 0, 1, 7]);
    bytes.extend([0; 12]);
    let archive = jinnxd_content::partition::PartitionArchive::open(
        TailFailure {
            bytes: Cursor::new(bytes),
            payload,
        },
        jinnxd_content::partition::PartitionLimits {
            max_metadata_bytes: 1024,
            max_entries: 4,
        },
    )
    .unwrap();
    let filesystem: Arc<dyn FileSystem> =
        Arc::new(jinnxd_filesystem::PartitionFileSystem::new(archive));
    let filter = ProfanityFilter::new(Arc::new(move || Ok(Some(filesystem.clone())))).unwrap();
    assert_eq!(filter.version(), Ok(263));
}

#[test]
fn similar_output_reserves_one_byte_for_the_terminator() {
    let fixture = Fixture::new();
    fixture.put("ac_similar_form_nx", &fixture::gzip(&fixture::word(b"4")));
    for length in [2048usize, 2049] {
        let mut table = Vec::new();
        for number in [2u32, (length + 1) as u32, 1] {
            table.extend(number.to_le_bytes());
        }
        table.extend(b"4\0");
        table.resize(table.len() + length, b'a');
        table.push(0);
        fixture.put("table_similar_form_nx", &fixture::gzip(&table));
        let result = fixture.filter().similar(b"4");
        if length == 2048 {
            assert_eq!(result.unwrap(), vec![b'a'; length]);
        } else {
            assert!(matches!(result, Err(NgcError::Host(_))));
        }
    }
}

#[derive(Default)]
struct FaultHost {
    output: Vec<u8>,
    accesses: Vec<(bool, u64, usize)>,
    read_fault: Option<u64>,
    write_fault: Option<u64>,
}
impl jinnxd_ipc::ServiceHost for FaultHost {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        self.accesses.push((false, address, output.len()));
        if self.read_fault == Some(address) {
            return Err(0x9876);
        }
        if address == 256 && self.output.len() == output.len() {
            output.copy_from_slice(&self.output);
        } else {
            output.fill(0);
        }
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        self.accesses.push((true, address, input.len()));
        if self.write_fault == Some(address) {
            return Err(0x8765);
        }
        if address == 256 && self.output.len() == input.len() {
            self.output.copy_from_slice(input);
        }
        Ok(())
    }
    fn export_session(
        &mut self,
        _: jinnxd_ipc::ServiceSession,
        _: jinnxd_ipc::SessionExport,
    ) -> Result<u32, jinnxd_ipc::ServiceFault> {
        unreachable!()
    }
}
fn fault_session() -> jinnxd_ipc::ServiceSession {
    jinnxd_ipc::ServiceSession::new(
        Arc::new(NgcService::new(Arc::new(|| Err(NgcError::Result(2 | (1002 << 9))))).unwrap()),
        jinnxd_ipc::ServiceProfile::Horizon,
        jinnxd_ipc::BufferRange {
            address: 0,
            size: 0,
        },
        jinnxd_ipc::DomainPool::new(4, 0),
    )
}
#[test]
fn ngc_memory_failure_uses_host_fault_channel() {
    let mut session = fault_session();
    let mut host = FaultHost {
        read_fault: Some(128),
        ..Default::default()
    };
    assert!(matches!(
        wire_call(&mut session, &mut host, 1, &[0; 24], 4, 0),
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Host(0x9876))
    ));
    assert_eq!(host.accesses, [(false, 128, 4)]);
}
#[test]
fn mask_prepares_output_first_and_keeps_native_failure() {
    let mut session = fault_session();
    let mut host = FaultHost {
        read_fault: Some(256),
        ..Default::default()
    };
    let result = wire_call(&mut session, &mut host, 2, &[0; 24], 4, 8);
    assert!(matches!(
        result,
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Host(0x9876))
    ));
    assert_eq!(host.accesses, [(false, 256, 8)]);
}
#[test]
fn mask_input_span_failure_keeps_host_fault_and_output() {
    let mut session = fault_session();
    let mut host = FaultHost {
        output: b"original".to_vec(),
        read_fault: Some(128),
        ..Default::default()
    };
    let result = wire_call(&mut session, &mut host, 2, &[0; 24], 4, 8);
    assert!(matches!(
        result,
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Host(0x9876))
    ));
    assert_eq!(host.output, b"original");
    assert_eq!(host.accesses, [(false, 256, 8), (false, 128, 4)]);
}
#[test]
fn mask_output_copyback_failure_preserves_host_fault_channel() {
    let mut session = fault_session();
    let mut host = FaultHost {
        write_fault: Some(256),
        ..Default::default()
    };
    let result = wire_call(&mut session, &mut host, 2, &[0; 24], 4, 8);
    assert!(matches!(
        result,
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Host(0x8765))
    ));
    assert_eq!(
        host.accesses,
        [(false, 256, 8), (false, 128, 4), (true, 256, 8)]
    );
}

#[test]
fn oversized_ngc_span_faults_before_allocation_or_access() {
    let huge = i32::MAX as usize + 1;
    for (command, input, output, accesses) in [
        (1, huge, 0, vec![]),
        (2, 4, huge, vec![]),
        (2, huge, 8, vec![(false, 256, 8)]),
    ] {
        let mut session = fault_session();
        let mut host = FaultHost {
            output: b"original".to_vec(),
            ..Default::default()
        };
        let result = wire_call(&mut session, &mut host, command, &[0; 24], input, output);
        assert!(matches!(
            result,
            jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
        ));
        assert_eq!(host.accesses, accesses);
        assert_eq!(host.output, b"original");
    }
}
