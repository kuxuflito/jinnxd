use super::*;
use crate::application::tests::{Directory, Host, call, call_buffers, session};
use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId, font_title};
use jinnxd_content::{keys::KeySet, nca::NcaEncoding};
use sha2::{Digest, Sha256};
use std::sync::{Mutex, RwLock};
const NAMES: [&str; 6] = [
    "FontStandard",
    "FontChineseSimplified",
    "FontExtendedChineseSimplified",
    "FontChineseTraditional",
    "FontKorean",
    "FontNintendoExtended",
];
#[path = "../../tests/support/mod.rs"]
mod guest_support;
fn installed() -> (Directory, Arc<ContentAccess>) {
    installed_with_words(2)
}
fn installed_with_words(words: usize) -> (Directory, Arc<ContentAccess>) {
    let root = Directory::new();
    let mut catalog = InstalledCatalog::new(&root.0).unwrap();
    let directory = catalog
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::create_dir_all(&directory).unwrap();
    let mut titles = std::collections::BTreeMap::<u64, Vec<(&str, Vec<u8>)>>::new();
    for (index, name) in NAMES.iter().enumerate() {
        let (title, filename) = font_title(name).unwrap();
        let mut font = (0x18029a7fu32 ^ 0x06186249).to_le_bytes().to_vec();
        font.extend([0; 4]);
        font.extend(((index as u32) ^ 0x06186249).to_le_bytes());
        for _ in 1..words {
            font.extend((0x12345678u32 ^ 0x06186249).to_le_bytes());
        }
        font.extend([0xff; 3]);
        titles.entry(title).or_default().push((filename, font));
    }
    for (title, files) in titles {
        std::fs::write(
            directory.join(format!("{title:032x}.nca")),
            archive(title, &files),
        )
        .unwrap();
    }
    let keys = KeySet::default();
    let options = LaunchOptions {
        encoding: NcaEncoding::Decrypted,
        ..Default::default()
    };
    catalog.refresh(&keys, options).unwrap();
    let content = Arc::new(ContentAccess::new(
        Arc::new(Mutex::new(catalog)),
        Arc::new(RwLock::new(keys)),
        options,
    ));
    (root, content)
}
fn font_archive(root: &Directory, name: &str) -> std::path::PathBuf {
    let directory = InstalledCatalog::new(&root.0)
        .unwrap()
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    let (title, _) = font_title(name).unwrap();
    directory.join(format!("{title:032x}.nca"))
}
fn archive(title: u64, files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut strings = Vec::new();
    let mut data = Vec::<u8>::new();
    let mut entries = Vec::new();
    for (name, bytes) in files {
        entries.extend((data.len() as u64).to_le_bytes());
        entries.extend((bytes.len() as u64).to_le_bytes());
        entries.extend((strings.len() as u32).to_le_bytes());
        entries.extend([0; 4]);
        strings.extend(name.as_bytes());
        strings.push(0);
        data.extend_from_slice(bytes);
    }
    let mut pfs = b"PFS0".to_vec();
    pfs.extend((files.len() as u32).to_le_bytes());
    pfs.extend((strings.len() as u32).to_le_bytes());
    pfs.extend([0; 4]);
    pfs.extend(entries);
    pfs.extend(strings);
    pfs.extend(data);
    let archive_size = ((0xe00 + pfs.len() + 0x1ff) & !0x1ff).max(0x1000);
    let mut archive = vec![0; archive_size];
    archive[0x200..0x204].copy_from_slice(b"NCA3");
    archive[0x205] = 4;
    archive[0x208..0x210].copy_from_slice(&(archive_size as u64).to_le_bytes());
    archive[0x210..0x218].copy_from_slice(&title.to_le_bytes());
    archive[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
    archive[0x244..0x248].copy_from_slice(&((archive_size / 0x200) as u32).to_le_bytes());
    archive[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
    archive[0x402..0x405].copy_from_slice(&[1, 2, 1]);
    archive[0xe00..0xe00 + pfs.len()].copy_from_slice(&pfs);
    archive[0x428..0x42c].copy_from_slice(&4096u32.to_le_bytes());
    archive[0x42c..0x430].copy_from_slice(&2u32.to_le_bytes());
    archive[0x438..0x440].copy_from_slice(&32u64.to_le_bytes());
    archive[0x440..0x448].copy_from_slice(&0x200u64.to_le_bytes());
    archive[0x448..0x450].copy_from_slice(&(pfs.len() as u64).to_le_bytes());
    let digest = Sha256::digest(&pfs);
    archive[0xc00..0xc20].copy_from_slice(&digest);
    let digest = Sha256::digest(&archive[0xc00..0xc20]);
    archive[0x408..0x428].copy_from_slice(&digest);
    let digest = Sha256::digest(&archive[0x400..0x600]);
    archive[0x280..0x2a0].copy_from_slice(&digest);
    archive
}
#[test]
fn shared_fonts_load_installed_bytes_and_ignore_partial_words() {
    let (_root, content) = installed();
    let memory = crate::tests::registry(0x1000000)
        .unwrap()
        .kernel
        .boot_memory
        .font
        .clone();
    let store = Arc::new(FontStore::new(content, memory.clone()));
    let mut font = session(Arc::new(SharedFontService::new(store, GuestTarget::Nx1)));
    let mut host = Host::default();
    for index in 0u32..6 {
        assert_eq!(
            call(&mut font, &mut host, 2, &index.to_le_bytes()).data,
            8i32.to_le_bytes()
        );
        assert_eq!(
            call(&mut font, &mut host, 3, &index.to_le_bytes()).data,
            (index * 16 + 8).to_le_bytes()
        );
        let mut actual = [0; 16];
        memory
            .pages()
            .read(u64::from(index) * 16, &mut actual)
            .unwrap();
        assert_eq!(&actual[..4], &0x18029a7fu32.to_le_bytes());
        assert_eq!(&actual[4..8], &(8u32 ^ 0x49621806).to_be_bytes());
        assert_eq!(&actual[8..12], &index.to_le_bytes());
        assert_eq!(&actual[12..], &0x12345678u32.to_le_bytes());
    }
    let mut tail = [1; 8];
    memory.pages().read(96, &mut tail).unwrap();
    assert_eq!(tail, [0; 8]);
}
#[test]
fn missing_fonts_export_readable_text_and_legacy_aliases() {
    let (root, content) = installed();
    std::fs::remove_file(font_archive(&root, "FontStandard")).unwrap();
    std::fs::remove_file(font_archive(&root, "FontKorean")).unwrap();
    std::fs::remove_file(font_archive(&root, "FontChineseSimplified")).unwrap();
    std::fs::remove_file(font_archive(&root, "FontChineseTraditional")).unwrap();
    std::fs::remove_file(font_archive(&root, "FontNintendoExtended")).unwrap();
    let (_registry, server, mut thread) = crate::application::tests::receiving_server();
    let memory = server.boot_memory().font.clone();
    let store = Arc::new(FontStore::new(content, memory.clone()));
    let mut font = session(Arc::new(SharedFontService::new(store, GuestTarget::Nx1)));
    let mut host = Host {
        receiving: Some(server.clone()),
        memory: vec![0; 0x10000],
        ..Host::default()
    };
    let reply = call_buffers(
        &mut font,
        &mut host,
        5,
        &[0; 8],
        &[],
        &[(0x100, 24), (0x200, 24), (0x300, 24)],
        &[],
        &[],
    );
    assert_eq!(reply.result, 0);
    assert_eq!(u32::from_le_bytes(reply.data[4..8].try_into().unwrap()), 6);
    let mut previous_end = 0;
    for index in 0..6u32 {
        let position = index as usize * 4;
        let kind = u32::from_le_bytes(
            host.memory[0x100 + position..0x104 + position]
                .try_into()
                .unwrap(),
        );
        let offset = u32::from_le_bytes(
            host.memory[0x200 + position..0x204 + position]
                .try_into()
                .unwrap(),
        );
        let size = u32::from_le_bytes(
            host.memory[0x300 + position..0x304 + position]
                .try_into()
                .unwrap(),
        );
        assert_eq!(kind, index);
        assert!(offset >= previous_end);
        let end = offset.checked_add(size).unwrap();
        assert!(u64::from(end) <= memory.pages().size());
        previous_end = end;
        assert_eq!(
            call(&mut font, &mut host, 2, &index.to_le_bytes()).data,
            size.to_le_bytes()
        );
        assert_eq!(
            call(&mut font, &mut host, 3, &index.to_le_bytes()).data,
            offset.to_le_bytes()
        );
        let mut bytes = vec![0; size as usize];
        memory.pages().read(u64::from(offset), &mut bytes).unwrap();
        let face = ttf_parser::Face::parse(&bytes, 0).unwrap();
        assert_eq!(face.units_per_em(), 1024);
        let characters: &[char] = match index {
            0 => &['A', 'é', 'Ω', 'Ж', 'あ', 'カ', '漢', '字', '₽', '\u{0363}'],
            1 => &['简', '体', '汉', '字', '骨', '令', '雨', '\u{2252}'],
            2 => &[
                'é', 'Ω', 'Ж', '\u{e78d}', '\u{e78e}', '\u{e78f}', '\u{e816}', '\u{e864}',
            ],
            3 => &[
                '繁', '體', '漢', '字', '骨', '\u{f001}', '\u{f002}', '\u{f6ee}', '\u{f6ef}',
            ],
            4 => &['가', '힣', '한', '글', '韓', '隙', '\u{f95f}', '⇍', '☺'],
            5 => &['\u{e000}', '\u{e001}', '\u{e020}', '\u{e06b}', '\u{e100}'],
            _ => unreachable!(),
        };
        for &character in characters {
            let glyph = face.glyph_index(character).unwrap();
            assert!(face.glyph_bounding_box(glyph).is_some(), "{character}");
        }
        if index == 2 || index == 4 {
            for control in '\u{0000}'..='\u{001f}' {
                let glyph = face.glyph_index(control).unwrap();
                assert!(face.glyph_bounding_box(glyph).is_none());
                assert_eq!(face.glyph_hor_advance(glyph), Some(341));
            }
        }
        if index == 3 {
            for control in ['\t', '\r'] {
                let glyph = face.glyph_index(control).unwrap();
                assert!(face.glyph_bounding_box(glyph).is_none());
                assert_eq!(face.glyph_hor_advance(glyph), Some(290));
            }
        }
    }
    let handle = call(&mut font, &mut host, 4, &[]).copy_handles[0];
    assert_eq!(call(&mut font, &mut host, 4, &[]).copy_handles, [handle]);
    server.close_handle(handle).unwrap();
    thread.finish().unwrap();
}

#[test]
fn unreadable_standard_archive_does_not_select_embedded_font() {
    let (root, content) = installed();
    let path = font_archive(&root, "FontStandard");
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(path).unwrap();
    let memory = crate::tests::registry(0x1000000)
        .unwrap()
        .kernel
        .boot_memory
        .font
        .clone();
    let store = Arc::new(FontStore::new(content, memory));
    let mut font = session(Arc::new(SharedFontService::new(store, GuestTarget::Nx1)));
    let result = crate::application::tests::call_outcome(
        &mut font,
        &mut Host::default(),
        2,
        &0u32.to_le_bytes(),
    );
    assert!(matches!(
        result,
        jinnxd_ipc::DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}

#[test]
fn font_capacity_error_keeps_complete_fonts_and_payload_prefix() {
    use jinnxd_kernel::{KernelError, MemoryPages, Permission, PreparationError};
    let (_root, content) = installed_with_words(205);
    let memory = Arc::new(SharedMemory::new(
        MemoryPages::new(0x1000).unwrap(),
        0,
        Permission::None,
        Permission::Read,
    ));
    let store = FontStore::new(content, memory.clone());
    let error = store.ensure().unwrap_err();
    assert!(matches!(error, ServiceFault::Native(error)
        if matches!(error.downcast_ref::<PreparationError>(), Some(PreparationError::Kernel(KernelError::InvalidMemoryRange)))));
    assert!(store.data.lock().unwrap().is_none());
    let mut actual = vec![0; 0x1000];
    memory.pages().read(0, &mut actual).unwrap();
    for index in 0..5u32 {
        let start = index as usize * (820 + 8);
        let font = &actual[start..];
        assert_eq!(&font[..4], &0x18029a7fu32.to_le_bytes());
        assert_eq!(&font[4..8], &(820u32 ^ 0x49621806).to_be_bytes());
        assert_eq!(&font[8..12], &index.to_le_bytes());
        let end = (start + 828).min(actual.len());
        for word in actual[start + 12..end].chunks_exact(4) {
            assert_eq!(word, 0x12345678u32.to_le_bytes());
        }
    }
}

#[test]
fn zero_font_capacity_is_lazy_and_type_write_precedes_failure() {
    let (root, content) = installed();
    let (title, filename) = font_title("FontStandard").unwrap();
    std::fs::write(
        font_archive(&root, "FontStandard"),
        archive(title, &[(filename, vec![0; 12])]),
    )
    .unwrap();
    let memory = crate::tests::registry(0x1000000)
        .unwrap()
        .kernel
        .boot_memory
        .font
        .clone();
    memory.pages().write(0, &[0xcc; 8]).unwrap();
    let mut font = session(Arc::new(SharedFontService::new(
        Arc::new(FontStore::new(content, memory.clone())),
        GuestTarget::Nx1,
    )));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    assert_eq!(
        call(&mut font, &mut host, 0, &99u32.to_le_bytes()).result,
        0
    );
    assert_eq!(
        call(&mut font, &mut host, 1, &99u32.to_le_bytes()).data,
        1i32.to_le_bytes()
    );
    assert_eq!(
        call_buffers(
            &mut font,
            &mut host,
            5,
            &[0; 8],
            &[],
            &[(0x100, 0), (0x200, 0), (0x300, 0)],
            &[],
            &[]
        )
        .data,
        [1, 0, 0, 0, 0, 0, 0, 0]
    );
    let mut unchanged = [0; 8];
    memory.pages().read(0, &mut unchanged).unwrap();
    assert_eq!(unchanged, [0xcc; 8]);
    let outcome = crate::application::tests::buffer_outcome(
        &mut font,
        &mut host,
        5,
        &[0; 8],
        &[],
        &[(0x100, 4), (0x200, 4), (0x300, 4)],
        &[],
        &[],
    );
    assert!(matches!(
        outcome,
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    assert_eq!(&host.memory[0x100..0x104], &[0; 4]);
    assert_eq!(&host.memory[0x200..0x204], &[0xcc; 4]);
    memory.pages().read(0, &mut unchanged).unwrap();
    assert_eq!(unchanged, [0; 8]);
}

#[test]
fn shared_font_exports_cached_receiving_boot_memory() {
    let (_root, content) = installed();
    let (_registry, server, mut thread) = crate::application::tests::receiving_server();
    let memory = server.boot_memory().font.clone();
    let store = Arc::new(FontStore::new(content, memory.clone()));
    let mut font = session(Arc::new(SharedFontService::new(store, GuestTarget::Nx1)));
    let mut host = Host {
        receiving: Some(server.clone()),
        ..Host::default()
    };
    let first = call(&mut font, &mut host, 4, &[]);
    assert_eq!(first.copy_handles.len(), 1);
    let handle = first.copy_handles[0];
    assert_eq!(call(&mut font, &mut host, 4, &[]).copy_handles, [handle]);
    let mut payload = [0; 8];
    memory.pages().read(8, &mut payload).unwrap();
    assert_eq!(&payload[4..], &0x12345678u32.to_le_bytes());
    server.close_handle(handle).unwrap();
    thread.finish().unwrap();
}

#[test]
fn font_copy_keeps_mapping_after_cached_receiver_handle_closes() {
    use crate::{
        application::{AccountStore, hle_factories, mii::MiiDatabase},
        filesystem::LoadedPrograms,
    };
    use guest_support::{GuestRuntime, request};
    use jinnxd_catalog::AddOnContentCatalog;
    use jinnxd_filesystem::{EmulatedStorage, SaveRepository};
    use jinnxd_ipc::{CmifAlignment, Message, ServiceObject, sm::ServiceName};
    use jinnxd_kernel::{KernelError, SvcCall};
    use jinnxd_memory::GuestMemory;

    // Record the source handle before the real IPC transport copies it into the
    // client, without exposing the service's private cache to production code.
    struct ObservedFont {
        inner: ServiceObject,
        exports: Arc<Mutex<Vec<(u64, u32)>>>,
    }
    impl Service for ObservedFont {
        fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
            self.inner.command(protocol, id)
        }
        fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
            let reply = self.inner.dispatch(context);
            if context.command_id == 4 && reply.fault.is_none() && reply.result == 0 {
                self.exports.lock().unwrap().push((
                    crate::receiving_host(context.host).unwrap().process_id(),
                    reply.copy_handles[0],
                ));
            }
            reply
        }
    }
    let (root, content) = installed();
    let runtime = Arc::new(GuestRuntime::new());
    let kernel = runtime.processes.lock().unwrap().kernel.clone();
    let store = Arc::new(FontStore::new(content, kernel.boot_memory.font.clone()));
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let repository = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&root.0).unwrap(),
    )));
    let mii = MiiDatabase::open(repository, 0).unwrap();
    let exports = Arc::new(Mutex::new(Vec::new()));
    let names = [ServiceName(*b"pl:u\0\0\0\0"), ServiceName(*b"pl:s\0\0\0\0")];
    for (name, factory) in hle_factories(
        kernel.scheduler.wake_handle(),
        accounts,
        Arc::new(LoadedPrograms::new(kernel)),
        Arc::new(Mutex::new(AddOnContentCatalog::default())),
        store,
        mii,
        false,
        GuestTarget::Nx1,
    ) {
        if names.contains(&name) {
            let observed = exports.clone();
            runtime
                .services
                .register_factory(
                    name,
                    Arc::new(move |context| {
                        let mut hosted = factory(context)?;
                        hosted.object = Arc::new(ObservedFont {
                            inner: hosted.object,
                            exports: observed.clone(),
                        });
                        Ok(hosted)
                    }),
                )
                .unwrap();
        }
    }
    let (client, thread) = runtime.client();
    let client_pid = client.identity().id;
    // Map the full 17 MiB block in the vacant tail of the client's address space.
    let address = client.memory().unwrap().layout().address_space.end - 0x2000000;
    let receiving = runtime.clone();
    runtime.execute(&client, thread, move |thread, sm| {
        let memory = thread.ipc_context().process.memory.clone();
        let mut previous_source = None;
        for name in names {
            let font = sm.get_service(thread, name)?;
            let mut copied = Vec::new();
            for _ in 0..2 {
                let bytes = request(thread, font, 4, &[], false)?;
                let message = Message::decode(&bytes).unwrap();
                let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
                assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
                assert_eq!(message.copy_handles().count(), 1);
                assert_eq!(message.move_handles().count(), 0);
                copied.push(message.copy_handles().next().unwrap());
            }
            assert_ne!(copied[0], copied[1]);
            let (server_pid, source) = {
                let mut observed = exports.lock().unwrap();
                assert_eq!(observed.len(), 2);
                assert_eq!(observed[0].1, observed[1].1);
                assert_eq!(observed[0].0, observed[1].0);
                let exported = observed.remove(0);
                observed.clear();
                exported
            };
            let server = receiving.common_server();
            assert_eq!(server.process_id(), server_pid);
            assert_ne!(server.process_id(), client_pid);
            assert_ne!(previous_source, Some(source));
            previous_source = Some(source);
            assert_eq!(
                thread
                    .call(SvcCall::MapSharedMemory {
                        handle: copied[0] as i32,
                        address,
                        size: 0x1100000,
                        permission: 1,
                    })?
                    .result,
                0
            );
            let mut actual = [0; 96];
            memory.read(address, &mut actual).unwrap();
            for index in 0..6u32 {
                let font = &actual[index as usize * 16..][..16];
                assert_eq!(&font[..4], &0x18029a7fu32.to_le_bytes());
                assert_eq!(&font[4..8], &(8u32 ^ 0x49621806).to_be_bytes());
                assert_eq!(&font[8..12], &index.to_le_bytes());
                assert_eq!(&font[12..], &0x12345678u32.to_le_bytes());
            }
            server.close_handle(source).unwrap();
            let mut retained = [0; 96];
            memory.read(address, &mut retained).unwrap();
            assert_eq!(retained, actual);
            assert_eq!(
                thread
                    .call(SvcCall::UnmapSharedMemory {
                        handle: copied[0] as i32,
                        address,
                        size: 0x1100000,
                    })?
                    .result,
                0
            );
            // The second copied handle can acquire a new client mapping even
            // after the receiver's cached handle has been removed.
            assert_eq!(
                thread
                    .call(SvcCall::MapSharedMemory {
                        handle: copied[1] as i32,
                        address,
                        size: 0x1100000,
                        permission: 1,
                    })?
                    .result,
                0
            );
            memory.read(address, &mut retained).unwrap();
            assert_eq!(retained, actual);
            assert_eq!(
                thread
                    .call(SvcCall::UnmapSharedMemory {
                        handle: copied[1] as i32,
                        address,
                        size: 0x1100000,
                    })?
                    .result,
                0
            );
            for handle in copied {
                assert_eq!(
                    thread
                        .call(SvcCall::CloseHandle {
                            handle: handle as i32
                        })?
                        .result,
                    0
                );
            }
            // CMIF close destroys the service session; closing only the raw client
            // handle leaves the receiving service session alive.
            let context = thread.ipc_context().clone();
            let mut close = [0; 0x100];
            close[..4].copy_from_slice(&2u32.to_le_bytes());
            memory.write(context.tls_address, &close).unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::SendSyncRequest {
                        handle: font as i32
                    })?
                    .result,
                u64::from(KernelError::PortRemoteClosed.result_code())
            );
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: font as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
}

#[test]
fn switch2_builtin_fonts_expose_plain_aligned_ttf_data() {
    use jinnxd_kernel::SvcCall;
    use jinnxd_memory::GuestMemory;

    let (root, content) = installed();
    for name in NAMES {
        let _ = std::fs::remove_file(font_archive(&root, name));
    }
    let (_registry, server, mut thread) = crate::application::tests::receiving_server();
    let store = Arc::new(FontStore::new(content, server.boot_memory().font.clone()));
    let nx1 = SharedFontService::new(store.clone(), GuestTarget::Nx1);
    assert!(nx1.command(Protocol::Cmif, 2000).is_none());
    assert!(nx1.command(Protocol::Cmif, 2010).is_none());

    let mut font = session(Arc::new(SharedFontService::new(store, GuestTarget::Nx2)));
    let mut host = Host {
        receiving: Some(server.clone()),
        ..Host::default()
    };

    let mut regions = Vec::new();
    for font_type in 0..6u8 {
        let reply = call(&mut font, &mut host, 2010, &[font_type, 0, 0, 0]);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.data.len(), 16);
        assert_eq!(&reply.data[..4], &1u32.to_le_bytes());
        let offset = u32::from_le_bytes(reply.data[8..12].try_into().unwrap());
        let size = u32::from_le_bytes(reply.data[12..16].try_into().unwrap());
        assert_eq!(offset % 0x1000, 0);
        assert!(size > 0);
        regions.push((offset, size));
    }
    let missing = call(&mut font, &mut host, 2010, &[6, 0, 0, 0]);
    assert_eq!(missing.result, 0);
    assert_eq!(missing.data, [0; 16]);

    let first = call(&mut font, &mut host, 2000, &[]);
    assert_eq!(first.result, 0);
    assert_eq!(first.copy_handles.len(), 1);
    let handle = first.copy_handles[0];
    let second = call(&mut font, &mut host, 2000, &[]);
    assert_eq!(second.copy_handles, [handle]);
    let total_size = u32::from_le_bytes(first.data.try_into().unwrap());
    assert_eq!(total_size % 0x1000, 0);

    let memory = thread.ipc_context().process.memory.clone();
    let address = memory.layout().address_space.end - 0x2000000;
    assert_eq!(
        thread
            .call(SvcCall::MapSharedMemory {
                handle: handle as i32,
                address,
                size: u64::from(total_size),
                permission: 1,
            })
            .unwrap()
            .result,
        0
    );
    for (offset, size) in regions {
        assert!(offset + size <= total_size);
        let mut ttf = vec![0; size as usize];
        memory.read(address + u64::from(offset), &mut ttf).unwrap();
        ttf_parser::Face::parse(&ttf, 0).unwrap();
    }
    assert_eq!(
        thread
            .call(SvcCall::UnmapSharedMemory {
                handle: handle as i32,
                address,
                size: u64::from(total_size),
            })
            .unwrap()
            .result,
        0
    );
    server.close_handle(handle).unwrap();
    thread.finish().unwrap();
}
