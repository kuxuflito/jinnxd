use super::*;
use jinnxd_shader::{TextureKey, spirv};
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
mod capture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/common/maxwell_graphics.rs"
    ));
}
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
mod system {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jinnxd-shader/tests/common/system_capture.rs"
    ));
}

/// A translation, with its record saved as the worker saves it once the
/// program is created.
fn translate<
    T: Serialize + DeserializeOwned + jinnxd_shader::spirv::CompiledShaderMetadata,
    F: FnOnce() -> Result<T>,
>(
    cache: &ShaderDiskCache,
    input: &CompilationInput,
    kind: &str,
    compile: F,
) -> Result<T> {
    let Translation { value, record, .. } =
        cache.translate(input, kind, TranslationStore::Regular(None), compile)?;
    if let Some(record) = record {
        cache.save_translated(record);
    }
    Ok(value)
}

fn config(name: &str) -> ShaderCacheConfig {
    ShaderCacheConfig::new(
        std::env::temp_dir().join(format!("jdx-cache-{}-{name}", std::process::id())),
        "game",
    )
}
/// The payload `store_binaries` writes for one one-byte binary.
fn binaries(byte: u8) -> Vec<u8> {
    encode_payload(&[serde_bytes_vec::Borrowed(&[byte])]).unwrap()
}
fn open(config: &ShaderCacheConfig, identity: &[u8], generator: u32) -> ShaderDiskCache {
    ShaderDiskCache::open_identity(
        config.clone(),
        identity,
        "vulkan_test",
        digest(b"host"),
        generator,
    )
    .unwrap()
}
#[test]
fn reopened_cache_rejects_torn_or_incompatible_binaries() {
    let config = config("records");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver-a", GENERATOR_VERSION);
    cache.store_binaries(b"first", &[vec![1, 2, 3]]);
    cache.flush().unwrap();
    let reopened = open(&config, b"driver-a", GENERATOR_VERSION);
    assert_eq!(reopened.binaries(b"first", 1), Some(vec![vec![1, 2, 3]]));
    assert!(reopened.binaries(b"first", 2).is_none());
    let reads = reopened.stats();
    assert_eq!((reads.binary_hits, reads.binary_misses), (1, 1));
    let dump_only = ShaderCacheConfig {
        persistent: false,
        ..config.clone()
    };
    let disabled = open(&dump_only, b"driver-a", GENERATOR_VERSION);
    assert!(disabled.binaries(b"first", 1).is_none());
    assert_eq!(disabled.stats().binary_misses, 0);
    let changed = open(&config, b"driver-b", GENERATOR_VERSION);
    assert!(changed.binaries(b"first", 1).is_none());
    fs::write(
        cache.binary.join(format!("{}.cache", digest(b"first"))),
        b"torn",
    )
    .unwrap();
    assert!(cache.binaries(b"first", 1).is_none());
    for n in 0u8..5 {
        cache.store_binaries(&[n], &[vec![n; 20]]);
    }
    cache.flush().unwrap();
    assert_eq!(fs::read_dir(&cache.binary).unwrap().count(), 5);
    fs::remove_dir_all(config.directory).unwrap();
}
#[test]
fn a_new_generator_translates_persisted_captures_again() {
    let config = config("generator");
    let _ = fs::remove_dir_all(&config.directory);
    let input = capture::minimal(system::host(32));
    let translations = std::cell::Cell::new(0);
    let translate = |generator| {
        let cache = open(&config, b"driver", generator);
        translate(&cache, &input, "graphics", || {
            translations.set(translations.get() + 1);
            jinnxd_shader::spirv::compile_graphics(&input).map_err(Error::GuestShader)
        })
        .unwrap();
        cache.stats().translation_hits
    };
    assert_eq!(translate(1), 0);
    assert_eq!(translate(1), 1);
    assert_eq!(translations.get(), 1);

    assert_eq!(translate(2), 0);
    assert_eq!(translations.get(), 2);
    assert_eq!(translate(2), 1);
    assert_eq!(translations.get(), 2);
    fs::remove_dir_all(config.directory).unwrap();
}
#[test]
fn cached_translation_keeps_failure_identity_without_probes() {
    use jinnxd_shader::{
        CompilationInput, CompileOptions, ComputeState, GENERATOR_VERSION, ResourceCapture,
        TextureState, TransformFeedback,
    };
    let config = config("resource-failure");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let record: serde_json::Value = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/shader-texture-advanced-spirv.jsonl"
    ))
    .lines()
    .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
    .find(|record| record["input"]["id"] == "advanced-sample-offset-constant")
    .unwrap();
    let code: Vec<u64> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect();
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 0,
    };
    let state = TextureState {
        dimension: rspirv::spirv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: rspirv::spirv::ImageFormat::Rgba8,
        normalized_coordinates: true,
    };
    let input = |state| {
        CompilationInput::compute(
            jinnxd_shader::StageCapture::compute(
                jinnxd_shader::ShaderIsa::Maxwell,
                &code,
                &[],
                ComputeState {
                    local_size: [1; 3],
                    local_memory_bytes: 0,
                    shared_memory_bytes: 0,
                },
                ResourceCapture::capture(
                    1,
                    false,
                    &[None; 18],
                    0,
                    0,
                    &[(key, state)],
                    TransformFeedback::Disabled,
                )
                .unwrap(),
            )
            .unwrap(),
            system::host(32),
            capture::policy(),
            CompileOptions {
                analyze_vertex_inputs: true,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap()
    };
    let original = input(state);
    let first_worker = original.clone().with_resource_query_journals();
    let translated = translate(&cache, &first_worker, "compute", || {
        jinnxd_shader::spirv::compile_compute(&first_worker).map_err(Error::GuestShader)
    })
    .unwrap();
    // Saving a successful canonical input must neither add speculative
    // length queries nor retain the worker's journal in the cache index.
    assert!(first_worker.failure_identity(&first_worker).is_some());
    let canonical = first_worker.specialization_only(&translated);
    assert!(
        canonical.stages()[0]
            .resources()
            .texture(TextureKey { handle: 123, ..key })
            .is_err()
    );
    assert!(first_worker.failure_identity(&first_worker).is_some());
    assert!(canonical.failure_identity(&canonical).is_some());
    cache.flush().unwrap();
    let worker = original.clone().with_resource_query_journals();
    // A speculative lookup must not prevent recording the selected cached program.
    assert!(
        worker.stages()[0]
            .resources()
            .texture(TextureKey { handle: 123, ..key })
            .is_err()
    );
    let _: jinnxd_shader::spirv::ComputeShader = translate(&cache, &worker, "compute", || {
        panic!("cached translation recompiled")
    })
    .unwrap();
    assert_eq!(cache.stats().translation_hits, 1);
    let failure = worker.failure_identity(&worker).unwrap();
    assert!(failure.matches_canonical(&original));
    assert!(!failure.matches_canonical(&input(TextureState {
        dimension: rspirv::spirv::Dim::DimBuffer,
        ..state
    })));
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn a_new_generator_keeps_binaries() {
    let config = config("generator-binaries");
    let _ = fs::remove_dir_all(&config.directory);
    let first = open(&config, b"driver", 1);
    first.store_binaries(b"spirv", &[vec![1]]);
    first.flush().unwrap();
    let next = open(&config, b"driver", 2);
    assert_eq!(next.binaries(b"spirv", 1), Some(vec![vec![1]]));
    fs::remove_dir_all(config.directory).unwrap();
}
#[test]
fn earlier_formats_are_removed_and_their_records_ignored() {
    let config = config("formats");
    let _ = fs::remove_dir_all(&config.directory);
    for name in ["v5", "notes"] {
        fs::create_dir_all(config.directory.join(name).join("title")).unwrap();
    }
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    assert!(!config.directory.join("v5").exists());
    assert!(config.directory.join("notes").exists());
    cache.store_binaries(b"key", &[vec![1]]);
    cache.flush().unwrap();
    let path = cache.binary.join(format!("{}.cache", digest(b"key")));
    let mut record = fs::read(&path).unwrap();
    record[8..12].copy_from_slice(&(FORMAT - 1).to_le_bytes());
    fs::write(&path, &record).unwrap();
    assert!(cache.binaries(b"key", 1).is_none());
    fs::remove_dir_all(config.directory).unwrap();
}

/// Binaries stored under keys no program has would stay on disk for good.
/// Their removal keeps the captures, which name the shaders a game used, and
/// does not hold up a cache that closes.
#[test]
fn unreadable_binaries_are_removed_and_captures_kept() {
    let config = config("unreadable-binaries");
    let _ = fs::remove_dir_all(&config.directory);
    let first = open(&config, b"driver", GENERATOR_VERSION);
    let key = serde_json::to_vec(&("graphics", 1)).unwrap();
    assert!(first.write(&first.translated, &key, b"[]"));
    first.flush().unwrap();
    let base = first.translated.parent().unwrap().to_path_buf();
    let capture = first.translated.join(format!("{}.cache", digest(&key)));
    let own = first.binary.parent().unwrap().join(UNREADABLE_BINARIES);
    let updated_driver = base.join(digest(b"updated driver"));
    let foreign = base.join("notes").join(UNREADABLE_BINARIES);
    for directory in [&own, &updated_driver.join(UNREADABLE_BINARIES), &foreign] {
        fs::create_dir_all(directory).unwrap();
        fs::write(directory.join("record.cache"), b"binary").unwrap();
    }
    drop(first);
    // Without the lease the writer removes nothing before its first record.
    let lease = fs::OpenOptions::new()
        .write(true)
        .open(base.join(".writer.lock"))
        .unwrap();
    lease.try_lock().unwrap();
    let closing = open(&config, b"driver", GENERATOR_VERSION);
    let storage = closing.storage.as_ref().unwrap();
    let pause = storage.pause_writer();
    closing.store_binaries(b"last", &[vec![1]]);
    pause.wait_entered();
    drop(lease);
    std::thread::scope(|scope| {
        scope.spawn(|| storage.close());
        while closing.write(&closing.binary, b"late", b"[]") {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(pause);
    });
    assert_eq!(closing.binaries(b"last", 1), Some(vec![vec![1]]));
    assert!(own.join("record.cache").exists());
    drop(closing);
    let next = open(&config, b"driver", GENERATOR_VERSION);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while own.exists() || updated_driver.exists() {
        assert!(std::time::Instant::now() < deadline, "binaries stay");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(next.binary.exists());
    drop(next);
    assert!(foreign.exists() && capture.exists());
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn full_title_cache_reopens_without_record_ceiling() {
    use jinnxd_shader::GENERATOR_VERSION;
    let config = config("full-title");
    let _ = fs::remove_dir_all(&config.directory);
    let input = |number: u32| {
        let mut state = capture::state();
        state.point_size_bits = (number as f32 + 1.0).to_bits();
        capture::group(
            system::host(32),
            capture::stage(Stage::Vertex, &[capture::EXIT], state.clone(), 0, 0),
            capture::stage(Stage::Fragment, &[capture::EXIT], state, 0, 0),
        )
    };
    let payload = encode_payload(&spirv::compile_graphics(&input(0)).unwrap()).unwrap();
    {
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        // All 4097 records must remain available after reopening the title.
        for number in 0..4097 {
            let key = serde_json::to_vec(&("graphics", input(number))).unwrap();
            assert!(cache.write(&cache.translated, &key, &payload));
            if number % 32 == 31 {
                cache.flush().unwrap();
            }
        }
        cache.flush().unwrap();
        assert_eq!(cache.stats().writes, 4097);
        assert_eq!(cache.stats().persistence_skipped, 0);
    }
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    assert_eq!(cache.captures_while(|| true).count(), 4097);
    let _: spirv::GraphicsProgram = translate(&cache, &input(4096), "graphics", || {
        panic!("persisted specialization was missed")
    })
    .unwrap();
    assert_eq!(cache.stats().translation_hits, 1);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn title_bytes_are_not_limited_by_persistence_queue_memory() {
    let config = config("title-bytes");
    let _ = fs::remove_dir_all(&config.directory);
    // Ten binary records of 14 MiB persist 140 MiB for one title.
    let binary = vec![7; 14 * 1024 * 1024];
    {
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        for number in 0..10u32 {
            cache.store_binaries(&number.to_le_bytes(), std::slice::from_ref(&binary));
            if number % 3 == 2 {
                cache.flush().unwrap();
            }
        }
        cache.flush().unwrap();
        let bytes: u64 = fs::read_dir(&cache.binary)
            .unwrap()
            .map(|entry| entry.unwrap().metadata().unwrap().len())
            .sum();
        assert!(bytes > 128 * 1024 * 1024);
        assert_eq!(cache.stats().writes, 10);
        assert_eq!(cache.stats().persistence_skipped, 0);
    }
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    assert_eq!(cache.binaries(&0u32.to_le_bytes(), 1).unwrap()[0], binary);
    assert_eq!(cache.binaries(&9u32.to_le_bytes(), 1).unwrap()[0], binary);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn generator_key_change_replaces_capture_after_publication() {
    let config = config("changed-key");
    let _ = fs::remove_dir_all(&config.directory);
    // Discovery stops at EXIT and drops the unused trailing code in the
    // replacement's canonical key.
    let input = capture::group(
        system::host(32),
        capture::stage(
            Stage::Vertex,
            &[capture::EXIT, capture::EXIT],
            capture::state(),
            0,
            0,
        ),
        capture::stage(
            Stage::Fragment,
            &[capture::EXIT, capture::EXIT],
            capture::state(),
            0,
            0,
        ),
    );
    let value = spirv::compile_graphics(&input).unwrap();
    let original = serde_json::to_vec(&("graphics", &input)).unwrap();
    let canonical = serde_json::to_vec(&("graphics", input.specialization_only(&value))).unwrap();
    assert_ne!(original, canonical);
    let cache = open(&config, b"driver", 1);
    let payload = encode_payload(&value).unwrap();
    assert!(cache.write(&cache.translated, &original, &payload));
    // Replacement is also coherent when the old record is still pending.
    let next = open(&config, b"driver", 2);
    let _: spirv::GraphicsProgram = translate(&next, &input, "graphics", || Ok(value)).unwrap();
    next.flush().unwrap();
    assert!(
        !next
            .translated
            .join(format!("{}.cache", digest(&original)))
            .exists()
    );
    assert!(
        next.translated
            .join(format!("{}.cache", digest(&canonical)))
            .exists()
    );
    assert_eq!(next.captures_while(|| true).count(), 1);
    let _: spirv::GraphicsProgram = translate(&next, &input, "graphics", || {
        panic!("stale key survived replacement")
    })
    .unwrap();
    assert_eq!(next.stats().translation_hits, 1);
    fs::remove_dir_all(config.directory).unwrap();
}

/// A capture made for a device before an update is read as the session's input, and the
/// earlier generator's record goes only once a readable record holds the program.
#[test]
fn captures_made_for_other_capabilities_are_read_for_the_device() {
    let config = config("other-capabilities");
    let _ = fs::remove_dir_all(&config.directory);
    let earlier_host = system::host(32);
    let mut host = earlier_host;
    host.linear_compute_lanes = !host.linear_compute_lanes;
    // Discovery stops at EXIT, so the new record's name is not the one of the input read.
    let words = &[capture::EXIT, capture::EXIT];
    let stage = |stage| capture::stage(stage, words, capture::state(), 0, 0);
    let input = capture::group(earlier_host, stage(Stage::Vertex), stage(Stage::Fragment));
    let read = |cache: &ShaderDiskCache, host| {
        let retarget = move |stored: CompilationInput| {
            let options = stored.options();
            stored.retarget(host, capture::policy(), options)
        };
        let captures = cache.session_captures_while(retarget, || true);
        captures.collect::<Vec<_>>()
    };
    let compile = |cache: &ShaderDiskCache, (input, replaced): SessionCapture| {
        let store = TranslationStore::Regular(replaced);
        let compile = || spirv::compile_graphics(&input).map_err(Error::GuestShader);
        let translation = cache.translate(&input, "graphics", store, compile).unwrap();
        if let Some(record) = translation.record {
            cache.save_translated(record);
        }
        cache.flush().unwrap();
    };
    let value = spirv::compile_graphics(&input).unwrap();
    let key = serde_json::to_vec(&("graphics", &input)).unwrap();
    let payload = encode_payload(&value).unwrap();
    let earlier = open(&config, b"driver", 1);
    assert!(earlier.write(&earlier.translated, &key, &payload));
    earlier.flush().unwrap();

    let cache = open(&config, b"driver", 2);
    let mut captures = read(&cache, host);
    assert_eq!(*captures[0].0.host(), host);
    compile(&cache, captures.remove(0));
    assert!(captures.is_empty());
    // The next start reads both records, and the new one then serves the earlier one's input.
    assert_eq!(cache.captures_while(|| true).count(), 2);
    for capture in read(&cache, host) {
        compile(&cache, capture);
    }
    assert_eq!(cache.captures_while(|| true).count(), 1);
    assert_eq!(read(&cache, host).len(), 1);

    // Another device reads the program too, and both keep their records.
    compile(&cache, read(&cache, earlier_host).remove(0));
    assert_eq!(read(&cache, host).len(), 1);
    assert_eq!(read(&cache, earlier_host).len(), 1);
    assert_eq!(cache.captures_while(|| true).count(), 2);

    // The next generator reads the program from the other device's record when its own is torn.
    let own = read(&cache, host).remove(0).0;
    let own = serde_json::to_vec(&("graphics", &own)).unwrap();
    let own = cache.translated.join(format!("{}.cache", digest(&own)));
    fs::write(own, b"torn").unwrap();
    let next = open(&config, b"driver", 3);
    assert_eq!(read(&next, host).len(), 1);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn stale_observation_cannot_remove_a_new_record() {
    let config = config("conditional-removal");
    let _ = fs::remove_dir_all(&config.directory);
    let first = open(&config, b"driver", 1);
    assert!(first.write(&first.translated, b"key", b"old"));
    first.flush().unwrap();
    let path = first.translated.join(format!("{}.cache", digest(b"key")));
    let (observed, _) = first.storage.as_ref().unwrap().read(&path);
    let next = open(&config, b"driver", 2);
    assert!(Arc::ptr_eq(
        first.storage.as_ref().unwrap(),
        next.storage.as_ref().unwrap()
    ));
    assert!(next.write(&next.translated, b"key", b"new"));
    next.flush().unwrap();
    first.storage.as_ref().unwrap().remove(&observed.unwrap());
    let stored = next.read(&next.translated, b"key").unwrap();
    assert_eq!((stored.generator, stored.payload), (2, b"new".to_vec()));
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn old_corrupt_handles_cannot_remove_identical_repairs() {
    let config = config("identical-repair");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let input = capture::minimal(system::host(32));
    let key = serde_json::to_vec(&("graphics", &input)).unwrap();
    let payload = encode_payload(&jinnxd_shader::spirv::compile_graphics(&input).unwrap()).unwrap();
    let path = cache.translated.join(format!("{}.cache", digest(&key)));
    for startup in [false, true] {
        let mut corrupt = record::encode(&Record {
            generator: GENERATOR_VERSION,
            key: key.clone(),
            payload: payload.clone(),
        })
        .unwrap();
        *corrupt.last_mut().unwrap() ^= 1;
        fs::write(&path, corrupt).unwrap();
        let mut old = cache.storage.as_ref().unwrap().open_file(&path).unwrap();
        assert!(cache.write(&cache.translated, &key, &payload));
        cache.flush().unwrap();
        // Finish either checksum path through the old open file after the
        // identical valid repair has published and left the pending queue.
        let observed = if startup {
            let (observed, capture) = record::read_capture(&mut old);
            assert!(capture.is_none());
            observed.unwrap()
        } else {
            let (observed, parsed) = record::read(&mut old);
            assert!(parsed.is_none());
            observed.unwrap()
        };
        drop(old);
        cache.storage.as_ref().unwrap().remove(&storage::Removal {
            path: path.clone(),
            version: observed,
        });
        assert_eq!(
            cache.read(&cache.translated, &key).unwrap().payload,
            payload
        );
        assert_eq!(cache.captures_while(|| true).count(), 1);
    }
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn a_paused_writer_admits_a_burst_and_persists_it_all() {
    // A burst is admitted while the writer is paused, then every record persists.
    let config = config("unbounded-admission");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let input = capture::minimal(system::host(32));
    let value = jinnxd_shader::spirv::compile_graphics(&input).unwrap();
    // Initialize candidate metadata before pausing the optional writer.
    let mut probe = index::Probe::new("graphics", &input);
    assert!(
        cache
            .storage
            .as_ref()
            .unwrap()
            .candidates(&mut probe)
            .is_empty()
    );
    cache.store_binaries(b"existing", &[vec![42]]);
    cache.flush().unwrap();
    let pause = cache.storage.as_ref().unwrap().pause_writer();
    cache.store_binaries(b"paused", &[vec![1]]);
    pause.wait_entered();
    // Queue 1000 small records and 80 one-MiB records while the writer is paused.
    let large = vec![3; 1024 * 1024];
    for number in 0..1000u32 {
        cache.store_binaries(&number.to_le_bytes(), &[vec![2]]);
    }
    for number in 0..80u32 {
        cache.store_binaries(&(1000 + number).to_le_bytes(), std::slice::from_ref(&large));
    }
    assert_eq!(cache.stats().persistence_skipped, 0);
    assert_eq!(cache.binaries(b"existing", 1), Some(vec![vec![42]]));
    let _: jinnxd_shader::spirv::GraphicsProgram =
        translate(&cache, &input, "graphics", || Ok(value)).unwrap();
    assert_eq!(cache.stats().misses, 1);
    drop(pause);
    cache.flush().unwrap();
    assert_eq!(cache.stats().writes, 1 + 1 + 1000 + 80 + 1);
    assert_eq!(cache.stats().persistence_skipped, 0);
    drop(cache);
    let reopened = open(&config, b"driver", GENERATOR_VERSION);
    assert_eq!(
        reopened.binaries(&999u32.to_le_bytes(), 1),
        Some(vec![vec![2]])
    );
    assert_eq!(
        reopened.binaries(&1079u32.to_le_bytes(), 1),
        Some(vec![large])
    );
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn writer_failure_keeps_results_and_makes_flush_fail() {
    let config = config("write-failure");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let input = capture::minimal(system::host(32));
    let value = jinnxd_shader::spirv::compile_graphics(&input).unwrap();
    fs::remove_dir_all(&cache.translated).unwrap();
    let _: jinnxd_shader::spirv::GraphicsProgram =
        translate(&cache, &input, "graphics", || Ok(value)).unwrap();
    assert!(cache.flush().is_err());
    assert_eq!(cache.stats().persistence_errors, 1);
    assert_eq!(cache.stats().writes, 0);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn concurrent_close_drains_writes_and_rejects_admission() {
    let config = config("concurrent-close");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = Arc::new(open(&config, b"driver", GENERATOR_VERSION));
    cache.store_binaries(b"initial", &[vec![7]]);
    cache.flush().unwrap();
    let pause = cache.storage.as_ref().unwrap().pause_writer();
    cache.store_binaries(b"first", &[vec![1]]);
    pause.wait_entered();
    let reader = cache.clone();
    let reading = std::thread::spawn(move || {
        for _ in 0..100 {
            assert_eq!(reader.binaries(b"initial", 1), Some(vec![vec![7]]));
        }
    });
    for number in 0..32u32 {
        assert!(cache.write(&cache.binary, &number.to_le_bytes(), &binaries(8)));
    }
    let close_a = cache.storage.as_ref().unwrap().clone();
    let close_b = close_a.clone();
    let first = std::thread::spawn(move || close_a.close());
    let second = std::thread::spawn(move || close_b.close());
    reading.join().unwrap();
    drop(pause);
    first.join().unwrap();
    second.join().unwrap();
    cache.flush().unwrap();
    assert_eq!(cache.stats().writes, 34);
    assert!(!cache.write(&cache.binary, b"after-close", b"[[9]]"));
    assert_eq!(cache.binaries(&31u32.to_le_bytes(), 1), Some(vec![vec![8]]));
    drop(cache);
    let reopened = open(&config, b"driver", GENERATOR_VERSION);
    assert_eq!(
        reopened.binaries(&31u32.to_le_bytes(), 1),
        Some(vec![vec![8]])
    );
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn reopen_waits_for_the_last_owners_draining_writer() {
    let config = config("draining-reopen");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let pause = cache.storage.as_ref().unwrap().pause_writer();
    cache.store_binaries(b"draining", &[vec![23]]);
    pause.wait_entered();
    let owner = Arc::downgrade(cache.storage.as_ref().unwrap());
    let dropping = std::thread::spawn(move || drop(cache));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while owner.strong_count() != 0 {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    let reopening = config.clone();
    let (ready, opened) = std::sync::mpsc::channel();
    let opening = std::thread::spawn(move || {
        let cache = open(&reopening, b"driver", GENERATOR_VERSION);
        ready.send(cache).unwrap();
    });
    assert!(
        opened
            .recv_timeout(std::time::Duration::from_millis(100))
            .is_err()
    );
    drop(pause);
    dropping.join().unwrap();
    let reopened = opened
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    opening.join().unwrap();
    assert_eq!(reopened.binaries(b"draining", 1), Some(vec![vec![23]]));
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn recovery_removes_abandoned_files_and_keeps_live_writers() {
    let config = config("temporary-recovery");
    let _ = fs::remove_dir_all(&config.directory);
    let translated = {
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        cache.translated.clone()
    };
    let abandoned = translated.join(format!(".{}-123.tmp", std::process::id()));
    fs::write(&abandoned, b"partial").unwrap();
    let notes = translated.join("notes.tmp");
    fs::write(&notes, b"diagnostics").unwrap();
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    assert!(!abandoned.exists());
    assert!(notes.exists());
    // Reopening a live owner never runs temporary recovery again.
    fs::write(&abandoned, b"current writer").unwrap();
    let other = open(&config, b"another-device", GENERATOR_VERSION);
    assert!(Arc::ptr_eq(
        cache.storage.as_ref().unwrap(),
        other.storage.as_ref().unwrap()
    ));
    assert!(abandoned.exists());
    cache.store_binaries(b"existing", &[vec![4]]);
    cache.flush().unwrap();
    drop((cache, other));
    // An independently opened lease models another live writer. This
    // process reads records, but cannot clean or replace the owner's files.
    let lease = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(translated.parent().unwrap().join(".writer.lock"))
        .unwrap();
    lease.try_lock().unwrap();
    let reader = open(&config, b"driver", GENERATOR_VERSION);
    assert!(abandoned.exists());
    assert_eq!(reader.binaries(b"existing", 1), Some(vec![vec![4]]));
    let existing = reader.binary.join(format!("{}.cache", digest(b"existing")));
    let (observed, _) = reader.storage.as_ref().unwrap().read(&existing);
    // The foreign lease holder publishes the same content as a distinct file.
    // Its old observation must remain stale when our writer gains the lease.
    let replacement = reader.binary.join("foreign-repair");
    let identical = record::encode(&Record {
        generator: GENERATOR_VERSION,
        key: b"existing".to_vec(),
        payload: binaries(4),
    })
    .unwrap();
    fs::write(&replacement, identical).unwrap();
    fs::rename(&replacement, &existing).unwrap();
    assert!(reader.write(&reader.binary, b"read-only", b"[[1]]"));
    reader.flush().unwrap();
    assert_eq!(reader.stats().persistence_skipped, 1);
    drop(lease);
    reader.store_binaries(b"after-release", &[vec![5]]);
    reader.flush().unwrap();
    assert!(!abandoned.exists());
    reader.storage.as_ref().unwrap().remove(&observed.unwrap());
    assert_eq!(reader.binaries(b"existing", 1), Some(vec![vec![4]]));
    assert_eq!(reader.binaries(b"after-release", 1), Some(vec![vec![5]]));
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn startup_is_lazy_and_cancels_while_skipping_corrupt_records() {
    let config = config("startup-cancel");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let valid = capture::minimal(system::host(32));
    let key = serde_json::to_vec(&("graphics", &valid)).unwrap();
    assert!(cache.write(&cache.translated, &key, b"ignored startup payload"));
    cache.flush().unwrap();
    let path = cache.translated.join(format!("{}.cache", digest(&key)));
    for number in 0..100 {
        fs::write(cache.translated.join(format!("{number}.cache")), b"torn").unwrap();
    }
    let checks = Arc::new(AtomicU64::new(0));
    let cancelled = checks.clone();
    let mut records = cache.captures_while(move || cancelled.fetch_add(1, Ordering::Relaxed) == 0);
    // Creating a cursor has read no record. Removal before first next()
    // means no capture can have been eagerly retained.
    fs::remove_file(&path).unwrap();
    assert_eq!(checks.load(Ordering::Relaxed), 0);
    assert!(records.next().is_none());
    assert_eq!(checks.load(Ordering::Relaxed), 2);
    assert!(fs::read_dir(&cache.translated).unwrap().count() >= 99);
    fs::remove_dir_all(config.directory).unwrap();
}

/// A 70 MiB binary record is persisted and read back.
#[test]
fn large_binary_records_persist_and_read_back() {
    let config = config("large-record");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let large = vec![0xa5; 70 << 20];
    cache.store_binaries(b"large", std::slice::from_ref(&large));
    cache.flush().unwrap();
    assert_eq!(cache.stats().persistence_skipped, 0);
    assert_eq!(cache.stats().writes, 1);
    drop(cache);
    let reopened = open(&config, b"driver", GENERATOR_VERSION);
    assert_eq!(reopened.binaries(b"large", 1), Some(vec![large]));
    fs::remove_dir_all(config.directory).unwrap();
}

fn graphics_state_capture(graphics: jinnxd_shader::GraphicsState) -> CompilationInput {
    use jinnxd_shader::Stage;
    capture::group(
        system::host(32),
        capture::stage(Stage::Vertex, &[capture::EXIT], graphics.clone(), 0, 0),
        capture::stage(
            Stage::Fragment,
            &[
                capture::mov(0, 1f32.to_bits()),
                capture::mov(1, 0),
                capture::mov(2, 0),
                capture::mov(3, 0.5f32.to_bits()),
                capture::EXIT,
            ],
            graphics,
            15,
            0,
        ),
    )
}

#[test]
fn reopened_cache_reuses_disabled_alpha_test_state() {
    use jinnxd_shader::AlphaTest;
    let config = config("disabled-alpha-state");
    let _ = fs::remove_dir_all(&config.directory);
    let original = graphics_state_capture(capture::state());
    {
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        translate(&cache, &original, "graphics", || {
            spirv::compile_graphics(&original).map_err(Error::GuestShader)
        })
        .unwrap();
        cache.flush().unwrap();
    }
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let mut disabled = capture::state();
    disabled.alpha_to_coverage_dither = true;
    disabled.alpha_test_reference_bits = 0.75f32.to_bits();
    let disabled = graphics_state_capture(disabled);
    let _: spirv::GraphicsProgram = translate(&cache, &disabled, "graphics", || {
        panic!("persisted disabled-state specialization recompiled")
    })
    .unwrap();
    assert_eq!(cache.stats().translation_hits, 1);
    let compilations = std::cell::Cell::new(0);
    for reference in [0.25f32, 0.75] {
        let mut active = capture::state();
        active.alpha_test = AlphaTest::Greater;
        active.alpha_test_reference_bits = reference.to_bits();
        let active = graphics_state_capture(active);
        translate(&cache, &active, "graphics", || {
            compilations.set(compilations.get() + 1);
            spirv::compile_graphics(&active).map_err(Error::GuestShader)
        })
        .unwrap();
    }
    assert_eq!(
        compilations.get(),
        2,
        "active reference variants must not collide"
    );
    cache.flush().unwrap();
    drop(cache);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    // A disabled alpha test with the reference of a persisted active variant selects the
    // original translation.
    let mut disabled = capture::state();
    disabled.alpha_test_reference_bits = 0.25f32.to_bits();
    let disabled = graphics_state_capture(disabled);
    let _: spirv::GraphicsProgram = translate(&cache, &disabled, "graphics", || {
        panic!("disabled alpha test state missed after reopening multiple variants")
    })
    .unwrap();
    assert_eq!(cache.stats().translation_hits, 1);
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn reopened_cache_ignores_unused_state_but_keys_point_size() {
    use jinnxd_shader::{InputTopology, TessellationPatch, TessellationSpacing};
    let config = config("unused-graphics-state");
    let _ = fs::remove_dir_all(&config.directory);
    let original = graphics_state_capture(capture::state());
    {
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        translate(&cache, &original, "graphics", || {
            spirv::compile_graphics(&original).map_err(Error::GuestShader)
        })
        .unwrap();
        cache.flush().unwrap();
    }
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let mut unused = capture::state();
    unused.topology = InputTopology::Lines;
    unused.tessellation.patch = TessellationPatch::Quads;
    unused.tessellation.spacing = TessellationSpacing::FractionalEven;
    unused.tessellation.counter_clockwise = true;
    unused.constant_buffer_draw_parameters = true;
    unused.program_point_size = true;
    let unused = graphics_state_capture(unused);
    let _: spirv::GraphicsProgram = translate(&cache, &unused, "graphics", || {
        panic!("unqueried graphics fields missed the persisted translation")
    })
    .unwrap();
    let compilations = std::cell::Cell::new(0);
    let mut point_size = capture::state();
    point_size.point_size_bits = 4f32.to_bits();
    let point_size = graphics_state_capture(point_size);
    translate(&cache, &point_size, "graphics", || {
        compilations.set(compilations.get() + 1);
        spirv::compile_graphics(&point_size).map_err(Error::GuestShader)
    })
    .unwrap();
    assert_eq!(cache.stats().translation_hits, 1);
    assert_eq!(
        compilations.get(),
        1,
        "baked vertex PointSize must stay distinct"
    );
    cache.flush().unwrap();
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn reopened_cache_keys_normalization_only_when_queried() {
    use jinnxd_shader::{GENERATOR_VERSION, TextureState};
    use rspirv::spirv::{Dim, ImageFormat};
    #[expect(
        dead_code,
        reason = "shared capture helpers are imported by tests that use only part of their API"
    )]
    mod textures {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../jinnxd-shader/tests/common/texture_capture.rs"
        ));
    }
    // Existing production texture fixtures keep the texture operation alive with STS.
    let observe = (0x3bd6u64 << 50) | (4 << 48) | (255 << 8) | (7 << 16) | 4;
    let fetch = (0x3700u64 << 50) | (1 << 31) | (1 << 8) | (255 << 20) | (7 << 16) | 4;
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (1 << 8) | (7 << 16) | 4;
    for (name, instruction, dimension, queried) in [
        ("fetch-normalization", fetch, Dim::DimBuffer, false),
        ("sample-normalization", sample, Dim::Dim2D, true),
    ] {
        let config = config(name);
        let _ = fs::remove_dir_all(&config.directory);
        let input = |normalized_coordinates| {
            textures::captured(
                system::host(32),
                &[0, instruction, observe, capture::EXIT],
                &[(
                    TextureKey {
                        constant_buffer_slot: -1,
                        handle: 0,
                    },
                    TextureState {
                        dimension,
                        array: false,
                        multisample: false,
                        shadow: false,
                        format: ImageFormat::R32f,
                        normalized_coordinates,
                    },
                )],
                16,
            )
        };
        let original = input(true);
        {
            let cache = open(&config, b"driver", GENERATOR_VERSION);
            let translated = translate(&cache, &original, "compute", || {
                spirv::compile_compute(&original).map_err(Error::GuestShader)
            })
            .unwrap();
            assert_eq!(translated.metadata().textures.len(), 1);
            assert_eq!(
                translated.metadata().textures[0]
                    .usage
                    .queries_coordinate_normalization,
                queried
            );
            cache.flush().unwrap();
        }
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        let changed = input(false);
        let compilations = std::cell::Cell::new(0);
        translate(&cache, &changed, "compute", || {
            compilations.set(compilations.get() + 1);
            spirv::compile_compute(&changed).map_err(Error::GuestShader)
        })
        .unwrap();
        assert_eq!(
            compilations.get(),
            usize::from(queried),
            "only consumed coordinate normalization may compile another variant"
        );
        assert_eq!(cache.stats().translation_hits, u64::from(!queried));
        cache.flush().unwrap();
        drop(cache);
        fs::remove_dir_all(config.directory).unwrap();
    }
}

#[test]
fn reopened_cache_keeps_consumed_graphics_dependencies() {
    for converted in [false, true] {
        for geometry in [false, true] {
            let name = format!("used-dependency-{geometry}-{converted}");
            let config = config(&name);
            let _ = fs::remove_dir_all(&config.directory);
            let mut record: serde_json::Value = if geometry {
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../tests/fixtures/shader-graphics-transforms-spirv.jsonl"
                ))
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .find(|record| record["input"]["id"] == "vtg-geometry-triangle")
                .unwrap()
            } else {
                serde_json::from_str(
                    include_str!(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../../tests/fixtures/shader-feedback-emulated-spirv.jsonl"
                    ))
                    .trim(),
                )
                .unwrap()
            };
            record["input"]["geometry_as_compute"] = converted.into();
            record["input"]["vertex_as_compute"] = converted.into();
            let mut host = system::host(32);
            host.transform_feedback = false;
            let mut input = |changed| {
                if geometry {
                    record["input"]["topology"] = if changed { 1 } else { 3 }.into();
                } else {
                    record["input"]["constant_buffer_draw_parameters"] = changed.into();
                }
                capture::recorded(&record["input"], host)
            };
            let original = input(false);
            {
                let cache = open(&config, b"driver", GENERATOR_VERSION);
                translate(&cache, &original, "graphics", || {
                    spirv::compile_graphics(&original).map_err(Error::GuestShader)
                })
                .unwrap();
                cache.flush().unwrap();
            }
            let cache = open(&config, b"driver", GENERATOR_VERSION);
            let changed = input(true);
            let compilations = std::cell::Cell::new(0);
            translate(&cache, &changed, "graphics", || {
                compilations.set(compilations.get() + 1);
                spirv::compile_graphics(&changed).map_err(Error::GuestShader)
            })
            .unwrap();
            assert_eq!(
                compilations.get(),
                1,
                "consulted geometry topology/draw parameters must not collide, converted={converted}"
            );
            assert_eq!(cache.stats().translation_hits, 0);
            cache.flush().unwrap();
            drop(cache);
            fs::remove_dir_all(config.directory).unwrap();
        }
    }
}

#[test]
fn cold_specialization_reads_and_decodes_record_once() {
    let config = config("cold-success-footprint");
    let _ = fs::remove_dir_all(&config.directory);
    let original = graphics_state_capture(capture::state());
    {
        let cache = open(&config, b"driver", GENERATOR_VERSION);
        translate(&cache, &original, "graphics", || {
            spirv::compile_graphics(&original).map_err(Error::GuestShader)
        })
        .unwrap();
        cache.flush().unwrap();
    }
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let storage = cache.storage.as_ref().unwrap();
    let mut equivalent = capture::state();
    equivalent.alpha_test_reference_bits = 0.75f32.to_bits();
    let equivalent = graphics_state_capture(equivalent);
    let decodes = std::cell::Cell::new(0);
    let _: spirv::GraphicsProgram = cache
        .translate_with_decoder(
            &equivalent,
            "graphics",
            TranslationStore::Regular(None),
            || panic!("cold equivalent state recompiled"),
            |payload| {
                decodes.set(decodes.get() + 1);
                decode_payload::<spirv::GraphicsProgram>(payload)
            },
        )
        .unwrap()
        .value;
    assert_eq!(
        storage.record_reads(),
        1,
        "the selected cold record must not be reread after building its footprint"
    );
    assert_eq!(decodes.get(), 1);
    let candidate = storage
        .candidates(&mut index::Probe::new("graphics", &equivalent))
        .pop()
        .unwrap();
    assert!(storage.specialization(&candidate).is_some());
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn success_footprints_skip_rejected_payload_reads() {
    use jinnxd_shader::AlphaTest;
    let config = config("pending-success-footprint");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let storage = cache.storage.as_ref().unwrap();
    let pause = storage.pause_writer();
    let original = graphics_state_capture(capture::state());
    translate(&cache, &original, "graphics", || {
        spirv::compile_graphics(&original).map_err(Error::GuestShader)
    })
    .unwrap();
    pause.wait_entered();
    let mut tested = capture::state();
    tested.alpha_test = AlphaTest::Greater;
    tested.alpha_test_reference_bits = 0.25f32.to_bits();
    let tested = graphics_state_capture(tested);
    let reads = storage.record_reads();
    translate(&cache, &tested, "graphics", || {
        spirv::compile_graphics(&tested).map_err(Error::GuestShader)
    })
    .unwrap();
    assert_eq!(
        storage.record_reads(),
        reads,
        "known rejected pending state must not read the first shader payload"
    );
    let mut equivalent = capture::state();
    equivalent.alpha_to_coverage_dither = true;
    let equivalent = graphics_state_capture(equivalent);
    let check = || {
        let reads = storage.record_reads();
        let decodes = std::cell::Cell::new(0);
        for input in [&equivalent, &tested, &equivalent, &tested] {
            let _: spirv::GraphicsProgram = cache
                .translate_with_decoder(
                    input,
                    "graphics",
                    TranslationStore::Regular(None),
                    || panic!("retained specialization missed"),
                    |payload| {
                        decodes.set(decodes.get() + 1);
                        decode_payload::<spirv::GraphicsProgram>(payload)
                    },
                )
                .unwrap()
                .value;
        }
        assert_eq!(
            storage.record_reads() - reads,
            4,
            "only selected payloads may be read"
        );
        assert_eq!(decodes.get(), 4, "only selected payloads may be decoded");
    };
    check();
    drop(pause);
    cache.flush().unwrap();
    check();
    assert_eq!(cache.stats().translation_hits, 8);
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn repaired_records_do_not_inherit_reader_footprints() {
    let config = config("repaired-success-footprint");
    let _ = fs::remove_dir_all(&config.directory);
    let input = graphics_state_capture(capture::state());
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    translate(&cache, &input, "graphics", || {
        spirv::compile_graphics(&input).map_err(Error::GuestShader)
    })
    .unwrap();
    cache.flush().unwrap();
    let storage = cache.storage.as_ref().unwrap();
    let old = storage
        .candidates(&mut index::Probe::new("graphics", &input))
        .pop()
        .unwrap();
    let footprint = storage.specialization(&old).unwrap().clone();
    let weak = Arc::downgrade(&footprint);
    let path = cache.translated.join(&old.name);
    let (observed, record) = storage.read(&path);
    let observed = observed.unwrap();
    let record = record.unwrap();
    storage.remove(&observed);
    assert!(!path.exists());
    assert!(
        weak.upgrade().is_some(),
        "an in-flight candidate owns its footprint after index removal"
    );
    // The repaired record is byte-identical, but its publication/index entry is new.
    assert!(cache.write(&cache.translated, &record.key, &record.payload));
    cache.flush().unwrap();
    let repaired = storage
        .candidates(&mut index::Probe::new("graphics", &input))
        .pop()
        .unwrap();
    assert!(storage.specialization(&repaired).is_none());
    storage.prime(&old, &observed, footprint.clone());
    let current = storage
        .candidates(&mut index::Probe::new("graphics", &input))
        .pop()
        .unwrap();
    assert!(
        storage.specialization(&current).is_none(),
        "an old reader must not prime a replacement, even with identical content"
    );
    storage.remove(&observed);
    assert!(
        path.exists(),
        "old removal authority must not delete the repair"
    );
    let _: spirv::GraphicsProgram = translate(&cache, &input, "graphics", || {
        panic!("repaired record did not load")
    })
    .unwrap();
    let current = storage
        .candidates(&mut index::Probe::new("graphics", &input))
        .pop()
        .unwrap();
    assert!(storage.specialization(&current).is_some());
    drop((old, footprint));
    // Flush publishes records; joining also releases the writer's last job Arc.
    storage.close();
    assert!(
        weak.upgrade().is_none(),
        "replacement must not retain the old footprint"
    );
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}

/// A program is created at the next start with the module of each stage that has its code, as
/// stages that differ only in constant data share their translation record.
#[test]
fn replaced_stages_keep_their_modules_after_reopening() {
    use crate::compute::{GuestStage, StageModules, StageReplacements, TranslatedProgram};
    let config = config("replaced-stages");
    let _ = fs::remove_dir_all(&config.directory);
    let modules: std::collections::HashMap<_, _> = [1, 2]
        .map(|index| {
            let module = jinnxd_shader::StageModule {
                stage: Stage::Fragment,
                name: "mod/fragment.spv".into(),
                words: Arc::from([index]),
            };
            ([index as u8; 32], module)
        })
        .into();
    // Discovery stops at EXIT, so the capture holds a word its translation does not read.
    let words = &[capture::EXIT, capture::EXIT];
    let stage = |stage| capture::stage(stage, words, capture::state(), 0, 0);
    let host = system::host(32);
    let input = capture::group(host, stage(Stage::Vertex), stage(Stage::Fragment));
    let translated =
        TranslatedProgram::Graphics(Arc::new(spirv::compile_graphics(&input).unwrap()));
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let replacements: Vec<_> = modules
        .iter()
        .map(|(&hash, module)| {
            let guest = |stage, hash, module| GuestStage {
                stage,
                hash,
                module,
            };
            let stages = [
                guest(Stage::Vertex, [0; 32], None),
                guest(Stage::Fragment, hash, Some(module.clone())),
            ];
            StageReplacements::new(stages, Default::default())
        })
        .collect();
    for replacements in &replacements {
        let saved = cache.prepare_translated(&input, &translated, Some(replacements));
        cache.save_translated(saved.unwrap());
    }
    cache.flush().unwrap();
    drop(cache);

    let reopened = open(&config, b"another driver", GENERATOR_VERSION + 1);
    let captures = reopened.session_captures_while(Some, || true);
    let programs: Vec<_> = captures.map(|(input, _)| input).collect();
    assert_eq!(programs.len(), 1);
    let read = |modules| {
        let modules = StageModules {
            modules,
            outcomes: Default::default(),
        };
        replaced_stages::ReplacedStages::read(&reopened, modules).of_program(&programs[0])
    };
    let loaded = read(modules);
    assert_eq!(loaded.len(), 2);
    for expected in &replacements {
        let same = |loaded| StageReplacements::same_modules(Some(loaded), Some(expected));
        assert!(loaded.iter().any(same));
    }
    assert!(read(Default::default()).is_empty());
    drop(reopened);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn inline_records_deduplicate_and_repair_corrupt_payloads() {
    let config = config("inline-record-dedupe");
    let _ = fs::remove_dir_all(&config.directory);
    let input = capture::minimal(system::host(32));
    let output = Arc::new(spirv::compile_graphics(&input).unwrap());
    let translated = super::super::TranslatedProgram::Graphics(output.clone());
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let pause = cache.storage.as_ref().unwrap().pause_writer();
    cache.save_translated(cache.prepare_translated(&input, &translated, None).unwrap());
    pause.wait_entered();
    cache.save_translated(cache.prepare_translated(&input, &translated, None).unwrap());
    assert_eq!(
        cache.storage.as_ref().unwrap().pending_records(),
        1,
        "same canonical queued record must not enter twice"
    );
    assert_eq!(
        cache.stats().misses,
        0,
        "storing already-translated output must not probe translation"
    );
    drop(pause);
    cache.flush().unwrap();
    assert_eq!(cache.stats().writes, 1);
    cache.save_translated(cache.prepare_translated(&input, &translated, None).unwrap());
    cache.flush().unwrap();
    assert_eq!(
        cache.stats().writes,
        1,
        "stored canonical record must not be physically written again"
    );
    assert_eq!(cache.stats().persistence_skipped, 0);
    let files = fs::read_dir(&cache.translated)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    assert_eq!(files.len(), 1);
    fs::write(&files[0], b"torn").unwrap();
    cache.save_translated(cache.prepare_translated(&input, &translated, None).unwrap());
    cache.flush().unwrap();
    assert_eq!(
        cache.stats().writes,
        2,
        "a torn record must be replaced rather than treated as a duplicate"
    );
    drop(cache);
    let reopened = open(&config, b"driver", GENERATOR_VERSION);
    let loaded: spirv::GraphicsProgram = translate(&reopened, &input, "graphics", || {
        panic!("fresh session retranslated a complete canonical record")
    })
    .unwrap();
    assert_eq!(reopened.stats().translation_hits, 1);
    for (actual, expected) in loaded.stages().iter().zip(output.stages()) {
        assert_eq!(actual.stage(), expected.stage());
        assert_eq!(actual.words(), expected.words());
        assert_eq!(actual.metadata(), expected.metadata());
    }
    assert_eq!(loaded.stages().len(), output.stages().len());
    drop(reopened);
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn prewarm_store_resumes_pairs_and_rejects_changed_input() {
    let config = config("prewarm-store");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = Arc::new(open(&config, b"driver", GENERATOR_VERSION));
    let record = |key: &[u8]| PrewarmRecord {
        program: PreparedProgram {
            input: Arc::new(capture::minimal(system::host(32))),
            path: cache.prepared.join(format!("{}.cache", digest(key))),
        },
        bytes: record::encode(&Record {
            generator: GENERATOR_VERSION,
            key: key.to_vec(),
            payload: b"payload".to_vec(),
        })
        .unwrap(),
    };
    let store = PrewarmStore::open(cache.clone(), Some(7)).unwrap();
    let (_, program) = store.add_program(1, record(b"program")).unwrap();
    let (_, lost) = store.add_program(2, record(b"lost")).unwrap();
    // A record file lost after its store record.
    fs::remove_file(&lost.path).unwrap();
    store.add_failure(3, "stage kinds").unwrap();
    let created = store.add_created(record(b"created")).unwrap();
    assert!(!store.is_current_driver());
    store.set_current_driver().unwrap();
    drop(store);
    let path = cache.prepared.join(prewarm_store::STORE_FILE);
    let length = fs::metadata(&path).unwrap().len();
    let mut torn = fs::OpenOptions::new().append(true).open(&path).unwrap();
    torn.write_all(&[40, 0, 0, 0, 1, 0]).unwrap();
    drop(torn);
    let store = PrewarmStore::open(cache.clone(), Some(7)).unwrap();
    assert_eq!(
        [1u64, 2, 3].map(|id| store.is_processed(id)),
        [true, false, true]
    );
    assert_eq!((store.program_count(), store.failure_count()), (2, 1));
    assert!(store.is_current_driver());
    drop(store);
    assert_eq!(fs::metadata(&path).unwrap().len(), length);
    // Another static programs file keeps only the programs created in play.
    let store = PrewarmStore::open(cache.clone(), Some(8)).unwrap();
    assert!(!store.is_processed(1));
    assert_eq!(store.failure_count(), 0);
    assert_eq!(
        store
            .stored()
            .iter()
            .map(StoredProgram::name)
            .collect::<Vec<_>>(),
        [created.name()]
    );
    assert!(!program.path.exists());
    drop(store);
    // A store prepared for other host capabilities starts again.
    let other = ShaderDiskCache::open_identity(
        config.clone(),
        b"driver",
        "vulkan_test",
        digest(b"other host"),
        GENERATOR_VERSION,
    );
    let store = PrewarmStore::open(Arc::new(other.unwrap()), Some(8)).unwrap();
    assert!(store.stored().is_empty());
    drop(store);
    drop(cache);
    fs::remove_dir_all(config.directory).unwrap();
}
#[test]
fn reopened_prewarm_store_lists_keys_without_records() {
    let config = config("prewarm-keys");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = Arc::new(open(&config, b"driver", GENERATOR_VERSION));
    let record = |input: CompilationInput| {
        let key = serde_json::to_vec(&("graphics", &input)).unwrap();
        PrewarmRecord {
            program: PreparedProgram {
                path: cache.prepared.join(format!("{}.cache", digest(&key))),
                input: Arc::new(input),
            },
            bytes: record::encode(&Record {
                generator: GENERATOR_VERSION,
                key,
                payload: b"payload".to_vec(),
            })
            .unwrap(),
        }
    };
    let keyed = capture::capture(system::host(32));
    // A fragment stage alone, which draws cannot use.
    let unkeyed = CompilationInput::graphics(
        vec![capture::stage(
            Stage::Fragment,
            &[capture::EXIT],
            capture::state(),
            0,
            0,
        )],
        None,
        system::host(32),
        capture::policy(),
        jinnxd_shader::CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let store = PrewarmStore::open(cache.clone(), Some(7)).unwrap();
    let (_, program) = store.add_program(1, record(keyed.clone())).unwrap();
    store.add_program(2, record(unkeyed)).unwrap();
    drop(store);
    let expected = CodeKey::of(&keyed).unwrap();
    let header = |stage: usize| *keyed.stages()[stage].raw_graphics_header().unwrap();
    assert_eq!(
        expected.lookup_key().as_ref(),
        [
            (Stage::Vertex, super::StageHead::Graphics(header(0))),
            (Stage::Fragment, super::StageHead::Graphics(header(1))),
        ]
    );
    // The keys come from the store file: a damaged record still has its key.
    let bytes = fs::read(&program.path).unwrap();
    fs::write(&program.path, b"damaged").unwrap();
    let store = PrewarmStore::open(cache.clone(), Some(7)).unwrap();
    let stored = store.stored();
    assert_eq!(
        stored.iter().map(StoredProgram::key).collect::<Vec<_>>(),
        [Some(&expected), None]
    );
    assert!(matches!(
        prewarm_store::load(&cache, &stored[0]),
        Err(StoredProgramError::Damaged)
    ));
    // The capture is read when needed.
    fs::write(&program.path, bytes).unwrap();
    let loaded = prewarm_store::load(&cache, &stored[0]).unwrap();
    assert_eq!(loaded.input(), &keyed);
    drop((store, cache));
    fs::remove_dir_all(config.directory).unwrap();
}
#[test]
fn only_a_prewarm_store_of_this_format_counts_as_stored() {
    let config = config("prewarm-store");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver-a", GENERATOR_VERSION);
    assert!(
        !config.has_prewarm_store(),
        "an opened cache's empty folders are no store"
    );
    fs::create_dir_all(&cache.prepared).unwrap();
    assert!(!config.has_prewarm_store());
    let cache = Arc::new(cache);
    drop(PrewarmStore::open(cache.clone(), None).unwrap());
    assert!(
        !config.has_prewarm_store(),
        "programs created in play are not a static file's"
    );
    drop(PrewarmStore::open(cache.clone(), Some(7)).unwrap());
    assert!(config.has_prewarm_store());
    let earlier = config
        .directory
        .join(format!("v{}", FORMAT - 1))
        .join(digest(config.title.as_bytes()))
        .join("prewarm_vulkan_test");
    fs::remove_dir_all(&config.directory).unwrap();
    fs::create_dir_all(&earlier).unwrap();
    fs::write(earlier.join(prewarm_store::STORE_FILE), b"x").unwrap();
    assert!(!config.has_prewarm_store(), "an earlier format's store");
    fs::remove_dir_all(&config.directory).unwrap();
}
#[test]
fn a_failed_translation_dumps_its_guest_capture() {
    let mut config = config("failure-dump");
    let dumps = config.directory.join("dumps");
    config.dump_directory = Some(dumps.clone());
    let _ = fs::remove_dir_all(&config.directory);
    let cache = open(&config, b"driver", GENERATOR_VERSION);
    let input = capture::minimal(system::host(32));
    let result = translate::<spirv::GraphicsProgram, _>(&cache, &input, "graphics", || {
        Err(Error::Message("rejected".into()))
    });
    assert!(result.is_err());
    let files: Vec<_> = fs::read_dir(dumps.join(digest(config.title.as_bytes())))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    let guest = files
        .iter()
        .find(|path| path.to_string_lossy().ends_with(".guest.json"))
        .unwrap();
    let error = files
        .iter()
        .find(|path| path.to_string_lossy().ends_with(".error.txt"))
        .unwrap();
    let replayed: CompilationInput = serde_json::from_slice(&fs::read(guest).unwrap()).unwrap();
    assert_eq!(replayed, input);
    assert_eq!(fs::read_to_string(error).unwrap(), "rejected");
    fs::remove_dir_all(config.directory).unwrap();
}

#[test]
fn prewarm_store_indexes_compute_and_multistage() {
    let config = config("prewarm-compute-multistage");
    let _ = fs::remove_dir_all(&config.directory);
    let cache = Arc::new(open(&config, b"driver", GENERATOR_VERSION));
    let record = |input: CompilationInput| {
        let key = serde_json::to_vec(&("prewarm", &input)).unwrap();
        PrewarmRecord {
            program: PreparedProgram {
                path: cache.prepared.join(format!("{}.cache", digest(&key))),
                input: Arc::new(input),
            },
            bytes: record::encode(&Record {
                generator: GENERATOR_VERSION,
                key,
                payload: b"payload".to_vec(),
            })
            .unwrap(),
        }
    };
    let cs_state = jinnxd_shader::ComputeState {
        local_size: [8, 4, 1],
        local_memory_bytes: 16,
        shared_memory_bytes: 256,
    };
    let compute = CompilationInput::compute(
        jinnxd_shader::StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &[capture::EXIT],
            &[],
            cs_state,
            jinnxd_shader::ResourceCapture::static_prewarm(false),
        )
        .unwrap(),
        system::host(32),
        capture::policy(),
        jinnxd_shader::CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let mut geometry_words = [0u64; 12];
    geometry_words[0] = 4 << 10;
    geometry_words[11] = capture::EXIT;
    let geometry_stage = jinnxd_shader::StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Maxwell,
        &geometry_words,
        &[],
        capture::state(),
        jinnxd_shader::ResourceCapture::static_prewarm(false),
    )
    .unwrap();
    let multi = CompilationInput::graphics(
        vec![
            capture::stage(Stage::Vertex, &[capture::EXIT], capture::state(), 0, 0),
            geometry_stage,
            capture::stage(Stage::Fragment, &[capture::EXIT], capture::state(), 0, 0),
        ],
        Some(capture::stage(
            Stage::Vertex,
            &[capture::EXIT],
            capture::state(),
            0,
            0,
        )),
        system::host(32),
        capture::policy(),
        jinnxd_shader::CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();

    let store = PrewarmStore::open(cache.clone(), Some(99)).unwrap();
    store.add_program(10, record(compute.clone())).unwrap();
    store.add_program(20, record(multi.clone())).unwrap();
    drop(store);

    let store = PrewarmStore::open(cache.clone(), Some(99)).unwrap();
    let stored = store.stored();
    assert_eq!(stored.len(), 2);
    assert_eq!(
        stored[0].key().unwrap().lookup_key().as_ref(),
        [(Stage::Compute, super::StageHead::Compute(cs_state))]
    );
    let multi_key = CodeKey::of(&multi).unwrap();
    assert_eq!(stored[1].key(), Some(&multi_key));
    assert_eq!(multi_key.lookup_key().len(), 4);
    drop((store, cache));
    fs::remove_dir_all(config.directory).unwrap();
}
