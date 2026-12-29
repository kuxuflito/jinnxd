//! CPU reads of texture storage once an event the GPU released holds its value.
use super::{
    fixture::{
        Address, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run,
    },
    state::{point, scene},
    sync::{event, signal},
    texels::{FORMAT_RGBA8, TARGET_2D, TARGET_3D, texture_at_offset},
    virtual_pools::{FirstClear, PAGE, SAVED_SIDE, SavedPool, saved_texture, submit_with_fills},
};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

/// An event location whose release follows all earlier work.
const BOTTOM: u64 = 2;

/// An event in a pool of its own with the CPU access `cpu`.
fn separate_event(script: &mut Script, objects: &Objects, cpu: u64) -> u64 {
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (pool, _) = script.pool(objects.device, cpu | GPU_CACHED, PAGE);
    event(script, pool, 0).0
}

/// The CPU reads the storage of a texture of one level and layer after each clear, once the event
/// behind the clear holds its value. No fence precedes the read.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_clear_reaches_the_storage_before_its_event() {
    const ROUNDS: u8 = 12;
    /// The clears before the first round, whose storage the CPU reads after a fence.
    const FENCED_ROUNDS: u8 = 2;
    let level = |round: u8| (round + 1) * 0x11;
    let texture_pools = [
        (SavedPool::Uncached, CPU_UNCACHED),
        (SavedPool::Cached, CPU_CACHED),
    ];
    let cases = texture_pools.map(|pool| [(pool, CPU_UNCACHED), (pool, CPU_CACHED)]);
    let mut stale = Vec::new();
    for ((pool, cpu), event_cpu) in cases.into_iter().flatten() {
        let mut script = Script::default();
        let objects = script.device();
        script.align_storage(SEGMENT_UNIT_BYTES);
        let (texture_pool, storage) = script.pool(objects.device, cpu | GPU_CACHED, PAGE);
        let side = u64::from(SAVED_SIDE);
        let layout = (TARGET_2D, FORMAT_RGBA8, [side, side, 1]);
        let texture = texture_at_offset(&mut script, &objects, (texture_pool, 0), layout, (0, 0));
        let event = separate_event(&mut script, &objects, event_cpu);
        let clear = |script: &mut Script, round| {
            let whole = [0, 0, 0, SAVED_SIDE, SAVED_SIDE, 1];
            let colour = [f32::from(level(round)) / 255.0; 4];
            super::clear_region_to(script, &objects, texture, whole, colour);
        };
        let polled = script.object();
        let seen = script.storage(PAGE);
        for round in ROUNDS..ROUNDS + FENCED_ROUNDS {
            clear(&mut script, round);
            script.submit_and_wait(&objects);
            script.copy_words(storage, seen, 1);
        }
        for round in 0..ROUNDS {
            clear(&mut script, round);
            let value = u64::from(round) + 1;
            signal(&mut script, &objects, event, 0, BOTTOM, value);
            script
                .submit(&objects)
                .call("nvnQueueFlush", &[Address(objects.queue)])
                .poll("nvnEventGetValue", &[Address(event)], value, polled)
                .copy_words(storage, seen + value * 8, 1);
        }
        script.fence_and_wait(&objects);

        let finished = pool.run(&script);
        let is_stale =
            |&round: &u8| finished.bytes(seen + (u64::from(round) + 1) * 8, 8) != [level(round); 8];
        let rounds = (0..ROUNDS).filter(is_stale).count();
        if rounds != 0 {
            stale.push((pool, event_cpu, rounds));
        }
    }
    assert!(stale.is_empty(), "pool, event pool, rounds: {stale:?}");
}

/// The CPU reads a texture's storage while a clear of it is recorded but not submitted, and again
/// once the event behind the clear holds its value, while the driver records later commands of the
/// submission. The early access saves an older clear, during which the driver records the event.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_read_before_a_clear_leaves_it_to_its_event() {
    let mut stale = Vec::new();
    for pool in [SavedPool::Uncached, SavedPool::Cached, SavedPool::Virtual] {
        let mut script = Script::default();
        let objects = script.device();
        let (texture, storage, elsewhere) =
            saved_texture(&mut script, &objects, pool, FirstClear::Unsaved);
        let event = separate_event(&mut script, &objects, CPU_UNCACHED);
        let [early, polled, read] = [(); 3].map(|()| script.object());
        super::clear_texels(&mut script, &objects, texture, [SAVED_SIDE; 2]);
        signal(&mut script, &objects, event, 0, BOTTOM, 1);
        submit_with_fills(&mut script, &objects, elsewhere, |_| {});
        script
            .copy_words(storage, early, 1)
            .poll("nvnEventGetValue", &[Address(event)], 1, polled)
            .copy_words(storage, read, 2)
            .fence_and_wait(&objects);

        if pool.run(&script).bytes(read, 16) != super::COLOR_TEXELS {
            stale.push(pool);
        }
    }
    assert!(stale.is_empty(), "{stale:?}");
}

/// Red in four 32-bit float channels, a block of `BlockScene`'s texture.
fn red_block() -> Vec<u8> {
    [1.0f32, 0.0, 0.0, 1.0].map(f32::to_le_bytes).concat()
}

/// A compressed texture of two blocks in storage the CPU reads, bound as the render target
/// through a view whose texels are its blocks, and an event.
struct BlockScene {
    script: Script,
    objects: Objects,
    /// Where the storage of each block starts: the second one two rows of 16 bytes into the GOB.
    blocks: [u64; 2],
    event: u64,
}
impl BlockScene {
    fn new(pool: SavedPool) -> Self {
        const FORMAT_BC3: u64 = 0x44;
        const FORMAT_RGBA32F: u64 = 0x2e;
        let (mut script, objects, _) = scene(1.0);
        let (pool, storage) = pool.reserve(&mut script, &objects);
        let layout = (TARGET_2D, FORMAT_BC3, [8, 4, 1]);
        let texture = texture_at_offset(&mut script, &objects, (pool, 0), layout, (0, 0));
        let event = separate_event(&mut script, &objects, CPU_UNCACHED);
        let [view, targets, views] = [(); 3].map(|()| script.object());
        let bound = [
            Address(objects.command_buffer),
            Value(1),
            Address(targets),
            Address(views),
            Value(0),
            Value(0),
        ];
        script
            .pointer(targets, texture)
            .pointer(views, view)
            .call("nvnTextureViewSetDefaults", &[Address(view)])
            .call(
                "nvnTextureViewSetFormat",
                &[Address(view), Value(FORMAT_RGBA32F)],
            )
            .call("nvnCommandBufferSetRenderTargets", &bound);
        Self {
            script,
            objects,
            blocks: [storage, storage + 32],
            event,
        }
    }
}

/// Draws into a compressed texture's blocks go on in the same bind after an event. The CPU reads
/// both blocks from the texture's storage once a second event holds its value, while the driver
/// records later commands of the submission.
#[test]
#[ignore = "requires headless Vulkan"]
fn blocks_drawn_after_an_event_reach_the_next_one() {
    let BlockScene {
        mut script,
        objects,
        blocks,
        event,
    } = BlockScene::new(SavedPool::Uncached);
    let (_, elsewhere) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, PAGE);
    let [polled, read] = [(); 2].map(|()| script.object());
    for block in [0, 1] {
        point(&mut script, &objects, block);
        signal(&mut script, &objects, event, 0, BOTTOM, block + 1);
    }
    submit_with_fills(&mut script, &objects, elsewhere, |_| {});
    script
        .poll("nvnEventGetValue", &[Address(event)], 2, polled)
        .copy_words(blocks[0], read, 2)
        .copy_words(blocks[1], read + 16, 2)
        .fence_and_wait(&objects);

    assert_eq!(run(&script).bytes(read, 32), red_block().repeat(2));
}

/// The CPU reads a compressed texture's storage after the submission that drew into its blocks
/// ran and before anything told the game so. The event of a later submission without a draw then
/// shows the draw to it.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_early_read_leaves_drawn_blocks_to_a_later_event() {
    let BlockScene {
        mut script,
        objects,
        blocks,
        event,
    } = BlockScene::new(SavedPool::Uncached);
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (filled_pool, filled) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    // Reads the word the fill writes: the fill is no event release.
    let (fill_event, _) = super::sync::event(&mut script, filled_pool, 0);
    let [polled, early, read] = [(); 3].map(|()| script.object());
    point(&mut script, &objects, 0);
    // The driver submits the draw with the first fill. It handles the early read's save with the
    // second.
    for fill in [1, 2] {
        let arguments = [
            Address(objects.command_buffer),
            Address(filled),
            Value(16),
            Value(fill),
        ];
        script
            .call("nvnCommandBufferClearBuffer", &arguments)
            .submit(&objects)
            .poll("nvnEventGetValue", &[Address(fill_event)], fill, polled)
            .copy_words(blocks[0], early, 2);
    }
    signal(&mut script, &objects, event, 0, BOTTOM, 1);
    script.submit(&objects);
    script
        .poll("nvnEventGetValue", &[Address(event)], 1, polled)
        .copy_words(blocks[0], read, 2)
        .fence_and_wait(&objects);

    assert_eq!(run(&script).bytes(read, 16), red_block());
}

/// The CPU reads the storage of a compressed texture in a virtual pool once the draw into its
/// blocks ran, while the driver records later commands of the submission. The first of them loads
/// a texture from memory the GPU writes before it, so the driver waits for the work so far. The
/// event at the end then shows the draw to the CPU.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_read_before_blocks_are_copied_leaves_them_to_the_event() {
    let BlockScene {
        mut script,
        objects,
        blocks,
        event,
    } = BlockScene::new(SavedPool::Virtual);
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (filled_pool, filled) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    // Reads the word the fill writes: the fill is no event release.
    let (fill_event, _) = super::sync::event(&mut script, filled_pool, 0);
    let (_, elsewhere) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, PAGE);
    // Texels of a volume load on the CPU.
    let layout = (TARGET_3D, FORMAT_RGBA8, [16, 16, 4]);
    let volume = texture_at_offset(&mut script, &objects, (filled_pool, 0), layout, (0, 0));
    let [polled, early, read] = [(); 3].map(|()| script.object());
    let fill = |script: &mut Script, address, value| {
        let buffer = Address(objects.command_buffer);
        let arguments = [buffer, Address(address), Value(16), Value(value)];
        script.call("nvnCommandBufferClearBuffer", &arguments);
    };
    // The first use of a pool's memory submits the work before it, with the target's copy.
    fill(&mut script, filled, 0);
    fill(&mut script, elsewhere, 0);
    script.submit_and_wait(&objects);
    point(&mut script, &objects, 0);
    fill(&mut script, filled, 1);
    super::clear_texels(&mut script, &objects, volume, [8; 2]);
    submit_with_fills(&mut script, &objects, elsewhere, |script| {
        signal(script, &objects, event, 0, BOTTOM, 1);
    });
    script
        .poll("nvnEventGetValue", &[Address(fill_event)], 1, polled)
        .copy_words(blocks[0], early, 2)
        .poll("nvnEventGetValue", &[Address(event)], 1, polled)
        .copy_words(blocks[0], read, 2)
        .fence_and_wait(&objects);

    assert_eq!(run(&script).bytes(read, 16), red_block());
}
