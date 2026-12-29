//! Surface transfers and surface cache sequences checked against
//! `tests/fixtures/nvdec-data.jsonl`, recorded from a reference
//! implementation.

use crate::image::read_surface;
use crate::{
    DecoderId, DeviceMemory, FrameField, NvdecError, PlanarSurface, PlanarSurfaceMut, SurfaceCache,
    SurfaceId, SurfaceRequest, SurfaceWriteScratch, write_surface_fields_with_scratch,
    write_surface_with_scratch,
};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

const PAGE: usize = 0x1000;

fn records(kind: &str) -> impl Iterator<Item = Value> + '_ {
    include_str!("../../../tests/fixtures/nvdec-data.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(move |record| record["kind"] == kind)
}

/// The recording's SplitMix64 fill: little-endian words, a short tail untouched.
fn fill(bytes: &mut [u8], seed: u64) {
    let mut state = seed;
    for word in bytes.chunks_exact_mut(8) {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        word.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
}

fn fnv(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    format!("{hash:016x}")
}

fn int(value: &Value) -> i64 {
    value.as_i64().unwrap()
}

fn ints(value: &Value) -> Vec<i64> {
    value.as_array().unwrap().iter().map(int).collect()
}

/// The numeric operands of a cache operation, after its name.
fn operands(op: &Value) -> Vec<i64> {
    op.as_array().unwrap()[1..].iter().map(int).collect()
}

/// The error name the recording gives each failure.
fn recorded_error(error: NvdecError) -> &'static str {
    match error {
        NvdecError::NoFreeSlot => "InvalidOperationException",
        NvdecError::InvalidSurfaceSize => "ArgumentOutOfRangeException",
        NvdecError::OutOfMemory => "OutOfMemoryException",
    }
}

/// Flat memory at address 0 with unmapped pages, as in the recording.
struct FlatMemory {
    bytes: Vec<u8>,
    unmapped: BTreeSet<usize>,
}

impl FlatMemory {
    fn new(record: &Value) -> Self {
        let mut bytes = vec![0; record["mem_size"].as_u64().unwrap() as usize];
        fill(&mut bytes, record["seed"].as_u64().unwrap());
        let unmapped = ints(&record["unmapped"])
            .iter()
            .map(|&p| p as usize)
            .collect();
        Self { bytes, unmapped }
    }

    fn mapped(&self, address: usize) -> bool {
        address < self.bytes.len() && !self.unmapped.contains(&(address / PAGE))
    }
}

impl DeviceMemory for FlatMemory {
    fn read(&self, address: u64, data: &mut [u8]) {
        for (i, out) in data.iter_mut().enumerate() {
            let at = address as usize + i;
            *out = if self.mapped(at) { self.bytes[at] } else { 0 };
        }
    }

    fn write(&mut self, address: u64, data: &[u8]) {
        for (i, &value) in data.iter().enumerate() {
            let at = address as usize + i;
            if self.mapped(at) {
                self.bytes[at] = value;
            }
        }
    }
}

/// A surface with explicit geometry, as in the recording.
struct TestSurface {
    geometry: [i32; 6],
    field: FrameField,
    planes: [Vec<u8>; 3],
}

impl PlanarSurface for TestSurface {
    fn width(&self) -> i32 {
        self.geometry[0]
    }
    fn height(&self) -> i32 {
        self.geometry[1]
    }
    fn stride(&self) -> i32 {
        self.geometry[2]
    }
    fn uv_width(&self) -> i32 {
        self.geometry[3]
    }
    fn uv_height(&self) -> i32 {
        self.geometry[4]
    }
    fn uv_stride(&self) -> i32 {
        self.geometry[5]
    }
    fn field(&self) -> FrameField {
        self.field
    }
    fn planes(&self) -> [&[u8]; 3] {
        [&self.planes[0], &self.planes[1], &self.planes[2]]
    }
}

impl PlanarSurfaceMut for TestSurface {
    fn planes_mut(&mut self) -> [&mut [u8]; 3] {
        let [y, u, v] = &mut self.planes;
        [y, u, v]
    }
}

fn plane_hashes(surface: &dyn PlanarSurface) -> Vec<String> {
    surface.planes().iter().map(|p| fnv(p)).collect()
}

fn fill_planes(surface: &mut dyn PlanarSurfaceMut, seed: u64) {
    for (i, plane) in surface.planes_mut().into_iter().enumerate() {
        fill(plane, seed.wrapping_add(i as u64));
    }
}

fn changed_pages(before: &[u8], after: &[u8]) -> Vec<Value> {
    before
        .chunks(PAGE)
        .zip(after.chunks(PAGE))
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(page, (_, b))| serde_json::json!([page, fnv(b)]))
        .collect()
}

#[test]
fn surface_transfers_match_the_recording() {
    let mut ops = 0;
    for record in records("surface") {
        let id = record["id"].as_str().unwrap();
        let mut memory = FlatMemory::new(&record);
        let results = record["results"].as_array().unwrap();
        for (index, (op, expected)) in record["ops"]
            .as_array()
            .unwrap()
            .iter()
            .zip(results)
            .enumerate()
        {
            let geometry: [i32; 6] = ints(&op["geometry"])
                .iter()
                .map(|&v| v as i32)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let lengths = ints(&op["planes"]);
            let kind = op["op"].as_str().unwrap();
            let mut surface = TestSurface {
                geometry,
                field: if kind == "write_fields" {
                    FrameField::Interlaced
                } else {
                    FrameField::Progressive
                },
                planes: [0, 1, 1].map(|i| vec![0; lengths[i] as usize]),
            };
            fill_planes(&mut surface, op["seed"].as_u64().unwrap());
            let o: Vec<u32> = ints(&op["offsets"]).iter().map(|&v| v as u32).collect();
            let before = memory.bytes.clone();
            let mut scratch = SurfaceWriteScratch::default();
            let result = match kind {
                "write" => {
                    write_surface_with_scratch(&mut memory, &surface, o[0], o[1], &mut scratch)
                }
                "write_fields" => write_surface_fields_with_scratch(
                    &mut memory,
                    &surface,
                    o[0],
                    o[1],
                    o[2],
                    o[3],
                    &mut scratch,
                ),
                _ => read_surface(&memory, &mut surface, o[0], o[1], &mut Vec::new()),
            };
            let at = format!("{id}/{index} {kind} {geometry:?}");
            assert_eq!(
                result.err().map(recorded_error),
                expected["error"].as_str(),
                "{at} error"
            );
            if kind == "read" && expected["error"].is_null() {
                assert_eq!(
                    serde_json::json!(plane_hashes(&surface)),
                    expected["planes"],
                    "{at} planes"
                );
            }
            assert_eq!(
                changed_pages(&before, &memory.bytes),
                *expected["pages"].as_array().unwrap(),
                "{at} pages"
            );
            ops += 1;
        }
    }
    assert!(ops > 150);
}

/// A VP9 surface that logs its drop.
struct Tracked {
    index: u64,
    surface: jinnxd_vp9::surface::Surface,
    dropped: Rc<RefCell<Vec<u64>>>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.dropped.borrow_mut().push(self.index);
    }
}

impl PlanarSurface for Tracked {
    fn width(&self) -> i32 {
        self.surface.width()
    }
    fn height(&self) -> i32 {
        PlanarSurface::height(&self.surface)
    }
    fn stride(&self) -> i32 {
        PlanarSurface::stride(&self.surface)
    }
    fn uv_width(&self) -> i32 {
        PlanarSurface::uv_width(&self.surface)
    }
    fn uv_height(&self) -> i32 {
        PlanarSurface::uv_height(&self.surface)
    }
    fn uv_stride(&self) -> i32 {
        PlanarSurface::uv_stride(&self.surface)
    }
    fn field(&self) -> FrameField {
        self.surface.field()
    }
    fn planes(&self) -> [&[u8]; 3] {
        self.surface.planes()
    }
}

impl PlanarSurfaceMut for Tracked {
    fn planes_mut(&mut self) -> [&mut [u8]; 3] {
        PlanarSurfaceMut::planes_mut(&mut self.surface)
    }
}

#[test]
fn cache_sequences_match_the_recording() {
    for record in records("cache") {
        let id = record["id"].as_str().unwrap();
        let mut memory = FlatMemory::new(&record);
        let mut cache = SurfaceCache::<Tracked>::new();
        let dropped = Rc::new(RefCell::new(Vec::new()));
        let mut created = 0;
        let mut gotten: Vec<Option<SurfaceId>> = Vec::new();
        let results = record["results"].as_array().unwrap();
        for (index, (op, expected)) in record["ops"]
            .as_array()
            .unwrap()
            .iter()
            .zip(results)
            .enumerate()
        {
            let at = format!("{id}/{index} {op}");
            match op[0].as_str().unwrap() {
                "get" => {
                    let a = operands(op);
                    let (width, height) = (a[3] as i32, a[4] as i32);
                    let result = cache.get(
                        &memory,
                        SurfaceRequest {
                            owner: DecoderId(a[0] as u64),
                            luma_offset: a[1] as u32,
                            chroma_offset: a[2] as u32,
                            width,
                            height,
                        },
                        || {
                            created += 1;
                            Ok(Tracked {
                                index: created - 1,
                                surface: jinnxd_vp9::surface::Surface::new(width, height),
                                dropped: dropped.clone(),
                            })
                        },
                    );
                    gotten.push(result.ok());
                    match result {
                        Ok(surface) => {
                            assert_eq!(surface.index() as i64, int(&expected["surface"]), "{at}");
                            let planes = plane_hashes(cache.surface(surface).unwrap());
                            assert_eq!(serde_json::json!(planes), expected["planes"], "{at}");
                        }
                        Err(error) => assert_eq!(recorded_error(error), expected["error"], "{at}"),
                    }
                }
                "put" => {
                    if let Some(surface) = gotten[op[1].as_u64().unwrap() as usize] {
                        cache.put(surface);
                    }
                }
                "trim" => cache.trim(),
                "fill" => {
                    if let Some(surface) = gotten.last().copied().flatten() {
                        fill_planes(cache.surface_mut(surface).unwrap(), op[1].as_u64().unwrap());
                    }
                }
                "poke" => {
                    let (start, len) = (int(&op[1]) as usize, int(&op[2]) as usize);
                    fill(
                        &mut memory.bytes[start..start + len],
                        op[3].as_u64().unwrap(),
                    );
                }
                _ => {
                    let slots: Vec<Vec<i64>> = cache
                        .slots()
                        .map(|(count, luma, chroma, width, height, owner, surface)| {
                            vec![
                                count.into(),
                                luma.into(),
                                chroma.into(),
                                width.into(),
                                height.into(),
                                owner.map_or(-1, |o| o as i64),
                                surface.map_or(-1, |s| s.index() as i64),
                            ]
                        })
                        .collect();
                    assert_eq!(serde_json::json!(slots), expected["slots"], "{at}");
                }
            }
            let dropped = std::mem::take(&mut *dropped.borrow_mut());
            let expected_dropped = expected.get("disposed").map(ints).unwrap_or_default();
            assert_eq!(
                dropped.iter().map(|&i| i as i64).collect::<Vec<_>>(),
                expected_dropped,
                "{at} disposed"
            );
        }
    }
}
