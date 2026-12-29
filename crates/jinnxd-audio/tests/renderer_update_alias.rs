use jinnxd_audio::renderer::{RenderFault, UpdateInput, UpdateOutput};
use jinnxd_audio::renderer::{RendererConfiguration, RendererState};
use jinnxd_audio::result::INVALID_UPDATE_INFO;
use serde_json::Value;
use std::cell::RefCell;
use std::rc::Rc;

fn bytes(record: &Value, field: &str) -> Vec<u8> {
    record[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u8)
        .collect()
}

fn records() -> Vec<Value> {
    include_str!("../../../tests/fixtures/audio-renderer-update-alias.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Copies the request into the arena at the record's physical runs.
fn retained_input(record: &Value, arena: &Rc<RefCell<Vec<u8>>>) -> RetainedInput {
    let request = bytes(record, "input");
    let segments: Vec<(usize, usize)> = record["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|segment| {
            (
                segment[0].as_u64().unwrap() as usize,
                segment[1].as_u64().unwrap() as usize,
            )
        })
        .collect();
    let mut position = 0;
    for &(start, size) in &segments {
        arena.borrow_mut()[start..start + size]
            .copy_from_slice(&request[position..position + size]);
        position += size;
    }
    RetainedInput {
        arena: arena.clone(),
        segments,
    }
}

/// The recording rejects an update whose header spans two physical runs with
/// `INVALID_UPDATE_INFO`. A guest sees one virtual buffer, so jinnxd accepts the
/// request; this is a deliberate departure.
fn header_spans_runs(record: &Value) -> bool {
    record["phase"] == 0 && record["test"].as_str().unwrap().contains("segmented")
}

#[test]
fn retained_aliases_replay_updates_with_split_headers() {
    let records = records();
    let mut state = None;
    let (mut matched, mut departures) = (0, 0);
    for record in &records {
        let label = format!(
            "REV{} {} phase{}",
            record["revision"], record["test"], record["phase"]
        );
        if record["phase"] == 0 {
            let config = RendererConfiguration::parse(&bytes(record, "configuration")).unwrap();
            state = Some(
                RendererState::new(
                    config,
                    jinnxd_audio::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
        }
        let arena = Rc::new(RefCell::new(vec![0xa5; 0x10000]));
        let input = retained_input(record, &arena);
        let start = record["outputOffset"].as_u64().unwrap() as usize;
        let size = record["outputSize"].as_u64().unwrap() as usize;
        let mut output = RetainedOutput {
            arena: arena.clone(),
            start,
            size,
        };
        // The capture passes no performance buffer.
        let mut performance = RetainedOutput {
            arena: arena.clone(),
            start: 0,
            size: 0,
        };
        let result = state
            .as_mut()
            .unwrap()
            .update_buffers(&input, &mut output, &mut performance);
        if header_spans_runs(record) {
            assert!(!input.is_contiguous(0, 64), "{label}");
            assert_eq!(record["result"], INVALID_UPDATE_INFO, "{label}");
            assert_eq!(result.unwrap(), 0, "{label}");
            // The recording's next phase holds the same request in one run.
            let contiguous = records
                .iter()
                .find(|control| {
                    control["revision"] == record["revision"]
                        && control["test"] == record["test"]
                        && control["phase"] == 1
                })
                .unwrap();
            assert_eq!(contiguous["result"], 0, "{label}");
            assert_eq!(
                arena.borrow()[start..start + size],
                bytes(contiguous, "output"),
                "complete output {label}"
            );
            departures += 1;
            continue;
        }
        if record["fault"].is_null() {
            assert_eq!(
                result.unwrap(),
                record["result"].as_u64().unwrap() as u32,
                "{label}"
            );
        } else {
            assert!(
                matches!(
                    result,
                    Err(RenderFault::InputRange | RenderFault::OutputRange)
                ),
                "expected {} {label}",
                record["fault"]
            );
        }
        assert_eq!(
            arena.borrow()[start..start + size],
            bytes(record, "output"),
            "partial output {label}"
        );
        let mut after_input = vec![0; input.size()];
        input.read(0, &mut after_input).unwrap();
        assert_eq!(
            after_input,
            bytes(record, "afterInput"),
            "retained input {label}"
        );
        matched += 1;
    }
    assert_eq!((matched, departures), (60, 12));
}

struct RetainedInput {
    arena: Rc<RefCell<Vec<u8>>>,
    segments: Vec<(usize, usize)>,
}
impl UpdateInput for RetainedInput {
    fn size(&self) -> usize {
        self.segments.iter().map(|(_, size)| size).sum()
    }
    fn is_contiguous(&self, offset: usize, size: usize) -> bool {
        let mut first = 0;
        for &(_, length) in &self.segments {
            if offset >= first && offset < first + length {
                return offset
                    .checked_add(size)
                    .is_some_and(|end| end <= first + length);
            }
            first += length;
        }
        size == 0 && offset == first
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault> {
        if offset
            .checked_add(output.len())
            .is_none_or(|end| end > self.size())
        {
            return Err(RenderFault::InputRange);
        }
        let mut first = 0;
        let mut copied = 0;
        for &(physical, length) in &self.segments {
            let position = offset + copied;
            if position >= first && position < first + length {
                let start = position - first;
                let count = (length - start).min(output.len() - copied);
                output[copied..copied + count].copy_from_slice(
                    &self.arena.borrow()[physical + start..physical + start + count],
                );
                copied += count;
                if copied == output.len() {
                    break;
                }
            }
            first += length;
        }
        Ok(())
    }
}
struct RetainedOutput {
    arena: Rc<RefCell<Vec<u8>>>,
    start: usize,
    size: usize,
}
impl UpdateOutput for RetainedOutput {
    fn size(&self) -> usize {
        self.size
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault> {
        if offset
            .checked_add(output.len())
            .is_none_or(|end| end > self.size)
        {
            return Err(RenderFault::OutputRange);
        }
        output.copy_from_slice(
            &self.arena.borrow()[self.start + offset..self.start + offset + output.len()],
        );
        Ok(())
    }
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), RenderFault> {
        if offset
            .checked_add(input.len())
            .is_none_or(|end| end > self.size)
        {
            return Err(RenderFault::OutputRange);
        }
        self.arena.borrow_mut()[self.start + offset..self.start + offset + input.len()]
            .copy_from_slice(input);
        Ok(())
    }
    fn clear(&mut self) -> Result<(), RenderFault> {
        self.arena.borrow_mut()[self.start..self.start + self.size].fill(0);
        Ok(())
    }
}
