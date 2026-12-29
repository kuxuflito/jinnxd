//! A program's transform feedback layout: the outputs of its capturing stage that each of the
//! four buffers captures, and each buffer's stride. The stage's control section holds it: a
//! Maxwell section in its own fields (`TransformFeedbackControl`), an Ampere section in a block
//! its fields locate (`FeedbackControl`). The program's content keeps it as the output locations
//! and strides translation captures with (`jinnxd_shader::TransformFeedback`), or as the first
//! entry the host cannot capture with, which fails only a draw that captures.
use super::Stage;
use crate::{
    guest::{self, Result},
    release::family::TransformFeedbackControl,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_shader::{
    TransformFeedback, TransformFeedbackBuffer,
    nvn_control::{FeedbackControl, FeedbackEntries},
    spirv::{captures_output_word, captures_with_stride},
};
use std::{fmt, ops::RangeInclusive};

const BUFFERS: usize = jinnxd_vulkan::driver::CAPTURE_BUFFERS;
/// The entries of each buffer's tables in the control section.
const ENTRIES_PER_BUFFER: usize = 128;
/// The output locations one buffer captures at most: the GPU's location table of a buffer.
const MAX_LOCATIONS: usize = 128;
/// The entry byte of generic output 0 and of the last generic output.
const FIRST_GENERIC: u8 = 0x20;
const LAST_GENERIC: u8 = 0x3f;
/// The output location of generic output 0's first component: the word of its attribute.
const GENERIC_LOCATION: u8 = 0x20;
/// The components of one generic output.
const OUTPUT_COMPONENTS: u8 = 4;
/// The bytes of one buffer in a content: its stride, its location count and its locations.
const BUFFER_RECORD_BYTES: usize = 4 + 1 + MAX_LOCATIONS;
/// The bytes of a fault in a content: its kind, zero for none, its buffer and two values.
const FAULT_RECORD_BYTES: usize = 4;
/// The bytes of a layout in a content: the capturing stage's index, the fault, then each
/// buffer.
pub(super) const RECORD_BYTES: usize = 1 + FAULT_RECORD_BYTES + BUFFERS * BUFFER_RECORD_BYTES;

/// The word an Ampere layout block starts with. The block then holds, for each of the buffers
/// its control section counts, a 16-bit stride, then a stream byte each, then an entry count
/// byte each, then each buffer's three lists of that many bytes: its entries, their first
/// components and their component counts. Where a control section counts no buffer or its block
/// starts with another word, the console's driver writes no stream output state when the
/// program is bound; what the GPU then captures is not known. The host captures nothing with
/// such a program.
const BLOCK_MARKER: u32 = 1;
/// The bytes of a block's first word, and of a buffer's stride, stream and count.
const BLOCK_MARKER_BYTES: u64 = 4;
const BLOCK_BUFFER_BYTES: usize = 4;
/// The entry lists of each buffer in a block.
const ENTRY_LISTS: usize = 3;
/// The output word from which the components of each output an entry names follow, by the
/// entry's value, when the entries name outputs: the position, four colours, the fog
/// coordinate, the point size, ten texture coordinates, eight clip distances, the vertex ID,
/// the viewport index, the layer, the viewport mask, a value without a word (0xff), the
/// primitive ID, another value without a word and the 32 generic outputs. As the console's
/// driver maps them.
const OUTPUT_WORDS: [u8; 64] = [
    0x1c, 0xa0, 0xa4, 0xa8, 0xac, 0xba, 0x1b, 0xc0, 0xc4, 0xc8, 0xcc, 0xd0, 0xd4, 0xd8, 0xdc, 0xe0,
    0xe4, 0xb0, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xbf, 0x1a, 0x19, 0xe8, 0xff, 0x18, 0xff,
    0x20, 0x24, 0x28, 0x2c, 0x30, 0x34, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c, 0x50, 0x54, 0x58, 0x5c,
    0x60, 0x64, 0x68, 0x6c, 0x70, 0x74, 0x78, 0x7c, 0x80, 0x84, 0x88, 0x8c, 0x90, 0x94, 0x98, 0x9c,
];
/// The entry values, read as signed bytes, that skip their components: the driver gives each
/// the layout word that captures nothing.
const SKIPPING_ENTRIES: RangeInclusive<i8> = -6..=-3;
const SKIPPED_WORD: u8 = 0xff;
/// The layout entries of one 32-bit word of the GPU's layout table, the unit in which the
/// console's driver writes a buffer's layout, padding it with entries of output word 0. What
/// the GPU captures for that word is not known, so a buffer that captures it faults.
const LAYOUT_ENTRIES_PER_WORD: usize = 4;
/// The bytes of stride per word a buffer captures for each vertex.
const STRIDE_BYTES_PER_WORD: u16 = 4;

/// Each buffer's stride and the output locations it captures, in capture order, and the first
/// entry the host cannot capture with.
pub(super) struct Layout {
    strides: [u32; BUFFERS],
    locations: [Vec<u8>; BUFFERS],
    fault: Option<Fault>,
}

/// What a layout holds that the host cannot capture with.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Fault {
    /// A buffer has more entries than its tables hold.
    Entries { buffer: u8, count: u8 },
    /// A buffer's unidentified byte is not zero.
    BufferByte { buffer: u8, value: u8 },
    /// An entry's unidentified byte is not zero.
    EntryByte { buffer: u8, value: u8 },
    /// An entry captures `components` components of output byte `output`: not a generic
    /// output, or more components than it has.
    Output {
        buffer: u8,
        output: u8,
        components: u8,
    },
    /// A buffer captures more locations than the GPU's location table holds.
    Locations { buffer: u8 },
    /// An Ampere control section counts more buffers than there are.
    Buffers { count: u8 },
    /// A buffer's stride spans more words than its layout lists, so the GPU takes the rest of
    /// its layout from earlier programs.
    UnlistedWords { buffer: u8 },
    /// A buffer captures an output word translation does not capture.
    Word { buffer: u8, word: u8 },
    /// A buffer's stride is zero, not a whole number of words, or on Switch 1 shorter than the
    /// words its layout lists.
    Stride { buffer: u8 },
}
impl Fault {
    const ENTRIES: u8 = 1;
    const BUFFER_BYTE: u8 = 2;
    const ENTRY_BYTE: u8 = 3;
    const OUTPUT: u8 = 4;
    const LOCATIONS: u8 = 5;
    const BUFFERS: u8 = 6;
    const UNLISTED_WORDS: u8 = 7;
    const WORD: u8 = 8;
    const STRIDE: u8 = 9;

    fn encode(self) -> [u8; FAULT_RECORD_BYTES] {
        match self {
            Self::Entries { buffer, count } => [Self::ENTRIES, buffer, count, 0],
            Self::BufferByte { buffer, value } => [Self::BUFFER_BYTE, buffer, value, 0],
            Self::EntryByte { buffer, value } => [Self::ENTRY_BYTE, buffer, value, 0],
            Self::Output {
                buffer,
                output,
                components,
            } => [Self::OUTPUT, buffer, output, components],
            Self::Locations { buffer } => [Self::LOCATIONS, buffer, 0, 0],
            Self::Buffers { count } => [Self::BUFFERS, 0, count, 0],
            Self::UnlistedWords { buffer } => [Self::UNLISTED_WORDS, buffer, 0, 0],
            Self::Word { buffer, word } => [Self::WORD, buffer, word, 0],
            Self::Stride { buffer } => [Self::STRIDE, buffer, 0, 0],
        }
    }
    fn decode([kind, buffer, first, second]: [u8; FAULT_RECORD_BYTES]) -> Option<Self> {
        Some(match kind {
            Self::ENTRIES => Self::Entries {
                buffer,
                count: first,
            },
            Self::BUFFER_BYTE => Self::BufferByte {
                buffer,
                value: first,
            },
            Self::ENTRY_BYTE => Self::EntryByte {
                buffer,
                value: first,
            },
            Self::OUTPUT => Self::Output {
                buffer,
                output: first,
                components: second,
            },
            Self::LOCATIONS => Self::Locations { buffer },
            Self::BUFFERS => Self::Buffers { count: first },
            Self::UNLISTED_WORDS => Self::UnlistedWords { buffer },
            Self::WORD => Self::Word {
                buffer,
                word: first,
            },
            Self::STRIDE => Self::Stride { buffer },
            _ => return None,
        })
    }
}
impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Entries { buffer, count } => write!(
                formatter,
                "transform feedback buffer {buffer} with {count} entries"
            ),
            Self::BufferByte { buffer, value } => write!(
                formatter,
                "transform feedback buffer {buffer} with unidentified buffer byte {value:#x}"
            ),
            Self::EntryByte { buffer, value } => write!(
                formatter,
                "transform feedback buffer {buffer} with unidentified entry byte {value:#x}"
            ),
            Self::Output {
                buffer,
                output,
                components,
            } => write!(
                formatter,
                "transform feedback buffer {buffer} capturing {components} components of output \
                 {output:#x}"
            ),
            Self::Locations { buffer } => write!(
                formatter,
                "transform feedback buffer {buffer} capturing more than {MAX_LOCATIONS} words"
            ),
            Self::Buffers { count } => write!(formatter, "{count} transform feedback buffers"),
            Self::UnlistedWords { buffer } => write!(
                formatter,
                "transform feedback buffer {buffer} with a stride beyond its layout"
            ),
            Self::Word { buffer, word } => write!(
                formatter,
                "transform feedback buffer {buffer} capturing output word {word:#x}"
            ),
            Self::Stride { buffer } => write!(
                formatter,
                "transform feedback buffer {buffer} with a stride that is zero, part of a word or shorter than its layout"
            ),
        }
    }
}

/// The layout the control section at `control` holds; none where no buffer captures an
/// output.
pub(super) fn read(
    call: &HostCall<'_>,
    control: u64,
    fields: TransformFeedbackControl,
) -> Result<Option<Layout>> {
    let counts: [u8; BUFFERS] = guest::read_array(call, control + fields.counts)?;
    if counts == [0; BUFFERS] {
        return Ok(None);
    }
    let strides: [u8; 2 * BUFFERS] = guest::read_array(call, control + fields.strides)?;
    let buffer_bytes: [u8; BUFFERS] =
        guest::read_array(call, control + fields.unidentified_buffer_bytes)?;
    let mut outputs = [0; BUFFERS * ENTRIES_PER_BUFFER];
    let mut entry_bytes = [0; BUFFERS * ENTRIES_PER_BUFFER];
    let mut components = [0; BUFFERS * ENTRIES_PER_BUFFER];
    guest::read(call, control + fields.outputs, &mut outputs)?;
    guest::read(
        call,
        control + fields.unidentified_entry_bytes,
        &mut entry_bytes,
    )?;
    guest::read(call, control + fields.components, &mut components)?;
    let mut layout = Layout {
        strides: std::array::from_fn(|buffer| {
            u32::from(u16::from_le_bytes([
                strides[2 * buffer],
                strides[2 * buffer + 1],
            ]))
        }),
        locations: Default::default(),
        fault: None,
    };
    for (buffer, &count) in counts.iter().enumerate() {
        let index = buffer as u8;
        if count == 0 {
            continue;
        }
        if usize::from(count) > ENTRIES_PER_BUFFER {
            layout.fault = Some(Fault::Entries {
                buffer: index,
                count,
            });
            break;
        }
        if buffer_bytes[buffer] != 0 {
            layout.fault = Some(Fault::BufferByte {
                buffer: index,
                value: buffer_bytes[buffer],
            });
            break;
        }
        let first = buffer * ENTRIES_PER_BUFFER;
        let entries = (first..first + usize::from(count))
            .map(|entry| (outputs[entry], entry_bytes[entry], components[entry]));
        let locations = &mut layout.locations[buffer];
        if let Err(fault) = capture_entries(index, entries, locations) {
            layout.fault = Some(fault);
            break;
        }
        let stride = layout.strides[buffer];
        let listed_bytes = u32::from(STRIDE_BYTES_PER_WORD) * locations.len() as u32;
        if !locations.is_empty() && (!captures_with_stride(stride) || listed_bytes > stride) {
            layout.fault = Some(Fault::Stride { buffer: index });
            break;
        }
    }
    Ok(Some(layout))
}

/// The layout the block of the Ampere control section at `control` holds, which `fields`
/// locate; none where they count no buffer or the block starts with another word. A buffer
/// without a stride, or on a stream other than zero, captures nothing: only geometry programs
/// emit to other streams, and translation refuses those.
pub(super) fn read_ampere(
    call: &HostCall<'_>,
    control: u64,
    fields: FeedbackControl,
) -> Result<Option<Layout>> {
    let block = control + u64::from(fields.block_offset);
    if fields.buffers == 0 || guest::read_u32(call, block)? != BLOCK_MARKER {
        return Ok(None);
    }
    let mut layout = Layout {
        strides: [0; BUFFERS],
        locations: Default::default(),
        fault: None,
    };
    let buffers = usize::from(fields.buffers);
    if buffers > BUFFERS {
        layout.fault = Some(Fault::Buffers {
            count: fields.buffers,
        });
        return Ok(Some(layout));
    }
    let mut header = [0; BUFFERS * BLOCK_BUFFER_BYTES];
    let header = &mut header[..buffers * BLOCK_BUFFER_BYTES];
    guest::read(call, block + BLOCK_MARKER_BYTES, header)?;
    let (strides, header) = header.split_at(2 * buffers);
    let (streams, counts) = header.split_at(buffers);
    let mut lists_address = block + BLOCK_MARKER_BYTES + (buffers * BLOCK_BUFFER_BYTES) as u64;
    for buffer in 0..buffers {
        let index = buffer as u8;
        let count = counts[buffer];
        if usize::from(count) > ENTRIES_PER_BUFFER {
            layout.fault = Some(Fault::Entries {
                buffer: index,
                count,
            });
            break;
        }
        let mut lists = vec![0; ENTRY_LISTS * usize::from(count)];
        guest::read(call, lists_address, &mut lists)?;
        lists_address += lists.len() as u64;
        let stride = u16::from_le_bytes([strides[2 * buffer], strides[2 * buffer + 1]]);
        layout.strides[buffer] = u32::from(stride);
        if stride == 0 || streams[buffer] != 0 {
            continue;
        }
        let (listed, lists) = lists.split_at(usize::from(count));
        let (firsts, components) = lists.split_at(usize::from(count));
        let words = match fields.entries {
            FeedbackEntries::Words => Ok(listed.to_vec()),
            FeedbackEntries::Outputs => output_words(index, listed, firsts, components),
        };
        match words.and_then(|words| captured_words(index, words, stride)) {
            Ok(words) => layout.locations[buffer] = words,
            Err(fault) => {
                layout.fault = Some(fault);
                break;
            }
        }
    }
    Ok(Some(layout))
}

/// The layout words of Ampere entries that name outputs, each with its first component and its
/// component count, as the console's driver forms them.
fn output_words(
    buffer: u8,
    outputs: &[u8],
    firsts: &[u8],
    components: &[u8],
) -> std::result::Result<Vec<u8>, Fault> {
    let mut words = Vec::new();
    for ((&output, &first), &count) in outputs.iter().zip(firsts).zip(components) {
        let base = if SKIPPING_ENTRIES.contains(&(output as i8)) {
            None
        } else {
            let fault = Fault::Output {
                buffer,
                output,
                components: count,
            };
            Some(*OUTPUT_WORDS.get(usize::from(output)).ok_or(fault)?)
        };
        words.extend(
            (first..first.wrapping_add(count))
                .map(|component| base.map_or(SKIPPED_WORD, |base| base.wrapping_add(component))),
        );
        if words.len() > MAX_LOCATIONS {
            return Err(Fault::Locations { buffer });
        }
    }
    Ok(words)
}

/// The words a buffer of `stride` bytes captures with the layout `words`. The GPU captures a
/// word per four bytes of stride from its layout table, where the console's driver writes the
/// layout in whole table words. Each captured word must be one translation captures, so that a
/// layout the host cannot capture with fails only a draw that captures.
fn captured_words(
    buffer: u8,
    mut words: Vec<u8>,
    stride: u16,
) -> std::result::Result<Vec<u8>, Fault> {
    if !captures_with_stride(u32::from(stride)) {
        return Err(Fault::Stride { buffer });
    }
    words.resize(words.len().next_multiple_of(LAYOUT_ENTRIES_PER_WORD), 0);
    let captured = usize::from(stride / STRIDE_BYTES_PER_WORD);
    if captured > words.len() {
        return Err(Fault::UnlistedWords { buffer });
    }
    words.truncate(captured);
    match words
        .iter()
        .find(|&&word| word != SKIPPED_WORD && !captures_output_word(word))
    {
        Some(&word) => Err(Fault::Word { buffer, word }),
        None => Ok(words),
    }
}

/// Appends the locations buffer `buffer` captures with `entries`, each an output, its
/// unidentified byte and its captured component count, to `locations`.
fn capture_entries(
    buffer: u8,
    entries: impl Iterator<Item = (u8, u8, u8)>,
    locations: &mut Vec<u8>,
) -> std::result::Result<(), Fault> {
    for (output, byte, components) in entries {
        if byte != 0 {
            return Err(Fault::EntryByte {
                buffer,
                value: byte,
            });
        }
        if !(FIRST_GENERIC..=LAST_GENERIC).contains(&output) || components > OUTPUT_COMPONENTS {
            return Err(Fault::Output {
                buffer,
                output,
                components,
            });
        }
        if locations.len() + usize::from(components) > MAX_LOCATIONS {
            return Err(Fault::Locations { buffer });
        }
        let first = GENERIC_LOCATION + OUTPUT_COMPONENTS * (output - FIRST_GENERIC);
        locations.extend((0..components).map(|component| first + component));
    }
    Ok(())
}

/// Appends `layout`, which NVN stage `stage` captures with, to a content.
pub(super) fn append(stage: Stage, layout: &Layout, bytes: &mut Vec<u8>) {
    bytes.push(stage as u8);
    bytes.extend_from_slice(&layout.fault.map_or([0; FAULT_RECORD_BYTES], Fault::encode));
    for (stride, locations) in layout.strides.iter().zip(&layout.locations) {
        bytes.extend_from_slice(&stride.to_le_bytes());
        bytes.push(locations.len() as u8);
        let start = bytes.len();
        bytes.extend_from_slice(locations);
        bytes.resize(start + MAX_LOCATIONS, 0);
    }
}

/// The NVN stage a content's layout `record` captures with, and what translation captures or
/// what the host cannot capture with.
pub(super) fn decode(record: &[u8]) -> (usize, std::result::Result<TransformFeedback, Fault>) {
    let (&stage, record) = record.split_first().expect("a layout record");
    let (fault, buffers) = record.split_at(FAULT_RECORD_BYTES);
    if let Some(fault) = Fault::decode(fault.try_into().expect("a fault record")) {
        return (usize::from(stage), Err(fault));
    }
    let mut buffers = buffers.chunks_exact(BUFFER_RECORD_BYTES).map(|buffer| {
        let stride = u32::from_le_bytes(buffer[..4].try_into().unwrap());
        let count = usize::from(buffer[4]);
        TransformFeedbackBuffer::capture(&buffer[5..5 + count], stride)
    });
    let capture = TransformFeedback::Enabled(std::array::from_fn(|_| {
        buffers.next().expect("a layout record holds every buffer")
    }));
    (usize::from(stage), Ok(capture))
}
