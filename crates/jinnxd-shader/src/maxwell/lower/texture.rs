use super::{DecodedInstruction, Encoding, InstructionContext, LoweringError};
use crate::ir::{
    AtomicOperation, Builder, ImageAtomicOperation, Opcode, Operation, TextureBinding,
    TextureInstruction, TextureKind, TextureLod, TextureOffset, Value,
};
use crate::maxwell::{TextureKey, TextureShape};
use rspirv::spirv::{Dim, ImageFormat};

fn read(b: &mut Builder, register: &mut u16) -> Value {
    let value = if *register >= 255 {
        Value::Constant(0)
    } else {
        Value::gpr(*register as u8)
    };
    *register += 1;
    b.emit(Opcode::Copy, [value])
}

fn instruction(kind: TextureKind, word: u64, bindless: bool, mask: u8) -> TextureInstruction {
    TextureInstruction {
        kind,
        lod: TextureLod::Level,
        offset: TextureOffset::None,
        binding: if bindless {
            TextureBinding::Bindless
        } else {
            TextureBinding::Guest(TextureKey {
                constant_buffer_slot: -1,
                handle: ((word >> 36) & 0x1fff) as i32,
            })
        },
        shape: Some(TextureShape {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
        }),
        mask,
        format: ImageFormat::Unknown,
        coherent: false,
        normalized: true,
        shader_comparison: None,
        shape_from_texture: false,
        scale_index: None,
    }
}

fn outputs(word: u64, mask: u8) -> Box<[Value]> {
    (u16::from(word as u8)..255)
        .take(mask.count_ones() as usize)
        .map(|r| Value::gpr(r as u8))
        .collect()
}

fn captured_buffer(context: Option<&InstructionContext<'_>>, word: u64) -> bool {
    context
        .and_then(|context| {
            context
                .resources()
                .texture(TextureKey {
                    constant_buffer_slot: -1,
                    handle: ((word >> 36) & 0x1fff) as i32,
                })
                .ok()
        })
        .is_some_and(|state| state.dimension == Dim::DimBuffer)
}

pub(super) fn sample(
    b: &mut Builder,
    op: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let word = op.word;
    let fetch = matches!(op.encoding, Encoding::Tld | Encoding::TldB);
    let bindless = matches!(op.encoding, Encoding::TexB | Encoding::TldB);
    let offset =
        word & (if fetch {
            1 << 35
        } else if bindless {
            1 << 36
        } else {
            1 << 54
        }) != 0;
    let dim = (word >> 28) & 7;
    let (mut dimension, coordinates) = match dim {
        0 | 1 => (Dim::Dim2D, 1),
        2 | 3 => (Dim::Dim2D, 2),
        4 => (Dim::Dim3D, 3),
        6 | 7 if !fetch => (Dim::DimCube, 3),
        _ => return Err(error()),
    };
    let array = matches!(dim, 1 | 3 | 7);
    if offset && dimension == Dim::DimCube {
        return Err(error());
    }
    let special = word & (1 << 50) != 0;
    let multisample = fetch && special;
    let shadow = !fetch && special;
    if multisample && dimension != Dim::Dim2D {
        return Err(error());
    }
    let lod = if fetch {
        if word & (1 << 55) != 0 { 3 } else { 1 }
    } else if bindless {
        (word >> 37) & 7
    } else {
        (word >> 55) & 7
    };
    if !matches!(lod, 0 | 1 | 2 | 3 | 6 | 7) {
        return Err(error());
    }
    let takes_buffer = fetch && dim == 0 && lod == 1 && !multisample && !offset;
    let buffer = takes_buffer && (bindless || captured_buffer(context, word));
    if buffer {
        dimension = Dim::DimBuffer;
    }
    let mask = ((word >> 31) & 15) as u8;
    let destinations = outputs(word, mask);
    if destinations.is_empty() {
        return Ok(());
    }
    let mut ra = u16::from((word >> 8) as u8);
    let mut rb = u16::from((word >> 20) as u8);
    let mut sources = Vec::new();
    if bindless {
        sources.push(read(b, &mut rb));
    }
    let layer = array.then(|| read(b, &mut ra));
    sources.extend((0..coordinates).map(|_| read(b, &mut ra)));
    if coordinates == 1 && !buffer {
        sources.push(Value::Constant(0));
    }
    if let Some(layer) = layer {
        sources.push(layer);
    }
    // The LOD register precedes the depth reference, but the operation takes it after.
    let level = if lod <= 1 {
        Value::Constant(0)
    } else {
        read(b, &mut rb)
    };
    let packed = offset.then(|| read(b, &mut rb));
    if shadow {
        sources.push(read(b, &mut rb));
    }
    if !buffer && lod != 0 {
        sources.push(if multisample { read(b, &mut rb) } else { level });
    }
    if let Some(packed) = packed {
        offsets(b, &mut sources, packed, coordinates, coordinates == 1, 0);
    }
    let mut texture = instruction(
        if fetch {
            TextureKind::Fetch
        } else {
            TextureKind::Sample
        },
        word,
        bindless,
        mask,
    );
    texture.shape_from_texture = takes_buffer && !bindless;
    texture.lod = match lod {
        0 => TextureLod::Implicit,
        2 | 6 => TextureLod::Bias,
        _ => TextureLod::Level,
    };
    texture.offset = if offset {
        TextureOffset::Single
    } else {
        TextureOffset::None
    };
    texture.shape = Some(TextureShape {
        dimension,
        array,
        multisample,
        shadow,
    });
    b.operations.push(Operation {
        opcode: Opcode::Texture(texture),
        destinations,
        sources: sources.into(),
    });
    Ok(())
}

pub(super) fn compact(
    b: &mut Builder,
    op: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let word = op.word;
    let dest = word as u8;
    let dest2 = (word >> 28) as u8;
    if dest == 255 && dest2 == 255 {
        return Ok(());
    }
    let fetch = matches!(op.encoding, Encoding::Tlds | Encoding::TldsF16);
    let half = matches!(op.encoding, Encoding::TexsF16 | Encoding::TldsF16);
    let target = (word >> 53) & 15;
    if !(if fetch {
        matches!(target, 0 | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 12)
    } else {
        matches!(target, 0..=13)
    }) {
        return Err(error());
    }
    let mut ra = u16::from((word >> 8) as u8);
    let mut rb = u16::from((word >> 20) as u8);
    let array = if fetch {
        target == 8
    } else {
        matches!(target, 7..=9)
    };
    let shadow = !fetch && matches!(target, 4..=6 | 9);
    let multisample = fetch && target == 6;
    let takes_buffer = fetch && target == 0;
    let buffer = takes_buffer && captured_buffer(context, word);
    let dimension = if buffer {
        Dim::DimBuffer
    } else if (fetch && target == 7) || (!fetch && matches!(target, 10 | 11)) {
        Dim::Dim3D
    } else if !fetch && matches!(target, 12 | 13) {
        Dim::DimCube
    } else {
        Dim::Dim2D
    };
    let mut sources = Vec::new();
    if buffer {
        sources.push(read(b, &mut ra));
    } else if array {
        let layer = read(b, &mut ra);
        sources.push(if fetch {
            read(b, &mut rb)
        } else {
            read(b, &mut ra)
        });
        sources.push(read(b, &mut rb));
        sources.push(layer);
        if shadow {
            sources.push(read(b, &mut rb));
        }
        if fetch || target != 7 {
            sources.push(Value::Constant(0));
        }
    } else {
        sources.push(read(b, &mut ra));
        if target == 0 || (fetch && target == 1) {
            sources.push(Value::Constant(0));
        } else {
            sources.push(if matches!(target, 1 | 2) {
                read(b, &mut rb)
            } else {
                read(b, &mut ra)
            });
        }
        if dimension == Dim::Dim3D || dimension == Dim::DimCube {
            sources.push(read(b, &mut rb));
        }
        let level = if (fetch && matches!(target, 1 | 5 | 6 | 12))
            || (!fetch && matches!(target, 3 | 5 | 13))
        {
            read(b, &mut rb)
        } else {
            Value::Constant(0)
        };
        if shadow {
            sources.push(read(b, &mut rb));
        }
        if fetch || !matches!(target, 1 | 4 | 10 | 12) {
            sources.push(level);
        }
    }
    let offset = fetch && matches!(target, 4 | 12);
    if offset {
        let packed = read(b, &mut rb);
        offsets(b, &mut sources, packed, 2, false, 0);
    }
    const MASKS: [[u8; 8]; 2] = [[1, 2, 4, 8, 3, 9, 10, 12], [7, 11, 13, 14, 15, 0, 0, 0]];
    let mask = MASKS[usize::from(dest2 != 255)][((word >> 50) & 7) as usize];
    let mut texture = instruction(
        if fetch {
            TextureKind::Fetch
        } else {
            TextureKind::Sample
        },
        word,
        false,
        mask,
    );
    texture.shape_from_texture = takes_buffer;
    texture.lod = if !fetch && matches!(target, 1 | 4 | 7 | 10 | 12) {
        TextureLod::Implicit
    } else {
        TextureLod::Level
    };
    texture.offset = if offset {
        TextureOffset::Single
    } else {
        TextureOffset::None
    };
    texture.shape = Some(TextureShape {
        dimension,
        array,
        multisample,
        shadow,
    });
    let values = b.emit_many(
        Opcode::Texture(texture),
        mask.count_ones() as usize,
        sources,
    );
    compact_outputs(b, values, dest, dest2, half);
    Ok(())
}

fn compact_outputs(b: &mut Builder, values: Vec<Value>, dest: u8, dest2: u8, half: bool) {
    if half {
        let mut lanes = [Value::Constant(0); 4];
        for (index, value) in values.into_iter().enumerate() {
            lanes[index] = value;
        }
        for (register, pair) in [(dest, &lanes[..2]), (dest2, &lanes[2..])] {
            let packed = b.emit(Opcode::PackF16, [pair[0], pair[1]]);
            b.copy(Value::gpr(register), packed);
        }
        return;
    }
    for (index, value) in values.into_iter().enumerate() {
        let register = if index < 2 { dest } else { dest2 };
        let register = if register < 255 {
            register + (index & 1) as u8
        } else {
            255
        };
        b.copy(Value::gpr(register), value);
    }
}

pub(super) fn gather(b: &mut Builder, op: DecodedInstruction) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let word = op.word;
    let compact = matches!(op.encoding, Encoding::Tld4s | Encoding::Tld4sF16);
    let bindless = op.encoding == Encoding::Tld4B;
    let dim = if compact { 2 } else { (word >> 28) & 7 };
    let (dimension, spatial) = match dim {
        0 | 1 => (Dim::Dim2D, 1),
        2 | 3 => (Dim::Dim2D, 2),
        6 | 7 => (Dim::DimCube, 3),
        _ => return Err(error()),
    };
    let array = matches!(dim, 1 | 3 | 7);
    let shadow = word & (1 << 50) != 0;
    let offset = if compact {
        (word >> 51) & 1
    } else if bindless {
        (word >> 36) & 3
    } else {
        (word >> 54) & 3
    };
    if offset == 3 || (offset != 0 && dimension == Dim::DimCube) {
        return Err(error());
    }
    let component = if shadow {
        None
    } else {
        Some(
            ((word
                >> if compact {
                    52
                } else if bindless {
                    38
                } else {
                    56
                })
                & 3) as u8,
        )
    };
    let dest = word as u8;
    let dest2 = (word >> 28) as u8;
    let mask = if compact {
        if dest2 == 255 { 3 } else { 15 }
    } else {
        ((word >> 31) & 15) as u8
    };
    if (!compact && outputs(word, mask).is_empty()) || (compact && dest == 255 && dest2 == 255) {
        return Ok(());
    }
    let mut ra = u16::from((word >> 8) as u8);
    let mut rb = u16::from((word >> 20) as u8);
    let layer = array.then(|| read(b, &mut ra));
    let mut sources = Vec::new();
    if bindless {
        sources.push(read(b, &mut rb));
    }
    sources.push(read(b, &mut ra));
    for _ in 1..spatial {
        sources.push(if compact && !shadow && offset == 0 {
            read(b, &mut rb)
        } else {
            read(b, &mut ra)
        });
    }
    if spatial == 1 {
        sources.push(Value::Constant(0));
    }
    if let Some(layer) = layer {
        sources.push(layer);
    }
    let first = (offset != 0).then(|| read(b, &mut rb));
    let second = (offset == 2).then(|| read(b, &mut rb));
    if shadow {
        sources.push(read(b, &mut rb));
    }
    if let Some(first) = first {
        let vectors = if offset == 2 { 4 } else { 1 };
        for index in 0..spatial * vectors {
            let packed = if index < 4 { first } else { second.unwrap() };
            sources.push(b.emit(
                Opcode::BitfieldExtractS32,
                [
                    packed,
                    Value::Constant((index as u32 & 3) * 8),
                    Value::Constant(6),
                ],
            ));
        }
        // A 1D gather widened to 2D gets zero Y offsets, appended after the original offset words.
        if spatial == 1 {
            sources.extend((0..vectors).map(|_| Value::Constant(0)));
        }
    }
    let mut texture = instruction(TextureKind::Gather { component }, word, bindless, mask);
    texture.shape = Some(TextureShape {
        dimension,
        array,
        multisample: false,
        shadow,
    });
    texture.offset = match offset {
        0 => TextureOffset::None,
        1 => TextureOffset::Single,
        _ => TextureOffset::Four,
    };
    if compact {
        let values = b.emit_many(
            Opcode::Texture(texture),
            mask.count_ones() as usize,
            sources,
        );
        compact_outputs(b, values, dest, dest2, op.encoding == Encoding::Tld4sF16);
    } else {
        b.operations.push(Operation {
            opcode: Opcode::Texture(texture),
            destinations: outputs(word, mask),
            sources: sources.into(),
        });
    }
    Ok(())
}

pub(super) fn lod_query(b: &mut Builder, op: DecodedInstruction) -> Result<(), LoweringError> {
    let word = op.word;
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let dim = (word >> 28) & 7;
    let (dimension, spatial) = match dim {
        0 | 1 => (Dim::Dim2D, 1),
        2 | 3 => (Dim::Dim2D, 2),
        4 => (Dim::Dim3D, 3),
        6 | 7 => (Dim::DimCube, 3),
        _ => return Err(error()),
    };
    let array = matches!(dim, 1 | 3 | 7);
    let bindless = op.encoding == Encoding::TmmlB;
    let mut ra = u16::from((word >> 8) as u8);
    let mut rb = u16::from((word >> 20) as u8);
    let mut sources = Vec::new();
    if bindless {
        sources.push(read(b, &mut rb));
    }
    let layer = array.then(|| read(b, &mut ra));
    sources.extend((0..spatial).map(|_| read(b, &mut ra)));
    if spatial == 1 {
        sources.push(Value::Constant(0));
    }
    if let Some(layer) = layer {
        sources.push(layer);
    }
    let mask = ((word >> 31) & 15) as u8;
    let mut dest = u16::from(word as u8);
    for component in 0..4 {
        if mask & (1 << component) == 0 || dest >= 255 {
            continue;
        }
        let value = if component >= 2 {
            Value::Constant(0)
        } else {
            let mut texture =
                instruction(TextureKind::QueryLod, word, bindless, 1 << (component ^ 1));
            texture.shape = Some(TextureShape {
                dimension,
                array,
                multisample: false,
                shadow: false,
            });
            let value = b.emit(Opcode::Texture(texture), sources.clone());
            let scaled = b.emit(
                Opcode::MultiplyF32,
                [value, Value::Constant(256f32.to_bits())],
            );
            b.emit(Opcode::ConvertF32ToS32, [scaled])
        };
        b.copy(Value::gpr(dest as u8), value);
        dest += 1;
    }
    Ok(())
}

fn offsets(
    b: &mut Builder,
    sources: &mut Vec<Value>,
    packed: Value,
    count: usize,
    widened: bool,
    start: u32,
) {
    for component in 0..count {
        sources.push(b.emit(
            Opcode::BitfieldExtractS32,
            [
                packed,
                Value::Constant(start + component as u32 * 4),
                Value::Constant(4),
            ],
        ));
    }
    if widened {
        sources.push(Value::Constant(0));
    }
}

pub(super) fn gradients(b: &mut Builder, op: DecodedInstruction) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let word = op.word;
    let bindless = op.encoding == Encoding::TxdB;
    let dim = (word >> 28) & 7;
    let (dimension, count) = match dim {
        0 | 1 => (Dim::Dim2D, 1),
        2 | 3 => (Dim::Dim2D, 2),
        4 => (Dim::Dim3D, 3),
        6 | 7 => (Dim::DimCube, 3),
        _ => return Err(error()),
    };
    let offset = word & (1 << 35) != 0;
    if offset && dimension == Dim::DimCube {
        return Err(error());
    }
    let mask = ((word >> 31) & 15) as u8;
    let destinations = outputs(word, mask);
    if destinations.is_empty() {
        return Ok(());
    }
    let mut ra = u16::from((word >> 8) as u8);
    let mut rb = u16::from((word >> 20) as u8);
    let mut sources = Vec::new();
    if bindless {
        sources.push(read(b, &mut ra));
    }
    sources.extend((0..count).map(|_| read(b, &mut ra)));
    if count == 1 {
        sources.push(Value::Constant(0));
    }
    let packed = read(b, &mut ra);
    let array = matches!(dim, 1 | 3 | 7);
    if array {
        sources.push(b.emit(Opcode::BitwiseAnd, [packed, Value::Constant(0xffff)]));
    }
    // The guest interleaves the gradients by axis: dP/dx then dP/dy of each
    // coordinate. The shared order is every dP/dx, then every dP/dy.
    let gradients: Vec<_> = (0..2 * count).map(|_| read(b, &mut rb)).collect();
    for derivative in 0..2 {
        sources.extend(gradients.iter().skip(derivative).step_by(2));
        if count == 1 {
            sources.push(Value::Constant(0));
        }
    }
    if offset {
        offsets(b, &mut sources, packed, count, count == 1, 16);
    }
    let mut texture = instruction(TextureKind::Sample, word, bindless, mask);
    texture.lod = TextureLod::Grad;
    texture.offset = if offset {
        TextureOffset::Single
    } else {
        TextureOffset::None
    };
    texture.shape = Some(TextureShape {
        dimension,
        array,
        multisample: false,
        shadow: false,
    });
    b.operations.push(Operation {
        opcode: Opcode::Texture(texture),
        destinations,
        sources: sources.into(),
    });
    Ok(())
}

pub(super) fn query(b: &mut Builder, op: DecodedInstruction) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let word = op.word;
    if word as u8 == 255 {
        return Ok(());
    }
    let bindless = op.encoding == Encoding::TxqB;
    let query = (word >> 22) & 63;
    let mask = ((word >> 31) & 15) as u8;
    if !matches!(query, 1 | 2) || (query == 2 && mask & 4 == 0) {
        return Err(error());
    }
    let mut ra = u16::from((word >> 8) as u8);
    let handle = bindless.then(|| read(b, &mut ra));
    let lod = read(b, &mut ra);
    let mut register = u16::from(word as u8);
    for component in 0..4 {
        if mask & (1 << component) == 0 {
            continue;
        }
        if register >= 255 {
            break;
        }
        if query == 1 || component == 2 {
            let kind = if query == 2 {
                TextureKind::QuerySamples
            } else if component == 3 {
                TextureKind::QueryLevels
            } else {
                TextureKind::QuerySize
            };
            let mut texture = instruction(
                kind,
                word,
                bindless,
                if kind == TextureKind::QuerySize {
                    1 << component
                } else {
                    1
                },
            );
            texture.shape = bindless.then_some(TextureShape {
                dimension: if query == 2 || mask & 4 == 0 {
                    Dim::Dim2D
                } else {
                    Dim::Dim3D
                },
                array: false,
                multisample: query == 2,
                shadow: false,
            });
            let mut sources = Vec::new();
            if let Some(handle) = handle {
                sources.push(handle);
            }
            sources.push(lod);
            let value = b.emit(Opcode::Texture(texture), sources);
            b.copy(Value::gpr(register as u8), value);
        }
        register += 1;
    }
    Ok(())
}

pub(super) fn surface(b: &mut Builder, op: DecodedInstruction) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: op.address,
        encoding: op.encoding,
    };
    let word = op.word;
    let dim = (word >> 33) & 7;
    let (dimension, coordinates) = match dim {
        0 | 2 => (Dim::Dim2D, 1),
        1 => (Dim::DimBuffer, 1),
        3 | 4 => (Dim::Dim2D, 2),
        5 => (Dim::Dim3D, 3),
        _ => return Err(error()),
    };
    let array = matches!(dim, 2 | 4);
    let load = matches!(
        op.encoding,
        Encoding::Suld | Encoding::SuldB | Encoding::SuldD | Encoding::SuldDB
    );
    let store = matches!(
        op.encoding,
        Encoding::Sust | Encoding::SustB | Encoding::SustD | Encoding::SustDB
    );
    let sized = matches!(
        op.encoding,
        Encoding::SuldD | Encoding::SuldDB | Encoding::SustD | Encoding::SustDB
    );
    let surface_size = ((word >> 20) & 7) as usize;
    let cas = matches!(op.encoding, Encoding::SuatomCas | Encoding::SuatomCasB);
    let reduction = matches!(op.encoding, Encoding::Sured | Encoding::SuredB);
    let bindless = matches!(
        op.encoding,
        Encoding::SuldB
            | Encoding::SuldDB
            | Encoding::SustB
            | Encoding::SustDB
            | Encoding::SuatomB
            | Encoding::SuatomB2
            | Encoding::SuatomCasB
            | Encoding::SuredB
    );
    let mask = if sized {
        match surface_size {
            5 => 3,
            6 | 7 => 15,
            _ => 1,
        }
    } else if load || store {
        ((word >> 20) & 15) as u8
    } else {
        1
    };
    let size = if reduction {
        (word >> 20) & 7
    } else if matches!(
        op.encoding,
        Encoding::SuatomB | Encoding::SuatomB2 | Encoding::SuatomCasB
    ) {
        (word >> 36) & 7
    } else {
        (word >> 51) & 7
    };
    let mut texture = instruction(
        if load {
            TextureKind::Load
        } else {
            TextureKind::Store
        },
        word,
        bindless,
        mask,
    );
    texture.shape = Some(TextureShape {
        dimension,
        array,
        multisample: false,
        shadow: false,
    });
    if load || store {
        texture.coherent = (word >> 24) & 3 == 1;
    } else {
        // SD64 retains the queried scalar image format and single-word result.
        if !matches!(size, 0 | 1 | 6 | 7) {
            return Err(error());
        }
        texture.format = if size == 1 {
            ImageFormat::R32i
        } else if size == 0 {
            ImageFormat::R32ui
        } else {
            ImageFormat::Unknown
        };
        let signed = texture.format == ImageFormat::R32i;
        use AtomicOperation::*;
        use ImageAtomicOperation::*;
        let atomic = if cas {
            CompareExchange
        } else {
            match if reduction {
                (word >> 24) & 7
            } else {
                (word >> 29) & 15
            } {
                0 => Word(Add),
                1 => Word(if signed { MinS32 } else { MinU32 }),
                2 => Word(if signed { MaxS32 } else { MaxU32 }),
                3 => Increment,
                4 => Decrement,
                5 => Word(And),
                6 => Word(Or),
                7 => Word(Xor),
                8 => Word(Exchange),
                _ => return Err(error()),
            }
        };
        texture.kind = TextureKind::Atomic(atomic);
    }
    if sized {
        texture.format = [
            ImageFormat::R8ui,
            ImageFormat::R8i,
            ImageFormat::R16ui,
            ImageFormat::R16i,
            ImageFormat::R32ui,
            ImageFormat::Rg32ui,
            ImageFormat::Rgba32ui,
            ImageFormat::Rgba32ui,
        ][surface_size];
    }
    let mut ra = u16::from((word >> 8) as u8);
    let mut rb = u16::from(if reduction || store {
        word as u8
    } else {
        (word >> 20) as u8
    });
    let mut sources = Vec::new();
    if bindless {
        sources.push(b.emit(Opcode::Copy, [Value::gpr((word >> 39) as u8)]));
    }
    sources.extend((0..coordinates).map(|_| read(b, &mut ra)));
    if coordinates == 1 && dimension != Dim::DimBuffer {
        sources.push(Value::Constant(0));
    }
    if array {
        sources.push(read(b, &mut ra));
    }
    let byte_address = if sized || reduction {
        word & (1 << 23) != 0
    } else if !load && !store {
        word & (1 << 28) != 0
    } else {
        false
    };
    if byte_address {
        let shift = if sized {
            [0, 0, 1, 1, 2, 3, 4, 4][surface_size]
        } else if size == 7 {
            3
        } else {
            2
        };
        let index = usize::from(bindless);
        sources[index] = b.binary(
            Opcode::ShiftRightS32,
            sources[index],
            Value::Constant(shift),
        );
    }
    if store {
        for _ in 0..mask.count_ones() {
            sources.push(read(b, &mut rb));
        }
    }
    if !load && !store {
        if cas {
            sources.push(read(b, &mut rb));
        }
        sources.push(read(b, &mut rb));
    }
    if load {
        let destinations = outputs(word, mask);
        if !destinations.is_empty() {
            if sized && surface_size < 4 {
                let value = b.emit(Opcode::Texture(texture), sources);
                let value = b.emit(
                    if surface_size & 1 != 0 {
                        Opcode::BitfieldExtractS32
                    } else {
                        Opcode::BitfieldExtractU32
                    },
                    [
                        value,
                        Value::Constant(0),
                        Value::Constant(if surface_size < 2 { 8 } else { 16 }),
                    ],
                );
                b.copy(destinations[0], value);
            } else {
                b.operations.push(Operation {
                    opcode: Opcode::Texture(texture),
                    destinations,
                    sources: sources.into(),
                });
            }
        }
    } else if store {
        b.effect(Opcode::Texture(texture), sources);
    } else if reduction {
        // The reduction yields an unused old value even though SURED has no destination register.
        b.emit(Opcode::Texture(texture), sources);
    } else {
        let value = b.emit(Opcode::Texture(texture), sources);
        b.copy(Value::gpr(word as u8), value);
    }
    Ok(())
}
