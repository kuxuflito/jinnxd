use crate::macro_engine::HleDevice;
use crate::threed_registers::{
    BIND_CONSTANT_BUFFER, FIRST_INSTANCE, VERTEX_ID_BASE, VERTEX_OFFSET,
};
use crate::{GuestDraw, MacroArgument};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownMacro {
    BindShaderProgram,
    ClearColor,
    ClearDepthStencil,
    DrawArraysInstanced,
    DrawElements,
    DrawElementsInstanced,
    DrawElementsIndirect,
    MultiDrawElementsIndirectCount,
    UpdateBlendState,
    UpdateColorMasks,
    UpdateUniformBufferState,
    UpdateUniformBufferStateCbu,
    UpdateUniformBufferStateCbuV2,
}
impl KnownMacro {
    /// The macro's number in records.
    pub(crate) fn code(self) -> u8 {
        self as u8
    }
    /// The macro of number `code`.
    pub(crate) fn from_code(code: u8) -> Self {
        RECOGNIZED[usize::from(code)].0
    }
    pub fn flush_skips(self) -> u32 {
        match self {
            Self::DrawElementsIndirect => 1,
            Self::MultiDrawElementsIndirectCount => 2,
            _ => 0,
        }
    }
}

/// Each recognized macro with the hash and byte length of its code, in the
/// order of `KnownMacro`'s variants.
const RECOGNIZED: [(KnownMacro, u128, usize); 13] = {
    use KnownMacro::*;
    [
        (
            BindShaderProgram,
            0x69131ed5019f08ef5d5efb912369f60bu128,
            0x68,
        ),
        (ClearColor, 0xB177E5D2EAE67FB0A9FB28D1DC43645Au128, 0x28),
        (
            ClearDepthStencil,
            0x8557032FE0C965FB1B96CB77D4879F4Fu128,
            0x24,
        ),
        (
            DrawArraysInstanced,
            0x34288C01DDA82202197FB416269DBC26u128,
            0x48,
        ),
        (DrawElements, 0x9353C9F41C1A244D3D7F32AE6C2702A7u128, 0x20),
        (
            DrawElementsInstanced,
            0x6CF570CF79DA74D61A501FD3D54EC8E0u128,
            0x5c,
        ),
        (
            DrawElementsIndirect,
            0xD35BBA07C23860A486A3E8E903AF8F45u128,
            0x7c,
        ),
        (
            MultiDrawElementsIndirectCount,
            0x35D0C95C61F5386F890AF57ED3FB1C37u128,
            0x19c,
        ),
        (
            UpdateBlendState,
            0x82167BEEAECB959F40F6D4E7B08D7640u128,
            0x28,
        ),
        (
            UpdateColorMasks,
            0x6E7724759A57333E9EE32420B8441DFDu128,
            0x24,
        ),
        (
            UpdateUniformBufferState,
            0x51C1CF906EC86F7C8EE66706049CB0B0u128,
            0x20,
        ),
        (
            UpdateUniformBufferStateCbu,
            0xA39E77FE19FE04ACA4592676A3E581A0u128,
            0x18,
        ),
        (
            UpdateUniformBufferStateCbuV2,
            0x35BACE455155D2C3392FA750489983D4u128,
            0x18,
        ),
    ]
};
const _: () = {
    let mut index = 0;
    while index < RECOGNIZED.len() {
        assert!(RECOGNIZED[index].0 as usize == index);
        index += 1;
    }
};

pub fn recognize_macro(code: &[u32]) -> Option<KnownMacro> {
    let mut bytes = [0; 0x19c];
    let count = code.len().min(bytes.len() / 4);
    for (word, bytes) in code[..count].iter().zip(bytes.chunks_exact_mut(4)) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    RECOGNIZED.into_iter().find_map(|(name, hash, length)| {
        (length <= count * 4 && xxhash_rust::xxh3::xxh3_128(&bytes[..length]) == hash)
            .then_some(name)
    })
}

/// Executes a recognized macro and discards unused FIFO arguments on success.
pub(crate) fn execute_hle<D: HleDevice>(
    kind: KnownMacro,
    arg0: u32,
    arguments: &mut VecDeque<MacroArgument>,
    device: &mut D,
) -> Result<(), D::Error> {
    let mut hle = Hle { device, arguments };
    match kind {
        KnownMacro::BindShaderProgram => hle.bind_shader_program(arg0)?,
        KnownMacro::ClearColor => hle.clear(arg0, 0x818 + ((arg0 >> 6) & 15) * 0x40)?,
        KnownMacro::ClearDepthStencil => hle.clear(arg0, 0x1230)?,
        KnownMacro::DrawArraysInstanced => hle.draw_arrays_instanced(arg0)?,
        KnownMacro::DrawElements => hle.draw_elements(arg0)?,
        KnownMacro::DrawElementsInstanced => hle.draw_elements_instanced(arg0, false)?,
        KnownMacro::DrawElementsIndirect => hle.draw_elements_instanced(arg0, true)?,
        KnownMacro::MultiDrawElementsIndirectCount => {
            hle.multi_draw_elements_indirect_count(arg0)?;
        }
        KnownMacro::UpdateBlendState => hle.update_blend_state(arg0)?,
        KnownMacro::UpdateColorMasks => hle.update_color_masks(arg0)?,
        KnownMacro::UpdateUniformBufferState => hle.update_uniform_buffer_state(arg0)?,
        KnownMacro::UpdateUniformBufferStateCbu => {
            hle.update_uniform_buffer_state_cbu(arg0, 24320)?
        }
        KnownMacro::UpdateUniformBufferStateCbuV2 => {
            hle.update_uniform_buffer_state_cbu(arg0, 28672)?;
        }
    }
    // HLE drains unused arguments, unlike the general interpreter.
    hle.arguments.clear();
    Ok(())
}

/// Recognized macro operations over the device and argument FIFO.
struct Hle<'a, D> {
    device: &'a mut D,
    arguments: &'a mut VecDeque<MacroArgument>,
}
impl<D: HleDevice> Hle<'_, D> {
    /// Consumes an argument, warning and returning zero when the FIFO is empty.
    fn fetch(&mut self) -> MacroArgument {
        self.arguments.pop_front().unwrap_or_else(|| {
            log::warn!(target: "Gpu", "Macro argument FIFO is empty; using zero");
            MacroArgument {
                address: 0,
                value: 0,
                unread: false,
            }
        })
    }
    /// Updates shader and uniform state only when the scratch program ID changes.
    fn bind_shader_program(&mut self, arg0: u32) -> Result<(), D::Error> {
        let scratch = 0x3470u32.wrapping_add(arg0.wrapping_mul(4));
        let last = self.device.read(scratch)?;
        let id = self.fetch().value;
        let offset = self.fetch().value;
        if last == id {
            self.fetch();
            self.fetch();
            return Ok(());
        }
        self.device.set_shader_offset(arg0, offset)?;
        let mask = 0xfffc0fffu32 << 2;
        self.device.write(scratch & mask, id)?;
        self.device
            .write(0x3488u32.wrapping_add(arg0.wrapping_mul(4)) & mask, offset)?;
        let stage = self.fetch().value;
        let address = self.fetch().value;
        self.device
            .set_uniform_buffer(65536, u64::from(address) << 8, None)?;
        self.device.write(
            BIND_CONSTANT_BUFFER.wrapping_add((stage & 0x7f) << 5) & mask,
            17,
        )
    }
    /// Selects a uniform buffer from the slot's scratch address and size.
    fn update_uniform_buffer_state(&mut self, arg0: u32) -> Result<(), D::Error> {
        let address = self
            .device
            .read(0x34a8u32.wrapping_add(arg0.wrapping_mul(4)))?;
        let size = self
            .device
            .read(0x34bcu32.wrapping_add(arg0.wrapping_mul(4)))?;
        self.device
            .set_uniform_buffer(size, u64::from(address) << 8, None)
    }
    /// Selects a uniform buffer at the scratch address and sets its write offset.
    fn update_uniform_buffer_state_cbu(&mut self, arg0: u32, size: u32) -> Result<(), D::Error> {
        let address = self.device.read(0x3460)?;
        self.device
            .set_uniform_buffer(size, u64::from(address) << 8, Some(arg0.wrapping_shl(2)))
    }
    /// Disables the logic operation and sets per-target blend enables.
    fn update_blend_state(&mut self, arg0: u32) -> Result<(), D::Error> {
        self.device.write(0x19c4, 0)?;
        self.device
            .set_blend_enable(std::array::from_fn(|i| (arg0 >> (i + 8)) & 1))
    }
    /// Unpacks two color masks per argument for eight render targets.
    fn update_color_masks(&mut self, arg0: u32) -> Result<(), D::Error> {
        let mut masks = [0; 8];
        let mut word = arg0;
        for pair in 0..4 {
            masks[pair * 2] = word & 0x1fff;
            masks[pair * 2 + 1] = (word >> 16) & 0x1fff;
            if pair != 3 {
                word = self.fetch().value;
            }
        }
        self.device.set_color_masks(masks)
    }
    /// Clears using the layer count stored at `offset`.
    fn clear(&mut self, arg0: u32, offset: u32) -> Result<(), D::Error> {
        let layers = self.device.read(offset)?;
        self.device.clear(arg0, layers)
    }
    /// Issues a non-indexed draw when the instance mask permits it, then
    /// resets the first instance, as the macro does on every path.
    fn draw_arrays_instanced(&mut self, arg0: u32) -> Result<(), D::Error> {
        let count = self.fetch().value;
        let instances = self.fetch().value;
        let first_vertex = self.fetch().value;
        let first_instance = self.fetch().value;
        if self.device.read(0x346c)? & instances != 0 {
            self.device.draw(
                GuestDraw::Direct {
                    count,
                    instances,
                    first: first_vertex,
                    vertex_offset: 0,
                    first_instance,
                    first_instance_id: 0,
                    indexed: false,
                    inline_index_count: 0,
                },
                arg0,
            )?;
        }
        self.device.write(FIRST_INSTANCE, 0)
    }
    /// Selects the index buffer and draws with the current vertex offset.
    fn draw_elements(&mut self, arg0: u32) -> Result<(), D::Error> {
        let upper = self.fetch().value;
        let lower = self.fetch().value;
        let index_type = self.fetch().value;
        let count = self.fetch().value;
        self.device
            .set_index_buffer(u64::from(upper) << 32 | u64::from(lower), index_type)?;
        let vertex_offset = self.device.read(VERTEX_OFFSET)? as i32;
        self.device.draw(
            GuestDraw::Direct {
                count,
                instances: 1,
                first: 0,
                vertex_offset,
                first_instance: 0,
                first_instance_id: 0,
                indexed: true,
                inline_index_count: 0,
            },
            arg0,
        )
    }
    /// Draws, then resets the draw parameters and the vertex ID base, as the
    /// macro does on every path: whether or not it draws and whatever the
    /// render condition, so the registers do not depend on guest memory.
    fn draw_elements_instanced(&mut self, arg0: u32, indirect: bool) -> Result<(), D::Error> {
        self.draw_indexed_instanced(arg0, indirect)?;
        for register in [VERTEX_ID_BASE, VERTEX_OFFSET, FIRST_INSTANCE] {
            self.device.write(register, 0)?;
        }
        Ok(())
    }
    /// Uses indirect arguments in guest memory when the GPU modified them;
    /// otherwise issues a direct indexed draw from the FIFO values when the
    /// instance mask permits it.
    fn draw_indexed_instanced(&mut self, arg0: u32, indirect: bool) -> Result<(), D::Error> {
        let count = self.fetch();
        let instances = self.fetch().value;
        let first = self.fetch().value;
        let vertex = self.fetch().value;
        let first_instance = self.fetch().value;
        if indirect && self.device.buffer_modified(count.address, 0x14)? {
            return self.device.draw(
                GuestDraw::Indirect {
                    address: count.address,
                    size: 0x14,
                    count_address: None,
                    max_count: 1,
                    stride: 0x14,
                    indexed: true,
                    index_count: first.wrapping_add(count.value),
                },
                arg0,
            );
        }
        if self.device.read(0x346c)? & instances == 0 {
            return Ok(());
        }
        self.device.draw(
            GuestDraw::Direct {
                count: count.value,
                instances,
                first,
                vertex_offset: vertex as i32,
                first_instance,
                first_instance_id: 0,
                indexed: true,
                inline_index_count: 0,
            },
            arg0,
        )
    }
    /// Builds a counted indirect draw from argument addresses and padded records.
    fn multi_draw_elements_indirect_count(&mut self, arg0: u32) -> Result<(), D::Error> {
        let end = self.fetch().value;
        let primitive = self.fetch().value;
        let padding = self.fetch().value as i32;
        let parameter = self.fetch().address;
        let stride = padding.wrapping_mul(4).wrapping_add(0x14);
        let mut count = end.wrapping_sub(arg0) as i32;
        if arg0 != 0 {
            let draw_count = self.device.read_memory(parameter)?;
            count = if draw_count <= arg0 {
                0
            } else {
                (count as u32).min(draw_count.wrapping_sub(arg0)) as i32
            };
        }
        if count == 0 {
            return Ok(());
        }
        let mut address = 0;
        let mut index_count = 0i32;
        for i in 0..count {
            let length = self.fetch();
            self.fetch();
            let first = self.fetch().value;
            self.fetch();
            self.fetch();
            if i == 0 {
                address = length.address;
            }
            index_count = index_count.max(length.value.wrapping_add(first) as i32);
            if i != count - 1 {
                for _ in 0..padding {
                    self.fetch();
                }
            }
        }
        self.device.draw(
            GuestDraw::Indirect {
                address,
                size: (i64::from(count) as u64).wrapping_mul(i64::from(stride) as u64),
                count_address: Some(parameter),
                max_count: count as u32,
                stride: stride as u32,
                indexed: true,
                index_count: index_count as u32,
            },
            primitive,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MacroDevice;
    /// The 3D calls the test device records.
    #[derive(Debug, PartialEq, Eq)]
    enum Call {
        UniformBuffer {
            size: u32,
            address: u64,
            offset: Option<u32>,
        },
        DrawIndirect {
            primitive: u32,
            address: u64,
            size: u64,
            count_address: Option<u64>,
            max_count: u32,
            stride: u32,
            index_count: u32,
        },
    }
    #[derive(Default)]
    struct Device {
        writes: Vec<(u32, u32)>,
        calls: Vec<Call>,
        modified: bool,
    }
    impl MacroDevice for Device {
        type Error = crate::ThreedError;
        fn read(&mut self, offset: u32) -> Result<u32, Self::Error> {
            Ok(match offset {
                0x346c => u32::MAX,
                0x1434 => 7,
                0x3460 => 0x12345678,
                _ => 1,
            })
        }
        fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
            self.writes.push((offset, value));
            Ok(())
        }
    }
    impl HleDevice for Device {
        fn set_shader_offset(&mut self, _: u32, _: u32) -> Result<(), Self::Error> {
            unreachable!("no macro of these tests calls it")
        }
        fn set_index_buffer(&mut self, _: u64, _: u32) -> Result<(), Self::Error> {
            unreachable!("no macro of these tests calls it")
        }
        fn set_blend_enable(&mut self, _: [u32; 8]) -> Result<(), Self::Error> {
            unreachable!("no macro of these tests calls it")
        }
        fn set_color_masks(&mut self, _: [u32; 8]) -> Result<(), Self::Error> {
            unreachable!("no macro of these tests calls it")
        }
        fn clear(&mut self, _: u32, _: u32) -> Result<(), Self::Error> {
            unreachable!("no macro of these tests calls it")
        }
        fn set_uniform_buffer(
            &mut self,
            size: u32,
            address: u64,
            offset: Option<u32>,
        ) -> Result<(), Self::Error> {
            self.calls.push(Call::UniformBuffer {
                size,
                address,
                offset,
            });
            Ok(())
        }
        fn draw(&mut self, draw: GuestDraw, primitive: u32) -> Result<(), Self::Error> {
            let GuestDraw::Indirect {
                address,
                size,
                count_address,
                max_count,
                stride,
                index_count,
                ..
            } = draw
            else {
                unreachable!("these tests draw indirect")
            };
            self.calls.push(Call::DrawIndirect {
                primitive,
                address,
                size,
                count_address,
                max_count,
                stride,
                index_count,
            });
            Ok(())
        }
        fn buffer_modified(&mut self, _address: u64, _size: u64) -> Result<bool, Self::Error> {
            Ok(self.modified)
        }
        fn read_memory(&mut self, _address: u64) -> Result<u32, Self::Error> {
            Ok(3)
        }
    }
    fn arguments(values: &[u32]) -> VecDeque<MacroArgument> {
        values
            .iter()
            .enumerate()
            .map(|(i, &value)| MacroArgument {
                address: 0x1000 + i as u64 * 4,
                value,
                unread: false,
            })
            .collect()
    }
    #[test]
    fn indirect_macro_retains_guest_argument_address() {
        let mut device = Device {
            modified: true,
            ..Default::default()
        };
        let mut fifo = arguments(&[5, 2, 11, 13, 17]);
        execute_hle(KnownMacro::DrawElementsIndirect, 4, &mut fifo, &mut device).unwrap();
        assert!(fifo.is_empty());
        assert_eq!(
            device.calls,
            vec![Call::DrawIndirect {
                primitive: 4,
                address: 0x1000,
                size: 20,
                count_address: None,
                max_count: 1,
                stride: 20,
                index_count: 16
            }]
        );
    }
    #[test]
    fn multi_draw_clamps_missing_draws_and_tracks_padding_addresses() {
        let mut device = Device::default();
        let mut fifo = arguments(&[5, 4, 1, 3, 7, 1, 13, 0, 0, 99, 11, 1, 17, 0, 0, 99, 29]);
        execute_hle(
            KnownMacro::MultiDrawElementsIndirectCount,
            1,
            &mut fifo,
            &mut device,
        )
        .unwrap();
        assert_eq!(
            device.calls,
            vec![Call::DrawIndirect {
                primitive: 4,
                address: 0x1010,
                size: 48,
                count_address: Some(0x100c),
                max_count: 2,
                stride: 24,
                index_count: 28
            }]
        );
        assert!(fifo.is_empty());
    }
    #[test]
    fn negative_draw_count_skips_fetches_and_wraps_the_range_size() {
        let mut device = Device::default();
        let mut fifo = arguments(&[u32::MAX, 4, 0, 2, 99, 1, 5, 0, 0]);
        execute_hle(
            KnownMacro::MultiDrawElementsIndirectCount,
            0,
            &mut fifo,
            &mut device,
        )
        .unwrap();
        assert_eq!(
            device.calls,
            vec![Call::DrawIndirect {
                primitive: 4,
                address: 0,
                size: u64::MAX - 19,
                count_address: Some(0x100c),
                max_count: u32::MAX,
                stride: 20,
                index_count: 0
            }]
        );
        assert!(fifo.is_empty());
    }
    #[test]
    fn negative_padding_does_not_consume_the_next_draw_arguments() {
        let mut device = Device::default();
        let mut fifo = arguments(&[2, 4, u32::MAX, 2, 3, 1, 5, 0, 0, 7, 1, 8, 0, 0]);
        execute_hle(
            KnownMacro::MultiDrawElementsIndirectCount,
            0,
            &mut fifo,
            &mut device,
        )
        .unwrap();
        assert_eq!(
            device.calls,
            vec![Call::DrawIndirect {
                primitive: 4,
                address: 0x1010,
                size: 32,
                count_address: Some(0x100c),
                max_count: 2,
                stride: 16,
                index_count: 15
            }]
        );
    }
    #[test]
    fn uniform_buffer_cbu_keeps_size_address_and_write_offset() {
        let mut device = Device::default();
        execute_hle(
            KnownMacro::UpdateUniformBufferStateCbuV2,
            9,
            &mut VecDeque::new(),
            &mut device,
        )
        .unwrap();
        assert_eq!(
            device.calls,
            vec![Call::UniformBuffer {
                size: 28672,
                address: 0x1234567800,
                offset: Some(36)
            }]
        );
    }
}

#[cfg(test)]
mod threed_tests {
    use super::*;
    use crate::MacroDevice;
    use crate::{GuestDraw, ThreedBackend, ThreedEngine, ThreedError, ThreedOperation};
    /// The 3D engine as a macro reaches it.
    struct EngineDevice<'a> {
        engine: &'a mut ThreedEngine,
        backend: &'a mut Backend,
    }
    impl MacroDevice for EngineDevice<'_> {
        type Error = ThreedError;
        fn read(&mut self, offset: u32) -> Result<u32, Self::Error> {
            self.engine.read(offset)
        }
        fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
            self.engine.write(offset, value, self.backend)
        }
    }
    impl HleDevice for EngineDevice<'_> {
        fn buffer_modified(&mut self, address: u64, size: u64) -> Result<bool, Self::Error> {
            self.backend.macro_buffer_modified(address, size)
        }
        fn read_memory(&mut self, address: u64) -> Result<u32, Self::Error> {
            self.backend.macro_read_memory(address)
        }
        fn set_shader_offset(&mut self, stage: u32, offset: u32) -> Result<(), Self::Error> {
            self.engine.set_shader_offset(stage, offset)
        }
        fn set_uniform_buffer(
            &mut self,
            size: u32,
            address: u64,
            offset: Option<u32>,
        ) -> Result<(), Self::Error> {
            self.engine.set_uniform_buffer(size, address, offset)
        }
        fn set_index_buffer(&mut self, address: u64, index_type: u32) -> Result<(), Self::Error> {
            self.engine.set_index_buffer(address, index_type)
        }
        fn set_blend_enable(&mut self, values: [u32; 8]) -> Result<(), Self::Error> {
            self.engine.set_blend_enable(values)
        }
        fn set_color_masks(&mut self, values: [u32; 8]) -> Result<(), Self::Error> {
            self.engine.set_color_masks(values)
        }
        fn clear(&mut self, argument: u32, layers: u32) -> Result<(), Self::Error> {
            self.engine.clear(argument, layers, self.backend)
        }
        fn draw(&mut self, draw: GuestDraw, primitive: u32) -> Result<(), Self::Error> {
            self.engine.draw(draw, primitive, self.backend)
        }
    }
    #[derive(Default)]
    struct Backend {
        clears: Vec<u32>,
        draws: Vec<GuestDraw>,
        /// Whether the render condition disables the draws: the reset must
        /// not depend on it.
        disabled: bool,
    }
    impl ThreedBackend for Backend {
        fn execute(&mut self, operation: &ThreedOperation) -> Result<(), ThreedError> {
            match operation {
                ThreedOperation::Clear { layers, .. } => self.clears.push(*layers),
                ThreedOperation::Draw { draw, .. } => self.draws.push(draw.clone()),
                _ => {}
            }
            Ok(())
        }
        fn macro_buffer_modified(
            &mut self,
            _address: u64,
            _size: u64,
        ) -> Result<bool, ThreedError> {
            Ok(true)
        }
        fn macro_read_memory(&mut self, _address: u64) -> Result<u32, ThreedError> {
            Ok(3)
        }
        fn last_draw_enabled(&self) -> bool {
            !self.disabled
        }
    }
    fn run(
        kind: KnownMacro,
        arg0: u32,
        values: &[u32],
        engine: &mut ThreedEngine,
        backend: &mut Backend,
    ) {
        let mut fifo = values
            .iter()
            .enumerate()
            .map(|(i, &value)| MacroArgument {
                address: 0x1000 + i as u64 * 4,
                value,
                unread: false,
            })
            .collect();
        let mut device = EngineDevice { engine, backend };
        execute_hle(kind, arg0, &mut fifo, &mut device).unwrap();
    }
    #[test]
    fn recognized_macros_update_threed_state_and_operations() {
        let mut engine = ThreedEngine::new();
        let mut backend = Backend::default();
        engine.set_shadow_control(0);
        for (offset, value) in [
            (0x346c, u32::MAX),
            (0x1434, 7),
            (0x3460, 0x12345678),
            (0x34a8, 0x5678),
            (0x34bc, 64),
            (0x818, 3),
            (0x1230, 5),
        ] {
            engine.write(offset, value, &mut backend).unwrap();
        }
        run(
            KnownMacro::BindShaderProgram,
            1,
            &[2, 0x1234, 0, 0x5678],
            &mut engine,
            &mut backend,
        );
        assert_eq!(engine.read(0x2044).unwrap(), 0x1234);
        assert_eq!(engine.read(0x3474).unwrap(), 2);
        run(
            KnownMacro::UpdateUniformBufferState,
            0,
            &[],
            &mut engine,
            &mut backend,
        );
        assert_eq!(engine.read(0x2380).unwrap(), 64);
        run(
            KnownMacro::UpdateUniformBufferStateCbu,
            9,
            &[],
            &mut engine,
            &mut backend,
        );
        assert_eq!(engine.read(0x2380).unwrap(), 24320);
        assert_eq!(engine.read(0x238c).unwrap(), 36);
        run(
            KnownMacro::UpdateUniformBufferStateCbuV2,
            11,
            &[],
            &mut engine,
            &mut backend,
        );
        assert_eq!(engine.read(0x2380).unwrap(), 28672);
        assert_eq!(engine.read(0x238c).unwrap(), 44);
        run(
            KnownMacro::UpdateBlendState,
            0x5500,
            &[],
            &mut engine,
            &mut backend,
        );
        assert_eq!(engine.read(0x19c4).unwrap(), 0);
        run(
            KnownMacro::UpdateColorMasks,
            0x0101_0101,
            &[0x1010101; 3],
            &mut engine,
            &mut backend,
        );
        run(KnownMacro::ClearColor, 0, &[], &mut engine, &mut backend);
        run(
            KnownMacro::ClearDepthStencil,
            3,
            &[],
            &mut engine,
            &mut backend,
        );
        run(
            KnownMacro::DrawArraysInstanced,
            4,
            &[3, 2, 7, 11],
            &mut engine,
            &mut backend,
        );
        run(
            KnownMacro::DrawElements,
            4,
            &[0, 0x2000, 1, 3],
            &mut engine,
            &mut backend,
        );
        assert_eq!(engine.read(0x17cc).unwrap(), 0x2000);
        assert_eq!(engine.read(0x17d8).unwrap(), 1);
        run(
            KnownMacro::DrawElementsInstanced,
            4,
            &[3, 2, 5, 7, 11],
            &mut engine,
            &mut backend,
        );
        run(
            KnownMacro::DrawElementsIndirect,
            4,
            &[3, 2, 5, 7, 11],
            &mut engine,
            &mut backend,
        );
        run(
            KnownMacro::MultiDrawElementsIndirectCount,
            0,
            &[1, 4, 0, 1, 3, 2, 5, 7, 11],
            &mut engine,
            &mut backend,
        );
        assert_eq!(backend.clears, [3, 5]);
        let draws = &backend.draws;
        assert_eq!(draws.len(), 5);
        assert!(matches!(
            draws[0],
            GuestDraw::Direct {
                first: 7,
                instances: 2,
                indexed: false,
                ..
            }
        ));
        assert!(matches!(
            draws[3],
            GuestDraw::Indirect {
                address: 0x1000,
                count_address: None,
                index_count: 8,
                ..
            }
        ));
        assert!(matches!(
            draws[4],
            GuestDraw::Indirect {
                address: 0x1010,
                count_address: Some(0x100c),
                max_count: 1,
                ..
            }
        ));
    }
    /// The console's draw macros reset the draw parameters on every path,
    /// also when the render condition disables the draw, the instance mask
    /// skips it or the arguments in guest memory make it indirect; and
    /// DrawElements, which writes none of them, keeps them.
    #[test]
    fn draw_macros_reset_draw_parameters_on_every_path() {
        let parameters = [VERTEX_ID_BASE, VERTEX_OFFSET, FIRST_INSTANCE];
        let cases = [
            (KnownMacro::DrawElementsInstanced, u32::MAX, true),
            (KnownMacro::DrawElementsInstanced, 0, false),
            (KnownMacro::DrawElementsIndirect, u32::MAX, false),
            (KnownMacro::DrawArraysInstanced, u32::MAX, true),
            (KnownMacro::DrawElements, u32::MAX, false),
        ];
        for (kind, instance_mask, disabled) in cases {
            let mut engine = ThreedEngine::new();
            let mut backend = Backend {
                disabled,
                ..Backend::default()
            };
            engine.set_shadow_control(0);
            engine.write(0x346c, instance_mask, &mut backend).unwrap();
            for register in parameters {
                engine.write(register, 9, &mut backend).unwrap();
            }
            run(kind, 4, &[3, 2, 5, 7, 11], &mut engine, &mut backend);
            let expected = match kind {
                KnownMacro::DrawArraysInstanced => [9, 9, 0],
                KnownMacro::DrawElements => [9; 3],
                _ => [0; 3],
            };
            let values = parameters.map(|register| engine.read(register).unwrap());
            assert_eq!(values, expected, "{kind:?} with mask {instance_mask:#x}");
        }
    }
}
