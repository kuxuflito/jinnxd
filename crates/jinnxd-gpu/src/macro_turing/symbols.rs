//! The symbolic values of an interpreted Turing macro invocation: values
//! the front has not read, which the machine passes on, stores and emits
//! without reading, and reads where a use needs them.
use super::decode::{Group, Operation, OutputValue, REGISTERS, Register};
use super::{Flow, Machine, MemoryMethod};
use crate::macro_engine::{MacroDevice, MacroError, MacroSymbol};

/// Which registers, loads and ALU results of an interpreted invocation hold
/// symbolic values, and their symbols; the machine keeps zero as their values.
#[derive(Default)]
pub(super) struct Symbols {
    registers: [Option<MacroSymbol>; REGISTERS],
    loads: [Option<MacroSymbol>; 2],
    results: [Option<MacroSymbol>; 2],
    /// The CALL_MME_MACRO value's symbol, while it waits for its load.
    first: Option<MacroSymbol>,
    /// The address of the CALL_MME_MACRO value when it was not read.
    first_unread: Option<u64>,
    /// Runs of the call's unread command words read so far, by first
    /// address.
    read: Vec<(u64, Vec<u32>)>,
}
impl Symbols {
    /// The symbols of a call whose CALL_MME_MACRO value at `address` was
    /// not read.
    pub(super) fn with_unread_first(address: u64) -> Self {
        Self {
            first: Some(MacroSymbol::Command(address)),
            first_unread: Some(address),
            ..Self::default()
        }
    }
    /// ALU `index`'s result holds `symbol`, or a concrete value, and so
    /// does its destination register.
    pub(super) fn set_result(
        &mut self,
        index: usize,
        symbol: Option<MacroSymbol>,
        destination: Register,
    ) {
        self.results[index] = symbol;
        if let Register::General(register) = destination {
            self.registers[register as usize] = symbol;
        }
    }
    /// General register `index` holds a concrete value.
    pub(super) fn clear_register(&mut self, index: u8) {
        self.registers[usize::from(index)] = None;
    }
    /// The command word at `address` when a read of its run has taken it.
    fn read_word(&self, address: u64) -> Option<u32> {
        self.read.iter().find_map(|(start, words)| {
            let index = address.checked_sub(*start)? / 4;
            words.get(index as usize).copied()
        })
    }
}

impl Machine<'_> {
    /// The next parameter, as `load`, with its symbol when it is unread.
    pub(super) fn load_symbolic(&mut self) -> Result<(u32, Option<MacroSymbol>), MacroError> {
        if let Some(word) = self.memory.pop_fifo() {
            return Ok((word, None));
        }
        if self.first_pending != 0 {
            self.first_pending = 0;
            let symbol = self
                .symbols
                .as_deref_mut()
                .and_then(|symbols| symbols.first.take());
            return Ok(self.command_value(self.first, symbol));
        }
        let argument = self
            .arguments
            .get(self.next)
            .ok_or(MacroError::MissingArgument)?;
        self.next += 1;
        Ok(self.command_value(
            argument.value,
            argument
                .unread
                .then_some(MacroSymbol::Command(argument.address)),
        ))
    }

    /// A parameter's value, or its symbol while its word is unread.
    fn command_value(&self, value: u32, symbol: Option<MacroSymbol>) -> (u32, Option<MacroSymbol>) {
        match (symbol, self.symbols.as_deref()) {
            (Some(MacroSymbol::Command(address)), Some(symbols)) => {
                match symbols.read_word(address) {
                    Some(word) => (word, None),
                    None => (value, symbol),
                }
            }
            _ => (value, symbol),
        }
    }

    /// The unread command word at `address`. The first read of an unread
    /// word reads every unread word of its run of consecutive words, as
    /// the buffer's fetch would have, and keeps them.
    fn read_command<D: MacroDevice>(
        &mut self,
        address: u64,
        device: &mut D,
    ) -> Result<u32, D::Error> {
        let symbols = self
            .symbols
            .as_deref_mut()
            .expect("an unread word belongs to a symbolic invocation");
        if let Some(word) = symbols.read_word(address) {
            return Ok(word);
        }
        let unread = symbols.first_unread.into_iter().chain(
            self.arguments
                .iter()
                .filter(|argument| argument.unread)
                .map(|argument| argument.address),
        );
        let mut run: Option<(u64, usize)> = None;
        for next in unread {
            run = match run {
                Some((start, count)) if next == start + count as u64 * 4 => {
                    Some((start, count + 1))
                }
                Some((start, count)) if (start..start + count as u64 * 4).contains(&address) => {
                    break;
                }
                _ => Some((next, 1)),
            };
        }
        let (start, count) = run
            .filter(|(start, count)| (*start..start + *count as u64 * 4).contains(&address))
            .expect("an unread word's symbol names one of the call's words");
        let mut words = vec![0; count];
        device.read_command(start, &mut words)?;
        let word = words[((address - start) / 4) as usize];
        symbols.read.push((start, words));
        Ok(word)
    }

    /// Loads the next parameter into LOAD0 or LOAD1.
    pub(super) fn load_into(&mut self, index: usize) -> Result<(), MacroError> {
        let (value, symbol) = self.load_symbolic()?;
        self.loads[index] = value;
        match self.symbols.as_deref_mut() {
            Some(symbols) => symbols.loads[index] = symbol,
            None if symbol.is_some() => return Err(MacroError::UnreadValue),
            None => {}
        }
        Ok(())
    }

    /// The symbol of `register`'s value when it is symbolic.
    pub(super) fn symbol(&self, register: Register) -> Option<MacroSymbol> {
        let symbols = self.symbols.as_deref()?;
        match register {
            Register::General(index) => symbols.registers[index as usize],
            Register::Load0 => symbols.loads[0],
            Register::Load1 => symbols.loads[1],
            _ => None,
        }
    }

    /// The symbol of an output's value when it is symbolic.
    pub(super) fn output_symbol(&self, value: OutputValue) -> Option<MacroSymbol> {
        let symbols = self.symbols.as_deref()?;
        match value {
            OutputValue::Alu(index) => symbols.results[index],
            OutputValue::Load(index) => symbols.loads[index],
            _ => None,
        }
    }

    /// Reads the value of `symbol` and gives it to every register, load,
    /// result and data RAM word that holds the symbol.
    pub(super) fn settle<D: MacroDevice>(
        &mut self,
        symbol: MacroSymbol,
        device: &mut D,
    ) -> Result<u32, D::Error> {
        let value = match symbol {
            MacroSymbol::Command(address) => self.read_command(address, device)?,
            MacroSymbol::DataRam(word) => device.read_data_ram(word)?,
        };
        if let Some(symbols) = self.symbols.as_deref_mut() {
            let settle = |held: &mut Option<MacroSymbol>, slot: &mut u32| {
                if *held == Some(symbol) {
                    *held = None;
                    *slot = value;
                }
            };
            for (held, slot) in symbols.registers.iter_mut().zip(&mut self.registers) {
                settle(held, slot);
            }
            for (held, slot) in symbols.loads.iter_mut().zip(&mut self.loads) {
                settle(held, slot);
            }
            for (held, slot) in symbols.results.iter_mut().zip(&mut self.results) {
                settle(held, slot);
            }
            settle(&mut symbols.first, &mut self.first);
        }
        if let MacroSymbol::DataRam(word) = symbol {
            self.memory.settle(u32::from(word), value);
        }
        Ok(value)
    }

    /// The value of `register` for a use that needs it, reading a symbolic
    /// value.
    pub(super) fn concrete<D: MacroDevice>(
        &mut self,
        group: &Group,
        alu: usize,
        register: Register,
        device: &mut D,
    ) -> Result<u32, D::Error> {
        match self.symbol(register) {
            Some(symbol) => self.settle(symbol, device),
            None => Ok(self.read(group, alu, register)?),
        }
    }

    /// Runs ALU `index` of `group` in a symbolic invocation, on operands
    /// whose symbols are `sources`. `ADD` and `OR` with a concrete zero pass
    /// a symbol on, and `DWRITE` stores one; any other use of a symbolic
    /// operand reads its value first.
    pub(super) fn symbolic_alu<D: MacroDevice>(
        &mut self,
        group: &Group,
        index: usize,
        operands: &mut [[u32; 2]; 2],
        sources: &mut [[Option<MacroSymbol>; 2]; 2],
        device: &mut D,
    ) -> Result<Flow, D::Error> {
        let alu = group.alus[index];
        let [x, y] = operands[index];
        match (alu.operation, sources[index]) {
            (_, [None, None]) => {}
            (Operation::Add | Operation::Or, [Some(symbol), None]) if y == 0 => {
                return self.pass(group, index, symbol);
            }
            (Operation::Add | Operation::Or, [None, Some(symbol)]) if x == 0 => {
                return self.pass(group, index, symbol);
            }
            (Operation::DataWrite, [None, Some(symbol)]) => {
                self.store(group, index, x, symbol, operands, sources, device)?;
                return Ok(Flow::Next);
            }
            _ => {
                for operand in 0..2 {
                    if let Some(symbol) = sources[index][operand].take() {
                        operands[index][operand] = self.settle(symbol, device)?;
                    }
                }
            }
        }
        self.alu(group, index, operands[index], device)
    }

    /// ALU `index` of `group` gives its symbolic operand unchanged: an
    /// `ADD` or `OR` with zero, whose carry is zero.
    fn pass<E>(&mut self, group: &Group, index: usize, symbol: MacroSymbol) -> Result<Flow, E>
    where
        E: From<MacroError>,
    {
        if group.alus[index].operation == Operation::Add {
            self.carry = 0;
        }
        self.results[index] = 0;
        let destination = group.alus[index].destination;
        self.write(destination, 0, group)?;
        let symbols = self
            .symbols
            .as_deref_mut()
            .expect("a symbolic operand comes from a symbolic invocation");
        symbols.set_result(index, Some(symbol), destination);
        Ok(Flow::Next)
    }

    /// A `DWRITE` of `symbol` to data RAM word `word`: the word becomes
    /// symbolic and its home receives the symbol's value. Values that name
    /// the home's current content, including the other ALU's operands, are
    /// read first, since the copy replaces it.
    #[expect(
        clippy::too_many_arguments,
        reason = "the store reads the group's other operands, which the caller owns"
    )]
    fn store<D: MacroDevice>(
        &mut self,
        group: &Group,
        index: usize,
        word: u32,
        symbol: MacroSymbol,
        operands: &mut [[u32; 2]; 2],
        sources: &mut [[Option<MacroSymbol>; 2]; 2],
        device: &mut D,
    ) -> Result<(), D::Error> {
        self.memory.read_data(word)?;
        let home = MacroSymbol::DataRam(word as u16);
        if symbol != home {
            let named = |symbols: &Symbols| {
                symbols
                    .registers
                    .iter()
                    .chain(&symbols.loads)
                    .chain(&symbols.results)
                    .chain([&symbols.first])
                    .any(|held| *held == Some(home))
            };
            if self.symbols.as_deref().is_some_and(named)
                || sources[1 - index].contains(&Some(home))
            {
                let value = self.settle(home, device)?;
                for operand in 0..2 {
                    if sources[1 - index][operand] == Some(home) {
                        sources[1 - index][operand] = None;
                        operands[1 - index][operand] = value;
                    }
                }
            }
            device.store_symbol(word as u16, symbol)?;
        }
        self.memory.set_symbolic(word);
        self.results[index] = 0;
        if let Some(symbols) = self.symbols.as_deref_mut() {
            symbols.results[index] = None;
        }
        self.write(group.alus[index].destination, 0, group)?;
        Ok(())
    }

    /// Sends the value of `symbol` to `method`, as `emit` sends a value: the
    /// device keeps it symbolic for the methods it can, and the value is
    /// read for the others.
    pub(super) fn emit_symbol<D: MacroDevice>(
        &mut self,
        method: u32,
        symbol: MacroSymbol,
        device: &mut D,
    ) -> Result<(), D::Error> {
        if crate::macro_engine::is_upload_method(method * 4)
            || MemoryMethod::decode(method * 4).is_some()
            || !device.keeps_symbol(method * 4)
        {
            let value = self.settle(symbol, device)?;
            return self.emit(method, value, device);
        }
        device.write_symbol(method * 4, symbol)
    }
}
