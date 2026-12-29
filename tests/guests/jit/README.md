# Native JIT guest boundary

These original ARM clients contain an import-free JIT plugin and an unsigned
NRR. They use the repository license and contain no SDK, firmware or game bytes.
Run `python3 tests/guests/jit/build.py` to reproduce the NROs with
Clang's AArch64 integrated assembler. The builder's ELF objects, plugin NRO/NRR
and manifest are intermediate output; only client NROs are consumed by tests.

The clients invoke AM PrepareForJit and real jit:u IPC. The plugin checks every
GenerateCode argument, including five stack arguments, callback symbol lookup,
GetSystemTick, RELATIVE and ABS64 relocations (including BSS), NRR rejection and
retry, persistent work memory and retained CodeMemory/TransferMemory
references after the client closes its copies. Generated code returns 0x41 and
then 0x42 from the same RX address; RO output and returned ranges are checked.
Callback failures return the expected IPC results, with invalid generated ranges
taking precedence over a nonzero callback return. Successful callbacks leave
nonzero upper X0 bits to check that the service reads the 32-bit W0 result.

`normal` includes caller IC IVAU maintenance. `publication` omits caller cache
maintenance to check the native service's owner-CPU publication independently.
`brk` and `fault` end inside the plugin. `loop` remains in a guest loop, while
`sleep` blocks inside SleepThread; both exercise pause and shutdown. The loop
also exercises debugger single-step. A client assertion failure is BRK 0x118;
X28 identifies its stage, with 9 denoting the final fault/cancellation request.
The plugin's assertion trap is 0x116 and intentional BRK is 0x117. Normal plugin
returns use the executor's own return address, never these fixture traps.

The NRR program ID defaults to zero, matching bare-NRO launch identity. An
explicit harness identity requires rebuilding with `--program-id`. The service
must apply ordinary hash, kind and identity checks; signatures are not validated
by the existing unsigned-loading policy. These fixtures establish the exercised
emulator boundaries, not retail imports or console acceptance.

ABI references: [JIT services](https://switchbrew.org/wiki/JIT_services),
[NRO](https://switchbrew.org/wiki/NRO), [NRR](https://switchbrew.org/wiki/NRR),
[AAPCS64](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst).
