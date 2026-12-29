# Local regalloc2 extension

This directory contains the crates.io regalloc2 0.15.2 package, upstream commit
`2fe490bc9dda433f70c54f90f7633ed929f693d9`, from
https://github.com/bytecodealliance/regalloc2. The upstream Apache-2.0 license
with LLVM exception is retained in LICENSE.

The local extension adds `Edit::Swap` for two distinct registers of the same
class. Alpha's copy resolver exchanges registers with XOR instructions when a
parallel-copy cycle has no free scratch register. A Move-only output cannot
represent that operation without introducing a spill. The graph emitter lowers
Swap to the source's three XOR or PXOR instructions at an allocation boundary.
The checker reads both previous register values before updating either register
and rejects equal-register or mixed-class exchanges. Ion itself still emits
only Move edits; its diagnostic match handles the extended enum.

The focused regression reuses the upstream test-function builder to check both
register classes and equal-register rejection. Compiler tests execute GPR and
full-width XMM exchanges and check copy cycles with and without dead scratch.

Remove the extension when an upstream release exposes equivalent register-swap
edits and checker semantics. Cargo.toml declares an empty workspace so standalone
dependency tests do not join an enclosing application workspace. The earlier
Fastalloc reservation patch has been removed because production baseline
allocation no longer uses Fastalloc.
