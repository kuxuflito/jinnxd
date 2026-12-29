// Standalone AArch64 client: actual SVC and HIPC/CMIF, no SDK imports.
.text
.space 0x80
.p2align 2
.global fixtureStart
.type fixtureStart,%function
.macro CHECK
    cbnz w0, .Lfail
.endm
// Clear TLS, then write a request header. rawwords includes alignment padding.
.macro REQUEST command, cmif=16, rawwords=12, flags=4, special=0
    bl .Lclear
    movz w9, #(\flags & 0xffff)
    movk w9, #((\flags >> 16) & 0xffff), lsl #16
    str w9, [x19]
    mov w9, #\rawwords
    .if \special
        orr w9, w9, #0x80000000
    .endif
    str w9, [x19, #4]
    .if \special
        mov w9, #\special
        str w9, [x19, #8]
    .endif
    mov w9, #0x4653
    movk w9, #0x4943, lsl #16
    str w9, [x19, #\cmif]
    mov w9, #\command
    str w9, [x19, #(\cmif+8)]
.endm
// A/B descriptors use the complete 39-bit address encoding, not low32 only.
.macro BUFFER offset, address, size
    mov x9, \address
    mov w10, #\size
    str w10, [x19, #\offset]
    str w9, [x19, #(\offset+4)]
    ubfx x10, x9, #32, #4
    lsl w10, w10, #28
    ubfx x11, x9, #36, #3
    orr w10, w10, w11, lsl #2
    str w10, [x19, #(\offset+8)]
.endm
fixtureStart:
    mrs x19, tpidrro_el0
    mov x28, #1
    mov x1, #0x200000
    svc #1
    CHECK
    mov x22, x1
    // Three separate backing pages; input/output scratch is the fourth page.
    mov x1, x22
    mov x2, #0x1000
    svc #0x4b
    CHECK
    mov w25, w1
    add x1, x22, #0x1000
    mov x2, #0x1000
    svc #0x4b
    CHECK
    mov w26, w1
    add x1, x22, #0x2000
    mov x2, #0x1000
    mov w3, #0
    svc #0x15
    CHECK
    mov w27, w1
    adr x1, .Lsm
    svc #0x1f
    CHECK
    mov w20, w1
    REQUEST 0, 32, 12, 4, 1
    mov w0, w20
    bl .Lipc
    // Resolve AM and invoke PrepareForJit through its real application proxy.
    mov x28, #2
    REQUEST 1
    adr x9, .Lam
    ldr x9, [x9]
    str x9, [x19, #32]
    mov w0, w20
    bl .Lipc
    mov w21, w1
    REQUEST 0, 32, 12, 4, 3
    mov w9, #0xffff8000
    str w9, [x19, #20]
    mov w0, w21
    bl .Lipc
    mov w21, w1
    REQUEST 20
    mov w0, w21
    bl .Lipc
    mov w21, w1
    REQUEST 1001
    mov w0, w21
    bl .Lipc
    mov x28, #3
    REQUEST 1
    adr x9, .Ljit
    ldr x9, [x9]
    str x9, [x19, #32]
    mov w0, w20
    bl .Lipc
    mov w21, w1
    // Environment owns copies of process and both CodeMemory handles.
    REQUEST 0, 32, 16, 4, 6
    mov w9, #0xffff8001
    str w9, [x19, #12]
    str w25, [x19, #16]
    str w26, [x19, #20]
    mov x9, #0x1000
    stp x9, x9, [x19, #48]
    mov w0, w21
    bl .Lipc
    mov w21, w1
    mov x28, #4
    // Reject an altered registration, then load successfully through the same object.
    adr x9, .Lnrr
    add x10, x22, #0x4000
    mov x11, #0x200
.Lcopy_nrr:
    ldr x12, [x9], #8
    str x12, [x10], #8
    subs x11, x11, #1
    b.ne .Lcopy_nrr
    add x9, x22, #0x4000
    mov w10, #0
    strb w10, [x9, #0x33c]
    mov x0, x9
    bl .Lload
    mov w9, #0xc16
    cmp w0, w9
    b.ne .Lfail
    adr x0, .Lnrr
    bl .Lload
    CHECK
    // Retained service references must survive closing the application's copies.
    mov w0, w25
    svc #0x16
    CHECK
    mov w0, w26
    svc #0x16
    CHECK
    mov w0, w27
    svc #0x16
    CHECK
    REQUEST 1001
    mov w0, w21
    bl .Lipc
    ldp x23, x24, [x19, #32]
    cbz x23, .Lfail
    cbz x24, .Lfail
    mov x28, #5
    REQUEST 1, 32, 12, 0x1100004
    add x9, x22, #0x3000
    BUFFER 8, x9, 8
    add x9, x22, #0x3000
    add x9, x9, #0x100
    BUFFER 20, x9, 8
    mov x9, #0x11
    str x9, [x19, #48]
    mov w0, w21
    bl .Lipc_result
    mov w9, #0xb4af
    movk w9, #4, lsl #16
    cmp w0, w9
    b.ne .Lfail
    bl .Lcontrol
    ldr x9, [x22, #0x3100]
    cbnz x9, .Lfail
    mov x28, #6
    mov x0, #0x40
    bl .Lgenerate
    mov x0, #0x3f
    bl .Lgenerate
    mov x0, #0x3e
    bl .Lgenerate
    mov x0, #0x41
    bl .Lgenerate
    add x9, x23, #0x40
#if CLIENT_CACHE
    dsb ish
    ic ivau, x9
    dsb ish
    isb
#endif
    blr x9
    cmp w0, #0x41
    b.ne .Lfail
    ldr x9, [x24, #0x80]
    cmp x9, #0x41
    b.ne .Lfail
    // Re-enter the exact same address after replacing its instructions.
    mov x28, #7
    mov x0, #0x42
    bl .Lgenerate
    add x9, x23, #0x40
#if CLIENT_CACHE
    dsb ish
    ic ivau, x9
    dsb ish
    isb
#endif
    blr x9
    cmp w0, #0x42
    b.ne .Lfail
    ldr x9, [x24, #0x80]
    cmp x9, #0x42
    b.ne .Lfail
    mov x28, #8
    bl .Lcontrol
    ldr x9, [x22, #0x3100]
    cmp x9, #2
    b.ne .Lfail
#if FINAL_MODE
    // These variants must fault or remain running until external cancellation.
    mov x28, #9
    REQUEST 1, 32, 12, 0x1100004
    add x9, x22, #0x3000
    BUFFER 8, x9, 8
    add x9, x22, #0x3000
    add x9, x9, #0x100
    BUFFER 20, x9, 8
    mov x9, #(0xf0+FINAL_MODE)
    str x9, [x19, #48]
    mov w0, w21
    bl .Lipc
    b .Lfail
#else
    adr x0, .Lcomplete
    mov x1, #.Lcomplete_end-.Lcomplete
    svc #0x27
    svc #7
#endif
.Lfail:
    // X28 retains the failing stage; this trap never denotes callback return.
    brk #0x118
    b .Lfail
.Lclear:
    mov x9, x19
    mov x10, #16
.Lclear_loop:
    stp xzr, xzr, [x9], #16
    subs x10, x10, #1
    b.ne .Lclear_loop
    ret
.Lipc:
    stp x29, x30, [sp, #-16]!
    bl .Lipc_result
    CHECK
    ldp x29, x30, [sp], #16
    ret
.Lipc_result:
    svc #0x21
    CHECK
    ldr w9, [x19, #16]
    mov w10, #0x4653
    movk w10, #0x4f43, lsl #16
    cmp w9, w10
    b.ne .Lfail
    ldr w0, [x19, #24]
    ldr w1, [x19, #12]
    ret
.Lload:
    stp x29, x30, [sp, #-32]!
    str x0, [sp, #16]
    REQUEST 1000, 48, 12, 0x200004, 2
    str w27, [x19, #12]
    ldr x9, [sp, #16]
    BUFFER 16, x9, NRR_SIZE
    adr x9, .Lnro
    BUFFER 28, x9, NRO_SIZE
    mov x9, #0x1000
    str x9, [x19, #64]
    mov w0, w21
    bl .Lipc_result
    ldp x29, x30, [sp], #32
    ret
.Lcontrol:
    stp x29, x30, [sp, #-16]!
    mov x9, #0x987
    str x9, [x22, #0x3000]
    REQUEST 1, 32, 12, 0x1100004
    add x9, x22, #0x3000
    BUFFER 8, x9, 8
    add x9, x22, #0x3000
    add x9, x9, #0x100
    BUFFER 20, x9, 8
    mov x9, #0x10
    str x9, [x19, #48]
    mov w0, w21
    bl .Lipc
    ldr w9, [x19, #32]
    mov w10, #0x2345
    cmp w9, w10
    b.ne .Lfail
    ldp x29, x30, [sp], #16
    ret
.Lgenerate:
    stp x29, x30, [sp, #-32]!
    str x0, [sp, #16]
    str x0, [x22, #0x3000]
    REQUEST 0, 32, 28, 0x1100004
    add x9, x22, #0x3000
    BUFFER 8, x9, 8
    add x9, x22, #0x3000
    add x9, x9, #0x100
    BUFFER 20, x9, 16
    mov w9, #32
    str w9, [x19, #48]
    ldr x9, [sp, #16]
    str x9, [x19, #56]
    mov x9, #0x40
    mov x10, #0x20
    stp x9, x10, [x19, #64]
    mov x9, #0x80
    stp x9, x10, [x19, #80]
    mov x9, #0x1111
    mov x10, #0x2222
    stp x9, x10, [x19, #96]
    mov x9, #0x3333
    mov x10, #0x4444
    stp x9, x10, [x19, #112]
    mov w0, w21
    bl .Lipc_result
    ldr x9, [sp, #16]
    cmp x9, #0x40
    b.eq .Lgenerate_error
    cmp x9, #0x3f
    b.eq .Lgenerate_range_error
    cmp x9, #0x3e
    b.eq .Lgenerate_ro_error
    CHECK
    ldr w9, [x19, #32]
    mov w10, #0x1234
    cmp w9, w10
    b.ne .Lfail
    ldp x9, x10, [x19, #40]
    cmp x9, #0x40
    b.ne .Lfail
    cmp x10, #8
    b.ne .Lfail
    ldp x9, x10, [x19, #56]
    cmp x9, #0x80
    b.ne .Lfail
    cmp x10, #8
    b.ne .Lfail
    add x11, x22, #0x3000
    ldp x9, x10, [x11, #0x100]
    ldr x11, [sp, #16]
    cmp x9, x11
    b.ne .Lfail
    sub x11, x11, #0x40
    cmp x10, x11
    b.ne .Lfail
    b .Lgenerate_done
.Lgenerate_error:
    mov w9, #0x90af
    movk w9, #1, lsl #16
    b .Lgenerate_check_error
.Lgenerate_range_error:
    mov w9, #0x5aaf
    movk w9, #2, lsl #16
    b .Lgenerate_check_error
.Lgenerate_ro_error:
    mov w9, #0x5caf
    movk w9, #2, lsl #16
.Lgenerate_check_error:
    cmp w0, w9
    b.ne .Lfail
.Lgenerate_done:
    ldp x29, x30, [sp], #32
    ret
.size fixtureStart, .-fixtureStart
.p2align 3
.Lsm: .asciz "sm:"
.Lam: .ascii "appletOE"
.Ljit: .ascii "jit:u\0\0\0"
.Lcomplete: .ascii "JIT fixture assertions complete\n"
.Lcomplete_end:
.p2align 12
.Lnrr: .incbin "plugin.nrr"
.p2align 12
.Lnro: .incbin "plugin.nro"
