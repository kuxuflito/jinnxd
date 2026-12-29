// The callback ABI and expected inputs are documented in README.md.
.text
.Lplugin_base:
.space 0x80
.p2align 2
.global nnjitpluginGetVersion
.type nnjitpluginGetVersion,%function
nnjitpluginGetVersion:
    mov w0, #1
    ret
.size nnjitpluginGetVersion, .-nnjitpluginGetVersion

.global nnjitpluginResolveBasicSymbols
.type nnjitpluginResolveBasicSymbols,%function
nnjitpluginResolveBasicSymbols:
.Llookup:
    stp x29, x30, [sp, #-16]!
    mov x9, x0
    adr x0, .Lhelper_name
    blr x9
    cbz x0, .Lbad
    blr x0
    mov w9, #0x5743
    cmp w0, w9
    b.ne .Lbad
    ldp x29, x30, [sp], #16
    ret
.size nnjitpluginResolveBasicSymbols, .-nnjitpluginResolveBasicSymbols

.global nnjitpluginSetupDiagnostics
.type nnjitpluginSetupDiagnostics,%function
nnjitpluginSetupDiagnostics:
    cmp w0, #1
    b.ne .Lbad
    ldr x0, [x1]
    b .Llookup
.size nnjitpluginSetupDiagnostics, .-nnjitpluginSetupDiagnostics

.global nnjitpluginFixtureHelper
.type nnjitpluginFixtureHelper,%function
nnjitpluginFixtureHelper:
.Lhelper_entry:
    // Exercise the hosted thread's ordinary SVC dispatch during a guest call.
    svc #0x1e
    adr x9, .Lplugin_base
    add x9, x9, #0x2000
    ldr x10, [x9]
    add x10, x10, #1
    str x10, [x9]
    mov w0, #0x5743
    ret
.size nnjitpluginFixtureHelper, .-nnjitpluginFixtureHelper

.global nnjitpluginConfigure
.type nnjitpluginConfigure,%function
nnjitpluginConfigure:
    cbnz x0, .Lbad
    adr x9, .Lplugin_base
    add x9, x9, #0x2000
    ldr x10, [x9]
    cmp x10, #2
    b.ne .Lbad
    ldr x10, [x9, #16]
    add x11, x9, #0x1000
    cmp x10, x11
    b.ne .Lbad
    ldr x10, [x10]
    adr x11, .Lhelper_entry
    cmp x10, x11
    b.ne .Lbad
    ret
.size nnjitpluginConfigure, .-nnjitpluginConfigure

.global nnjitpluginOnPrepared
.type nnjitpluginOnPrepared,%function
nnjitpluginOnPrepared:
    ldr x9, [x0, #48]
    cbnz x9, .Lbad
    ldr x9, [x0, #56]
    cbnz x9, .Lbad
    ldr x9, [x0, #32]
    cbz x9, .Lbad
    ldr x10, [x0, #40]
    cmp x10, #0x1000
    b.ne .Lbad
    ldp x10, x11, [x9]
    orr x10, x10, x11
    cbnz x10, .Lbad
    mov x10, #0x600d
    str x10, [x9]
    str xzr, [x9, #8]
    ret
.size nnjitpluginOnPrepared, .-nnjitpluginOnPrepared

.global nnjitpluginControl
.type nnjitpluginControl,%function
nnjitpluginControl:
    cmp x2, #0x11
    b.eq .Lcallback_error
    cmp x2, #0xf1
    b.eq .Lexplicit_fault
    cmp x2, #0xf2
    b.eq .Lmemory_fault
    cmp x2, #0xf3
    b.eq .Lloop
    cmp x2, #0xf4
    b.eq .Lsleep
    cmp x2, #0x10
    b.ne .Lbad
    cmp x4, #8
    b.ne .Lbad
    ldr x9, [x3]
    cmp x9, #0x987
    b.ne .Lbad
    cmp x6, #8
    b.ne .Lbad
    ldr x9, [x1, #32]
    ldr x10, [x9]
    mov x11, #0x600d
    cmp x10, x11
    b.ne .Lbad
    ldr x10, [x9, #8]
    str x10, [x5]
    mov w9, #0x2345
    str w9, [x0]
    mov x0, #0x100000000
    ret
.size nnjitpluginControl, .-nnjitpluginControl

.global nnjitpluginGenerateCode
.type nnjitpluginGenerateCode,%function
nnjitpluginGenerateCode:
    cmp x4, #0x40
    b.eq .Lcallback_error
    cmp x4, #0x3e
    b.eq .Lgenerate_ro_error
    cmp x4, #0x3f
    b.ne .Lgenerate_arguments
    mov x9, #1
    str x9, [x1]
    b .Lcallback_error
.Lgenerate_ro_error:
    str xzr, [x1]
    mov x9, #1
    str x9, [x2]
    b .Lcallback_error
.Lgenerate_arguments:
    // X0-X7 and every incoming stack argument are consumed before return.
    cmp x4, #0x41
    b.eq .Lcommand_ok
    cmp x4, #0x42
    b.ne .Lbad
.Lcommand_ok:
    cmp x6, #8
    b.ne .Lbad
    ldr x9, [x5]
    cmp x9, x4
    b.ne .Lbad
    ldp x9, x10, [x7]
    cmp x9, #0x40
    b.ne .Lbad
    cmp x10, #0x20
    b.ne .Lbad
    ldp x9, x10, [x1]
    cmp x9, #0x40
    b.ne .Lbad
    cbnz x10, .Lbad
    ldr x9, [sp]
    ldp x10, x11, [x9]
    cmp x10, #0x80
    b.ne .Lbad
    cmp x11, #0x20
    b.ne .Lbad
    ldp x9, x10, [x2]
    cmp x9, #0x80
    b.ne .Lbad
    cbnz x10, .Lbad
    ldr x9, [sp, #8]
    ldp x10, x11, [x9]
    mov x12, #0x1111
    cmp x10, x12
    b.ne .Lbad
    mov x12, #0x2222
    cmp x11, x12
    b.ne .Lbad
    ldp x10, x11, [x9, #16]
    mov x12, #0x3333
    cmp x10, x12
    b.ne .Lbad
    mov x12, #0x4444
    cmp x11, x12
    b.ne .Lbad
    ldr w9, [sp, #16]
    cmp w9, #32
    b.ne .Lbad
    ldr x9, [sp, #32]
    cmp x9, #16
    b.ne .Lbad
    mov x9, sp
    tst x9, #15
    b.ne .Lbad
    ldr x9, [x3]
    cbz x9, .Lbad
    ldr x9, [x3, #8]
    cmp x9, #0x1000
    b.ne .Lbad
    ldr x9, [x3, #16]
    cbz x9, .Lbad
    ldr x9, [x3, #24]
    cmp x9, #0x1000
    b.ne .Lbad
    ldr x9, [x3, #40]
    cmp x9, #0x1000
    b.ne .Lbad
    ldr x9, [x3, #32]
    ldr x10, [x9]
    mov x11, #0x600d
    cmp x10, x11
    b.ne .Lbad
    ldr x10, [x9, #8]
    add x10, x10, #1
    str x10, [x9, #8]
    sub x11, x4, #0x40
    cmp x10, x11
    b.ne .Lbad
    ldr x11, [sp, #24]
    stp x4, x10, [x11]
    // Emit MOVZ W0, command; RET into the service's writable code alias.
    lsl w10, w4, #5
    mov w11, #0x52800000
    orr w10, w10, w11
    ldr x9, [x3, #48]
    cbz x9, .Lbad
    str w10, [x9, #0x40]
    mov w10, #0x03c0
    movk w10, #0xd65f, lsl #16
    str w10, [x9, #0x44]
    ldr x9, [x3, #56]
    cbz x9, .Lbad
    str x4, [x9, #0x80]
    mov x9, #8
    str x9, [x1, #8]
    str x9, [x2, #8]
    mov w9, #0x1234
    str w9, [x0]
    mov x0, #0x100000000
    ret
.size nnjitpluginGenerateCode, .-nnjitpluginGenerateCode
.Lcallback_error:
    mov w0, #1
    ret
.Lbad:
    brk #0x116
.Lexplicit_fault:
    brk #0x117
.Lmemory_fault:
    mov x9, #0
    ldr x9, [x9]
.Lloop:
    b .Lloop
.Lsleep:
    mov x0, #0x7fffffffffffffff
    svc #0xb
    b .Lsleep

.Lhelper_name: .asciz "nnjitpluginFixtureHelper"
