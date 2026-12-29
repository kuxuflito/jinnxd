// Instruction identification patterns, recorded from a reference implementation's opcode
// table. Only the top 14 bits participate; where patterns overlap, the one with more fixed
// bits wins, and the earlier one on a tie.
pub(super) const REGISTER_DEST: u16 = 1;
pub(super) const SECOND_REGISTER_DEST: u16 = 2;
pub(super) const TEX_BINDLESS: u16 = 1 << 13;
pub(super) const BRA: u16 = 1 << 14;
pub(super) const NO_PRED: u16 = 1 << 15;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstructionName {
    Invalid,
    Al2p,
    Ald,
    Ast,
    Atom,
    AtomCas,
    Atoms,
    AtomsCas,
    B2r,
    Bar,
    Bfe,
    Bfi,
    Bpt,
    Bra,
    Brk,
    Brx,
    Cal,
    Cctl,
    Cctll,
    Cctlt,
    Cont,
    Cset,
    Csetp,
    Cs2r,
    Dadd,
    Depbar,
    Dfma,
    Dmnmx,
    Dmul,
    Dset,
    Dsetp,
    Exit,
    F2f,
    F2i,
    Fadd,
    Fadd32i,
    Fchk,
    Fcmp,
    Ffma,
    Ffma32i,
    Flo,
    Fmnmx,
    Fmul,
    Fmul32i,
    Fset,
    Fsetp,
    Fswzadd,
    Getcrsptr,
    Getlmembase,
    Hadd2,
    Hadd232i,
    Hfma2,
    Hmul2,
    Hmul232i,
    Hset2,
    Hsetp2,
    I2f,
    I2i,
    Iadd,
    Iadd32i,
    Iadd3,
    Icmp,
    Ide,
    Idp,
    Imad,
    Imad32i,
    Imadsp,
    Imnmx,
    Imul,
    Imul32i,
    Ipa,
    Isberd,
    Iscadd,
    Iscadd32i,
    Iset,
    Isetp,
    Jcal,
    Jmp,
    Jmx,
    Kil,
    Ld,
    Ldc,
    Ldg,
    Ldl,
    Lds,
    Lea,
    LeaHi,
    Lepc,
    Longjmp,
    Lop,
    Lop3,
    Lop32i,
    Membar,
    Mov,
    Mov32i,
    Mufu,
    Nop,
    Out,
    P2r,
    Pbk,
    Pcnt,
    Pexit,
    Pixld,
    Plongjmp,
    Popc,
    Pret,
    Prmt,
    Pset,
    Psetp,
    R2b,
    R2p,
    Ram,
    Red,
    Ret,
    Rro,
    Rtt,
    S2r,
    Sam,
    Sel,
    Setcrsptr,
    Setlmembase,
    Shf,
    Shfl,
    Shl,
    Shr,
    Ssy,
    St,
    Stg,
    Stl,
    Stp,
    Sts,
    SuatomB,
    Suatom,
    SuatomB2,
    SuatomCasB,
    SuatomCas,
    SuldDB,
    SuldD,
    SuldB,
    Suld,
    SuredB,
    Sured,
    SustDB,
    SustD,
    SustB,
    Sust,
    Sync,
    Tex,
    TexB,
    Texs,
    TexsF16,
    Tld,
    TldB,
    Tlds,
    TldsF16,
    Tld4,
    Tld4B,
    Tld4s,
    Tld4sF16,
    Tmml,
    TmmlB,
    Txa,
    Txd,
    TxdB,
    Txq,
    TxqB,
    Vabsdiff,
    Vabsdiff4,
    Vadd,
    Vmad,
    Vmnmx,
    Vote,
    Votevtg,
    Vset,
    Vsetp,
    Vshl,
    Vshr,
    Xmad,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Invalid,
    Al2p,
    Ald,
    Ast,
    Atom,
    AtomCas,
    Atoms,
    AtomsCas,
    B2r,
    Bar,
    BfeR,
    BfeI,
    BfeC,
    BfiR,
    BfiI,
    BfiC,
    BfiRc,
    Bpt,
    Bra,
    Brk,
    Brx,
    Cal,
    Cctl,
    Cctll,
    Cctlt,
    Cont,
    Cset,
    Csetp,
    Cs2r,
    DaddR,
    DaddI,
    DaddC,
    Depbar,
    DfmaR,
    DfmaI,
    DfmaC,
    DfmaRc,
    DmnmxR,
    DmnmxI,
    DmnmxC,
    DmulR,
    DmulI,
    DmulC,
    DsetR,
    DsetI,
    DsetC,
    DsetpR,
    DsetpI,
    DsetpC,
    Exit,
    F2fR,
    F2fI,
    F2fC,
    F2iR,
    F2iI,
    F2iC,
    FaddR,
    FaddI,
    FaddC,
    Fadd32i,
    FchkR,
    FchkI,
    FchkC,
    FcmpR,
    FcmpI,
    FcmpC,
    FcmpRc,
    FfmaR,
    FfmaI,
    FfmaC,
    FfmaRc,
    Ffma32i,
    FloR,
    FloI,
    FloC,
    FmnmxR,
    FmnmxI,
    FmnmxC,
    FmulR,
    FmulI,
    FmulC,
    Fmul32i,
    FsetR,
    FsetI,
    FsetC,
    FsetpR,
    FsetpI,
    FsetpC,
    Fswzadd,
    Getcrsptr,
    Getlmembase,
    Hadd2R,
    Hadd2I,
    Hadd2C,
    Hadd232i,
    Hfma2R,
    Hfma2I,
    Hfma2C,
    Hfma2Rc,
    Hfma232i,
    Hmul2R,
    Hmul2I,
    Hmul2C,
    Hmul232i,
    Hset2R,
    Hset2I,
    Hset2C,
    Hsetp2R,
    Hsetp2I,
    Hsetp2C,
    I2fR,
    I2fI,
    I2fC,
    I2iR,
    I2iI,
    I2iC,
    IaddR,
    IaddI,
    IaddC,
    Iadd32i,
    Iadd3R,
    Iadd3I,
    Iadd3C,
    IcmpR,
    IcmpI,
    IcmpC,
    IcmpRc,
    Ide,
    IdpR,
    IdpC,
    ImadR,
    ImadI,
    ImadC,
    ImadRc,
    Imad32i,
    ImadspR,
    ImadspI,
    ImadspC,
    ImadspRc,
    ImnmxR,
    ImnmxI,
    ImnmxC,
    ImulR,
    ImulI,
    ImulC,
    Imul32i,
    Ipa,
    Isberd,
    IscaddR,
    IscaddI,
    IscaddC,
    Iscadd32i,
    IsetR,
    IsetI,
    IsetC,
    IsetpR,
    IsetpI,
    IsetpC,
    Jcal,
    Jmp,
    Jmx,
    Kil,
    Ld,
    Ldc,
    Ldg,
    Ldl,
    Lds,
    LeaR,
    LeaI,
    LeaC,
    LeaHiR,
    LeaHiC,
    Lepc,
    Longjmp,
    LopR,
    LopI,
    LopC,
    Lop3R,
    Lop3I,
    Lop3C,
    Lop32i,
    Membar,
    MovR,
    MovI,
    MovC,
    Mov32i,
    Mufu,
    Nop,
    OutR,
    OutI,
    OutC,
    P2rR,
    P2rI,
    P2rC,
    Pbk,
    Pcnt,
    Pexit,
    Pixld,
    Plongjmp,
    PopcR,
    PopcI,
    PopcC,
    Pret,
    PrmtR,
    PrmtI,
    PrmtC,
    PrmtRc,
    Pset,
    Psetp,
    R2b,
    R2pR,
    R2pI,
    R2pC,
    Ram,
    Red,
    Ret,
    RroR,
    RroI,
    RroC,
    Rtt,
    S2r,
    Sam,
    SelR,
    SelI,
    SelC,
    Setcrsptr,
    Setlmembase,
    ShfLR,
    ShfRR,
    ShfLI,
    ShfRI,
    Shfl,
    ShlR,
    ShlI,
    ShlC,
    ShrR,
    ShrI,
    ShrC,
    Ssy,
    St,
    Stg,
    Stl,
    Stp,
    Sts,
    SuatomB,
    Suatom,
    SuatomB2,
    SuatomCasB,
    SuatomCas,
    SuldDB,
    SuldD,
    SuldB,
    Suld,
    SuredB,
    Sured,
    SustDB,
    SustD,
    SustB,
    Sust,
    Sync,
    Tex,
    TexB,
    Texs,
    TexsF16,
    Tld,
    TldB,
    Tlds,
    TldsF16,
    Tld4,
    Tld4B,
    Tld4s,
    Tld4sF16,
    Tmml,
    TmmlB,
    Txa,
    Txd,
    TxdB,
    Txq,
    TxqB,
    Vabsdiff,
    Vabsdiff4,
    Vadd,
    Vmad,
    Vmnmx,
    Vote,
    Votevtg,
    Vset,
    Vsetp,
    Vshl,
    Vshr,
    XmadR,
    XmadI,
    XmadC,
    XmadRc,
}
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub name: InstructionName,
    pub encoding: Encoding,
    pub properties: u16,
}
pub(super) const INVALID: Entry = Entry {
    name: InstructionName::Invalid,
    encoding: Encoding::Invalid,
    properties: 0,
};
const PATTERNS: &[(u16, u16, Entry)] = &[
    (
        0x3ffe,
        0x3be8,
        Entry {
            name: InstructionName::Al2p,
            encoding: Encoding::Al2p,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bf6,
        Entry {
            name: InstructionName::Ald,
            encoding: Encoding::Ald,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bfc,
        Entry {
            name: InstructionName::Ast,
            encoding: Encoding::Ast,
            properties: 0x0054,
        },
    ),
    (
        0x3fc0,
        0x3b40,
        Entry {
            name: InstructionName::Atom,
            encoding: Encoding::Atom,
            properties: 0x000d,
        },
    ),
    (
        0x3ffc,
        0x3bbc,
        Entry {
            name: InstructionName::AtomCas,
            encoding: Encoding::AtomCas,
            properties: 0x000d,
        },
    ),
    (
        0x3fc0,
        0x3b00,
        Entry {
            name: InstructionName::Atoms,
            encoding: Encoding::Atoms,
            properties: 0x000d,
        },
    ),
    (
        0x3fe0,
        0x3b80,
        Entry {
            name: InstructionName::AtomsCas,
            encoding: Encoding::AtomsCas,
            properties: 0x000d,
        },
    ),
    (
        0x3ffe,
        0x3c2e,
        Entry {
            name: InstructionName::B2r,
            encoding: Encoding::B2r,
            properties: 0x0285,
        },
    ),
    (
        0x3ffe,
        0x3c2a,
        Entry {
            name: InstructionName::Bar,
            encoding: Encoding::Bar,
            properties: 0x0804,
        },
    ),
    (
        0x3ffe,
        0x1700,
        Entry {
            name: InstructionName::Bfe,
            encoding: Encoding::BfeR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e00,
        Entry {
            name: InstructionName::Bfe,
            encoding: Encoding::BfeI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x1300,
        Entry {
            name: InstructionName::Bfe,
            encoding: Encoding::BfeC,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x16fc,
        Entry {
            name: InstructionName::Bfi,
            encoding: Encoding::BfiR,
            properties: 0x004d,
        },
    ),
    (
        0x3fbe,
        0x0dbc,
        Entry {
            name: InstructionName::Bfi,
            encoding: Encoding::BfiI,
            properties: 0x0065,
        },
    ),
    (
        0x3ffe,
        0x12fc,
        Entry {
            name: InstructionName::Bfi,
            encoding: Encoding::BfiC,
            properties: 0x0045,
        },
    ),
    (
        0x3ffe,
        0x14fc,
        Entry {
            name: InstructionName::Bfi,
            encoding: Encoding::BfiRc,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x38e8,
        Entry {
            name: InstructionName::Bpt,
            encoding: Encoding::Bpt,
            properties: 0x8000,
        },
    ),
    (
        0x3ffc,
        0x3890,
        Entry {
            name: InstructionName::Bra,
            encoding: Encoding::Bra,
            properties: 0x4000,
        },
    ),
    (
        0x3ffc,
        0x38d0,
        Entry {
            name: InstructionName::Brk,
            encoding: Encoding::Brk,
            properties: 0x4000,
        },
    ),
    (
        0x3ffc,
        0x3894,
        Entry {
            name: InstructionName::Brx,
            encoding: Encoding::Brx,
            properties: 0x4004,
        },
    ),
    (
        0x3ffc,
        0x3898,
        Entry {
            name: InstructionName::Cal,
            encoding: Encoding::Cal,
            properties: 0xc000,
        },
    ),
    (
        0x3ff8,
        0x3bd8,
        Entry {
            name: InstructionName::Cctl,
            encoding: Encoding::Cctl,
            properties: 0x0004,
        },
    ),
    (
        0x3ffe,
        0x3be0,
        Entry {
            name: InstructionName::Cctll,
            encoding: Encoding::Cctll,
            properties: 0x0004,
        },
    ),
    (
        0x3ffe,
        0x3afc,
        Entry {
            name: InstructionName::Cctlt,
            encoding: Encoding::Cctlt,
            properties: 0x0000,
        },
    ),
    (
        0x3ffe,
        0x3afa,
        Entry {
            name: InstructionName::Cctlt,
            encoding: Encoding::Cctlt,
            properties: 0x0040,
        },
    ),
    (
        0x3ffc,
        0x38d4,
        Entry {
            name: InstructionName::Cont,
            encoding: Encoding::Cont,
            properties: 0x4000,
        },
    ),
    (
        0x3ffe,
        0x1426,
        Entry {
            name: InstructionName::Cset,
            encoding: Encoding::Cset,
            properties: 0x0801,
        },
    ),
    (
        0x3ffe,
        0x1428,
        Entry {
            name: InstructionName::Csetp,
            encoding: Encoding::Csetp,
            properties: 0x0c80,
        },
    ),
    (
        0x3ffe,
        0x1432,
        Entry {
            name: InstructionName::Cs2r,
            encoding: Encoding::Cs2r,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x171c,
        Entry {
            name: InstructionName::Dadd,
            encoding: Encoding::DaddR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e1c,
        Entry {
            name: InstructionName::Dadd,
            encoding: Encoding::DaddI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x131c,
        Entry {
            name: InstructionName::Dadd,
            encoding: Encoding::DaddC,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3c3c,
        Entry {
            name: InstructionName::Depbar,
            encoding: Encoding::Depbar,
            properties: 0x0000,
        },
    ),
    (
        0x3ffc,
        0x16dc,
        Entry {
            name: InstructionName::Dfma,
            encoding: Encoding::DfmaR,
            properties: 0x004d,
        },
    ),
    (
        0x3fbc,
        0x0d9c,
        Entry {
            name: InstructionName::Dfma,
            encoding: Encoding::DfmaI,
            properties: 0x0065,
        },
    ),
    (
        0x3ffc,
        0x12dc,
        Entry {
            name: InstructionName::Dfma,
            encoding: Encoding::DfmaC,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x14dc,
        Entry {
            name: InstructionName::Dfma,
            encoding: Encoding::DfmaRc,
            properties: 0x0045,
        },
    ),
    (
        0x3ffe,
        0x1714,
        Entry {
            name: InstructionName::Dmnmx,
            encoding: Encoding::DmnmxR,
            properties: 0x080d,
        },
    ),
    (
        0x3fbe,
        0x0e14,
        Entry {
            name: InstructionName::Dmnmx,
            encoding: Encoding::DmnmxI,
            properties: 0x0825,
        },
    ),
    (
        0x3ffe,
        0x1314,
        Entry {
            name: InstructionName::Dmnmx,
            encoding: Encoding::DmnmxC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffe,
        0x1720,
        Entry {
            name: InstructionName::Dmul,
            encoding: Encoding::DmulR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e20,
        Entry {
            name: InstructionName::Dmul,
            encoding: Encoding::DmulI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x1320,
        Entry {
            name: InstructionName::Dmul,
            encoding: Encoding::DmulC,
            properties: 0x0005,
        },
    ),
    (
        0x3fe0,
        0x1640,
        Entry {
            name: InstructionName::Dset,
            encoding: Encoding::DsetR,
            properties: 0x080d,
        },
    ),
    (
        0x3fa0,
        0x0c80,
        Entry {
            name: InstructionName::Dset,
            encoding: Encoding::DsetI,
            properties: 0x0825,
        },
    ),
    (
        0x3fe0,
        0x1240,
        Entry {
            name: InstructionName::Dset,
            encoding: Encoding::DsetC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffc,
        0x16e0,
        Entry {
            name: InstructionName::Dsetp,
            encoding: Encoding::DsetpR,
            properties: 0x0c8c,
        },
    ),
    (
        0x3fbc,
        0x0da0,
        Entry {
            name: InstructionName::Dsetp,
            encoding: Encoding::DsetpI,
            properties: 0x0ca4,
        },
    ),
    (
        0x3ffc,
        0x12e0,
        Entry {
            name: InstructionName::Dsetp,
            encoding: Encoding::DsetpC,
            properties: 0x0c84,
        },
    ),
    (
        0x3ffc,
        0x38c0,
        Entry {
            name: InstructionName::Exit,
            encoding: Encoding::Exit,
            properties: 0x4000,
        },
    ),
    (
        0x3ffe,
        0x172a,
        Entry {
            name: InstructionName::F2f,
            encoding: Encoding::F2fR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e2a,
        Entry {
            name: InstructionName::F2f,
            encoding: Encoding::F2fI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x132a,
        Entry {
            name: InstructionName::F2f,
            encoding: Encoding::F2fC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x172c,
        Entry {
            name: InstructionName::F2i,
            encoding: Encoding::F2iR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e2c,
        Entry {
            name: InstructionName::F2i,
            encoding: Encoding::F2iI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x132c,
        Entry {
            name: InstructionName::F2i,
            encoding: Encoding::F2iC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x1716,
        Entry {
            name: InstructionName::Fadd,
            encoding: Encoding::FaddR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e16,
        Entry {
            name: InstructionName::Fadd,
            encoding: Encoding::FaddI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x1316,
        Entry {
            name: InstructionName::Fadd,
            encoding: Encoding::FaddC,
            properties: 0x0005,
        },
    ),
    (
        0x3f00,
        0x0200,
        Entry {
            name: InstructionName::Fadd32i,
            encoding: Encoding::Fadd32i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x1722,
        Entry {
            name: InstructionName::Fchk,
            encoding: Encoding::FchkR,
            properties: 0x008c,
        },
    ),
    (
        0x3fbe,
        0x0e22,
        Entry {
            name: InstructionName::Fchk,
            encoding: Encoding::FchkI,
            properties: 0x00a4,
        },
    ),
    (
        0x3ffe,
        0x1322,
        Entry {
            name: InstructionName::Fchk,
            encoding: Encoding::FchkC,
            properties: 0x0084,
        },
    ),
    (
        0x3ffc,
        0x16e8,
        Entry {
            name: InstructionName::Fcmp,
            encoding: Encoding::FcmpR,
            properties: 0x004d,
        },
    ),
    (
        0x3fbc,
        0x0da8,
        Entry {
            name: InstructionName::Fcmp,
            encoding: Encoding::FcmpI,
            properties: 0x0065,
        },
    ),
    (
        0x3ffc,
        0x12e8,
        Entry {
            name: InstructionName::Fcmp,
            encoding: Encoding::FcmpC,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x14e8,
        Entry {
            name: InstructionName::Fcmp,
            encoding: Encoding::FcmpRc,
            properties: 0x0045,
        },
    ),
    (
        0x3fe0,
        0x1660,
        Entry {
            name: InstructionName::Ffma,
            encoding: Encoding::FfmaR,
            properties: 0x004d,
        },
    ),
    (
        0x3fa0,
        0x0ca0,
        Entry {
            name: InstructionName::Ffma,
            encoding: Encoding::FfmaI,
            properties: 0x0065,
        },
    ),
    (
        0x3fe0,
        0x1260,
        Entry {
            name: InstructionName::Ffma,
            encoding: Encoding::FfmaC,
            properties: 0x0045,
        },
    ),
    (
        0x3fe0,
        0x1460,
        Entry {
            name: InstructionName::Ffma,
            encoding: Encoding::FfmaRc,
            properties: 0x0045,
        },
    ),
    (
        0x3f00,
        0x0300,
        Entry {
            name: InstructionName::Ffma32i,
            encoding: Encoding::Ffma32i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x170c,
        Entry {
            name: InstructionName::Flo,
            encoding: Encoding::FloR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e0c,
        Entry {
            name: InstructionName::Flo,
            encoding: Encoding::FloI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x130c,
        Entry {
            name: InstructionName::Flo,
            encoding: Encoding::FloC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x1718,
        Entry {
            name: InstructionName::Fmnmx,
            encoding: Encoding::FmnmxR,
            properties: 0x080d,
        },
    ),
    (
        0x3fbe,
        0x0e18,
        Entry {
            name: InstructionName::Fmnmx,
            encoding: Encoding::FmnmxI,
            properties: 0x0825,
        },
    ),
    (
        0x3ffe,
        0x1318,
        Entry {
            name: InstructionName::Fmnmx,
            encoding: Encoding::FmnmxC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffe,
        0x171a,
        Entry {
            name: InstructionName::Fmul,
            encoding: Encoding::FmulR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e1a,
        Entry {
            name: InstructionName::Fmul,
            encoding: Encoding::FmulI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x131a,
        Entry {
            name: InstructionName::Fmul,
            encoding: Encoding::FmulC,
            properties: 0x0005,
        },
    ),
    (
        0x3fc0,
        0x0780,
        Entry {
            name: InstructionName::Fmul32i,
            encoding: Encoding::Fmul32i,
            properties: 0x0005,
        },
    ),
    (
        0x3fc0,
        0x1600,
        Entry {
            name: InstructionName::Fset,
            encoding: Encoding::FsetR,
            properties: 0x080d,
        },
    ),
    (
        0x3f80,
        0x0c00,
        Entry {
            name: InstructionName::Fset,
            encoding: Encoding::FsetI,
            properties: 0x0825,
        },
    ),
    (
        0x3fc0,
        0x1200,
        Entry {
            name: InstructionName::Fset,
            encoding: Encoding::FsetC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffc,
        0x16ec,
        Entry {
            name: InstructionName::Fsetp,
            encoding: Encoding::FsetpR,
            properties: 0x0c8c,
        },
    ),
    (
        0x3fbc,
        0x0dac,
        Entry {
            name: InstructionName::Fsetp,
            encoding: Encoding::FsetpI,
            properties: 0x0ca4,
        },
    ),
    (
        0x3ffc,
        0x12ec,
        Entry {
            name: InstructionName::Fsetp,
            encoding: Encoding::FsetpC,
            properties: 0x0c84,
        },
    ),
    (
        0x3ffe,
        0x143e,
        Entry {
            name: InstructionName::Fswzadd,
            encoding: Encoding::Fswzadd,
            properties: 0x000d,
        },
    ),
    (
        0x3ffc,
        0x38b0,
        Entry {
            name: InstructionName::Getcrsptr,
            encoding: Encoding::Getcrsptr,
            properties: 0x8001,
        },
    ),
    (
        0x3ffc,
        0x38b4,
        Entry {
            name: InstructionName::Getlmembase,
            encoding: Encoding::Getlmembase,
            properties: 0x8001,
        },
    ),
    (
        0x3ffe,
        0x1744,
        Entry {
            name: InstructionName::Hadd2,
            encoding: Encoding::Hadd2R,
            properties: 0x0005,
        },
    ),
    (
        0x3fa0,
        0x1e80,
        Entry {
            name: InstructionName::Hadd2,
            encoding: Encoding::Hadd2I,
            properties: 0x0025,
        },
    ),
    (
        0x3fa0,
        0x1ea0,
        Entry {
            name: InstructionName::Hadd2,
            encoding: Encoding::Hadd2C,
            properties: 0x0005,
        },
    ),
    (
        0x3f80,
        0x0b00,
        Entry {
            name: InstructionName::Hadd232i,
            encoding: Encoding::Hadd232i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x1740,
        Entry {
            name: InstructionName::Hfma2,
            encoding: Encoding::Hfma2R,
            properties: 0x004d,
        },
    ),
    (
        0x3e20,
        0x1c00,
        Entry {
            name: InstructionName::Hfma2,
            encoding: Encoding::Hfma2I,
            properties: 0x0065,
        },
    ),
    (
        0x3e20,
        0x1c20,
        Entry {
            name: InstructionName::Hfma2,
            encoding: Encoding::Hfma2C,
            properties: 0x0045,
        },
    ),
    (
        0x3e20,
        0x1820,
        Entry {
            name: InstructionName::Hfma2,
            encoding: Encoding::Hfma2Rc,
            properties: 0x0045,
        },
    ),
    (
        0x3f80,
        0x0a00,
        Entry {
            name: InstructionName::Hfma2,
            encoding: Encoding::Hfma232i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x1742,
        Entry {
            name: InstructionName::Hmul2,
            encoding: Encoding::Hmul2R,
            properties: 0x000d,
        },
    ),
    (
        0x3fa0,
        0x1e00,
        Entry {
            name: InstructionName::Hmul2,
            encoding: Encoding::Hmul2I,
            properties: 0x0025,
        },
    ),
    (
        0x3fa0,
        0x1e20,
        Entry {
            name: InstructionName::Hmul2,
            encoding: Encoding::Hmul2C,
            properties: 0x0005,
        },
    ),
    (
        0x3f80,
        0x0a80,
        Entry {
            name: InstructionName::Hmul232i,
            encoding: Encoding::Hmul232i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x1746,
        Entry {
            name: InstructionName::Hset2,
            encoding: Encoding::Hset2R,
            properties: 0x080d,
        },
    ),
    (
        0x3fa0,
        0x1f00,
        Entry {
            name: InstructionName::Hset2,
            encoding: Encoding::Hset2I,
            properties: 0x0825,
        },
    ),
    (
        0x3fa0,
        0x1f20,
        Entry {
            name: InstructionName::Hset2,
            encoding: Encoding::Hset2C,
            properties: 0x0805,
        },
    ),
    (
        0x3ffe,
        0x1748,
        Entry {
            name: InstructionName::Hsetp2,
            encoding: Encoding::Hsetp2R,
            properties: 0x0c8c,
        },
    ),
    (
        0x3fa0,
        0x1f80,
        Entry {
            name: InstructionName::Hsetp2,
            encoding: Encoding::Hsetp2I,
            properties: 0x0ca4,
        },
    ),
    (
        0x3fa0,
        0x1fa0,
        Entry {
            name: InstructionName::Hsetp2,
            encoding: Encoding::Hsetp2C,
            properties: 0x0c84,
        },
    ),
    (
        0x3ffe,
        0x172e,
        Entry {
            name: InstructionName::I2f,
            encoding: Encoding::I2fR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e2e,
        Entry {
            name: InstructionName::I2f,
            encoding: Encoding::I2fI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x132e,
        Entry {
            name: InstructionName::I2f,
            encoding: Encoding::I2fC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x1738,
        Entry {
            name: InstructionName::I2i,
            encoding: Encoding::I2iR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e38,
        Entry {
            name: InstructionName::I2i,
            encoding: Encoding::I2iI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x1338,
        Entry {
            name: InstructionName::I2i,
            encoding: Encoding::I2iC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x1704,
        Entry {
            name: InstructionName::Iadd,
            encoding: Encoding::IaddR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e04,
        Entry {
            name: InstructionName::Iadd,
            encoding: Encoding::IaddI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x1304,
        Entry {
            name: InstructionName::Iadd,
            encoding: Encoding::IaddC,
            properties: 0x0005,
        },
    ),
    (
        0x3f80,
        0x0700,
        Entry {
            name: InstructionName::Iadd32i,
            encoding: Encoding::Iadd32i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffc,
        0x1730,
        Entry {
            name: InstructionName::Iadd3,
            encoding: Encoding::Iadd3R,
            properties: 0x004d,
        },
    ),
    (
        0x3fbc,
        0x0e30,
        Entry {
            name: InstructionName::Iadd3,
            encoding: Encoding::Iadd3I,
            properties: 0x0065,
        },
    ),
    (
        0x3ffc,
        0x1330,
        Entry {
            name: InstructionName::Iadd3,
            encoding: Encoding::Iadd3C,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x16d0,
        Entry {
            name: InstructionName::Icmp,
            encoding: Encoding::IcmpR,
            properties: 0x004d,
        },
    ),
    (
        0x3fbc,
        0x0d90,
        Entry {
            name: InstructionName::Icmp,
            encoding: Encoding::IcmpI,
            properties: 0x0065,
        },
    ),
    (
        0x3ffc,
        0x12d0,
        Entry {
            name: InstructionName::Icmp,
            encoding: Encoding::IcmpC,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x14d0,
        Entry {
            name: InstructionName::Icmp,
            encoding: Encoding::IcmpRc,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x38e4,
        Entry {
            name: InstructionName::Ide,
            encoding: Encoding::Ide,
            properties: 0x8000,
        },
    ),
    (
        0x3ffe,
        0x14fe,
        Entry {
            name: InstructionName::Idp,
            encoding: Encoding::IdpR,
            properties: 0x004d,
        },
    ),
    (
        0x3ffe,
        0x14f6,
        Entry {
            name: InstructionName::Idp,
            encoding: Encoding::IdpC,
            properties: 0x0045,
        },
    ),
    (
        0x3fe0,
        0x1680,
        Entry {
            name: InstructionName::Imad,
            encoding: Encoding::ImadR,
            properties: 0x004d,
        },
    ),
    (
        0x3fa0,
        0x0d00,
        Entry {
            name: InstructionName::Imad,
            encoding: Encoding::ImadI,
            properties: 0x0065,
        },
    ),
    (
        0x3fe0,
        0x1280,
        Entry {
            name: InstructionName::Imad,
            encoding: Encoding::ImadC,
            properties: 0x0045,
        },
    ),
    (
        0x3fe0,
        0x1480,
        Entry {
            name: InstructionName::Imad,
            encoding: Encoding::ImadRc,
            properties: 0x0045,
        },
    ),
    (
        0x3f00,
        0x0400,
        Entry {
            name: InstructionName::Imad32i,
            encoding: Encoding::Imad32i,
            properties: 0x0005,
        },
    ),
    (
        0x3fe0,
        0x16a0,
        Entry {
            name: InstructionName::Imadsp,
            encoding: Encoding::ImadspR,
            properties: 0x004d,
        },
    ),
    (
        0x3fa0,
        0x0d20,
        Entry {
            name: InstructionName::Imadsp,
            encoding: Encoding::ImadspI,
            properties: 0x0065,
        },
    ),
    (
        0x3fe0,
        0x12a0,
        Entry {
            name: InstructionName::Imadsp,
            encoding: Encoding::ImadspC,
            properties: 0x0045,
        },
    ),
    (
        0x3fe0,
        0x14a0,
        Entry {
            name: InstructionName::Imadsp,
            encoding: Encoding::ImadspRc,
            properties: 0x0045,
        },
    ),
    (
        0x3ffe,
        0x1708,
        Entry {
            name: InstructionName::Imnmx,
            encoding: Encoding::ImnmxR,
            properties: 0x080d,
        },
    ),
    (
        0x3fbe,
        0x0e08,
        Entry {
            name: InstructionName::Imnmx,
            encoding: Encoding::ImnmxI,
            properties: 0x0825,
        },
    ),
    (
        0x3ffe,
        0x1308,
        Entry {
            name: InstructionName::Imnmx,
            encoding: Encoding::ImnmxC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffe,
        0x170e,
        Entry {
            name: InstructionName::Imul,
            encoding: Encoding::ImulR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e0e,
        Entry {
            name: InstructionName::Imul,
            encoding: Encoding::ImulI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x130e,
        Entry {
            name: InstructionName::Imul,
            encoding: Encoding::ImulC,
            properties: 0x0005,
        },
    ),
    (
        0x3fc0,
        0x07c0,
        Entry {
            name: InstructionName::Imul32i,
            encoding: Encoding::Imul32i,
            properties: 0x0005,
        },
    ),
    (
        0x3fc0,
        0x3800,
        Entry {
            name: InstructionName::Ipa,
            encoding: Encoding::Ipa,
            properties: 0x004d,
        },
    ),
    (
        0x3ffe,
        0x3bf4,
        Entry {
            name: InstructionName::Isberd,
            encoding: Encoding::Isberd,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x1706,
        Entry {
            name: InstructionName::Iscadd,
            encoding: Encoding::IscaddR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e06,
        Entry {
            name: InstructionName::Iscadd,
            encoding: Encoding::IscaddI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x1306,
        Entry {
            name: InstructionName::Iscadd,
            encoding: Encoding::IscaddC,
            properties: 0x0005,
        },
    ),
    (
        0x3f00,
        0x0500,
        Entry {
            name: InstructionName::Iscadd32i,
            encoding: Encoding::Iscadd32i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffc,
        0x16d4,
        Entry {
            name: InstructionName::Iset,
            encoding: Encoding::IsetR,
            properties: 0x080d,
        },
    ),
    (
        0x3fbc,
        0x0d94,
        Entry {
            name: InstructionName::Iset,
            encoding: Encoding::IsetI,
            properties: 0x0825,
        },
    ),
    (
        0x3ffc,
        0x12d4,
        Entry {
            name: InstructionName::Iset,
            encoding: Encoding::IsetC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffc,
        0x16d8,
        Entry {
            name: InstructionName::Isetp,
            encoding: Encoding::IsetpR,
            properties: 0x0c8c,
        },
    ),
    (
        0x3fbc,
        0x0d98,
        Entry {
            name: InstructionName::Isetp,
            encoding: Encoding::IsetpI,
            properties: 0x0ca4,
        },
    ),
    (
        0x3ffc,
        0x12d8,
        Entry {
            name: InstructionName::Isetp,
            encoding: Encoding::IsetpC,
            properties: 0x0c84,
        },
    ),
    (
        0x3ffc,
        0x3888,
        Entry {
            name: InstructionName::Jcal,
            encoding: Encoding::Jcal,
            properties: 0x4000,
        },
    ),
    (
        0x3ffc,
        0x3884,
        Entry {
            name: InstructionName::Jmp,
            encoding: Encoding::Jmp,
            properties: 0x4004,
        },
    ),
    (
        0x3ffc,
        0x3880,
        Entry {
            name: InstructionName::Jmx,
            encoding: Encoding::Jmx,
            properties: 0x4004,
        },
    ),
    (
        0x3ffc,
        0x38cc,
        Entry {
            name: InstructionName::Kil,
            encoding: Encoding::Kil,
            properties: 0x4000,
        },
    ),
    (
        0x3800,
        0x2000,
        Entry {
            name: InstructionName::Ld,
            encoding: Encoding::Ld,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3be4,
        Entry {
            name: InstructionName::Ldc,
            encoding: Encoding::Ldc,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bb4,
        Entry {
            name: InstructionName::Ldg,
            encoding: Encoding::Ldg,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bd0,
        Entry {
            name: InstructionName::Ldl,
            encoding: Encoding::Ldl,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bd2,
        Entry {
            name: InstructionName::Lds,
            encoding: Encoding::Lds,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x16f4,
        Entry {
            name: InstructionName::Lea,
            encoding: Encoding::LeaR,
            properties: 0x010d,
        },
    ),
    (
        0x3fbe,
        0x0db4,
        Entry {
            name: InstructionName::Lea,
            encoding: Encoding::LeaI,
            properties: 0x0125,
        },
    ),
    (
        0x3ffe,
        0x12f4,
        Entry {
            name: InstructionName::Lea,
            encoding: Encoding::LeaC,
            properties: 0x0105,
        },
    ),
    (
        0x3ffe,
        0x16f6,
        Entry {
            name: InstructionName::LeaHi,
            encoding: Encoding::LeaHiR,
            properties: 0x014d,
        },
    ),
    (
        0x3f00,
        0x0600,
        Entry {
            name: InstructionName::LeaHi,
            encoding: Encoding::LeaHiC,
            properties: 0x0145,
        },
    ),
    (
        0x3ffe,
        0x1434,
        Entry {
            name: InstructionName::Lepc,
            encoding: Encoding::Lepc,
            properties: 0x0000,
        },
    ),
    (
        0x3ffc,
        0x38c4,
        Entry {
            name: InstructionName::Longjmp,
            encoding: Encoding::Longjmp,
            properties: 0x4000,
        },
    ),
    (
        0x3ffe,
        0x1710,
        Entry {
            name: InstructionName::Lop,
            encoding: Encoding::LopR,
            properties: 0x010d,
        },
    ),
    (
        0x3fbe,
        0x0e10,
        Entry {
            name: InstructionName::Lop,
            encoding: Encoding::LopI,
            properties: 0x0125,
        },
    ),
    (
        0x3ffe,
        0x1310,
        Entry {
            name: InstructionName::Lop,
            encoding: Encoding::LopC,
            properties: 0x0105,
        },
    ),
    (
        0x3ffe,
        0x16f8,
        Entry {
            name: InstructionName::Lop3,
            encoding: Encoding::Lop3R,
            properties: 0x014d,
        },
    ),
    (
        0x3f00,
        0x0f00,
        Entry {
            name: InstructionName::Lop3,
            encoding: Encoding::Lop3I,
            properties: 0x0065,
        },
    ),
    (
        0x3f80,
        0x0080,
        Entry {
            name: InstructionName::Lop3,
            encoding: Encoding::Lop3C,
            properties: 0x0045,
        },
    ),
    (
        0x3f00,
        0x0100,
        Entry {
            name: InstructionName::Lop32i,
            encoding: Encoding::Lop32i,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3be6,
        Entry {
            name: InstructionName::Membar,
            encoding: Encoding::Membar,
            properties: 0x0000,
        },
    ),
    (
        0x3ffe,
        0x1726,
        Entry {
            name: InstructionName::Mov,
            encoding: Encoding::MovR,
            properties: 0x0005,
        },
    ),
    (
        0x3fbe,
        0x0e26,
        Entry {
            name: InstructionName::Mov,
            encoding: Encoding::MovI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x1326,
        Entry {
            name: InstructionName::Mov,
            encoding: Encoding::MovC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffc,
        0x0040,
        Entry {
            name: InstructionName::Mov32i,
            encoding: Encoding::Mov32i,
            properties: 0x0001,
        },
    ),
    (
        0x3ffe,
        0x1420,
        Entry {
            name: InstructionName::Mufu,
            encoding: Encoding::Mufu,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x142c,
        Entry {
            name: InstructionName::Nop,
            encoding: Encoding::Nop,
            properties: 0x0000,
        },
    ),
    (
        0x3ffe,
        0x3ef8,
        Entry {
            name: InstructionName::Out,
            encoding: Encoding::OutR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x3db8,
        Entry {
            name: InstructionName::Out,
            encoding: Encoding::OutI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x3af8,
        Entry {
            name: InstructionName::Out,
            encoding: Encoding::OutC,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x173a,
        Entry {
            name: InstructionName::P2r,
            encoding: Encoding::P2rR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e3a,
        Entry {
            name: InstructionName::P2r,
            encoding: Encoding::P2rI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x133a,
        Entry {
            name: InstructionName::P2r,
            encoding: Encoding::P2rC,
            properties: 0x0005,
        },
    ),
    (
        0x3ffc,
        0x38a8,
        Entry {
            name: InstructionName::Pbk,
            encoding: Encoding::Pbk,
            properties: 0x8000,
        },
    ),
    (
        0x3ffc,
        0x38ac,
        Entry {
            name: InstructionName::Pcnt,
            encoding: Encoding::Pcnt,
            properties: 0x8000,
        },
    ),
    (
        0x3ffc,
        0x388c,
        Entry {
            name: InstructionName::Pexit,
            encoding: Encoding::Pexit,
            properties: 0x0000,
        },
    ),
    (
        0x3ffe,
        0x3bfa,
        Entry {
            name: InstructionName::Pixld,
            encoding: Encoding::Pixld,
            properties: 0x0285,
        },
    ),
    (
        0x3ffc,
        0x38a0,
        Entry {
            name: InstructionName::Plongjmp,
            encoding: Encoding::Plongjmp,
            properties: 0xc000,
        },
    ),
    (
        0x3ffe,
        0x1702,
        Entry {
            name: InstructionName::Popc,
            encoding: Encoding::PopcR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e02,
        Entry {
            name: InstructionName::Popc,
            encoding: Encoding::PopcI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x1302,
        Entry {
            name: InstructionName::Popc,
            encoding: Encoding::PopcC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffc,
        0x389c,
        Entry {
            name: InstructionName::Pret,
            encoding: Encoding::Pret,
            properties: 0x8000,
        },
    ),
    (
        0x3ffc,
        0x16f0,
        Entry {
            name: InstructionName::Prmt,
            encoding: Encoding::PrmtR,
            properties: 0x004d,
        },
    ),
    (
        0x3fbc,
        0x0db0,
        Entry {
            name: InstructionName::Prmt,
            encoding: Encoding::PrmtI,
            properties: 0x0065,
        },
    ),
    (
        0x3ffc,
        0x12f0,
        Entry {
            name: InstructionName::Prmt,
            encoding: Encoding::PrmtC,
            properties: 0x0045,
        },
    ),
    (
        0x3ffc,
        0x14f0,
        Entry {
            name: InstructionName::Prmt,
            encoding: Encoding::PrmtRc,
            properties: 0x0045,
        },
    ),
    (
        0x3ffe,
        0x1422,
        Entry {
            name: InstructionName::Pset,
            encoding: Encoding::Pset,
            properties: 0x0801,
        },
    ),
    (
        0x3ffe,
        0x1424,
        Entry {
            name: InstructionName::Psetp,
            encoding: Encoding::Psetp,
            properties: 0x0c80,
        },
    ),
    (
        0x3ffe,
        0x3c30,
        Entry {
            name: InstructionName::R2b,
            encoding: Encoding::R2b,
            properties: 0x0008,
        },
    ),
    (
        0x3ffe,
        0x173c,
        Entry {
            name: InstructionName::R2p,
            encoding: Encoding::R2pR,
            properties: 0x000c,
        },
    ),
    (
        0x3fbe,
        0x0e3c,
        Entry {
            name: InstructionName::R2p,
            encoding: Encoding::R2pI,
            properties: 0x0024,
        },
    ),
    (
        0x3ffe,
        0x133c,
        Entry {
            name: InstructionName::R2p,
            encoding: Encoding::R2pC,
            properties: 0x0004,
        },
    ),
    (
        0x3ffc,
        0x38e0,
        Entry {
            name: InstructionName::Ram,
            encoding: Encoding::Ram,
            properties: 0x8000,
        },
    ),
    (
        0x3ffe,
        0x3afe,
        Entry {
            name: InstructionName::Red,
            encoding: Encoding::Red,
            properties: 0x0014,
        },
    ),
    (
        0x3ffc,
        0x38c8,
        Entry {
            name: InstructionName::Ret,
            encoding: Encoding::Ret,
            properties: 0x4000,
        },
    ),
    (
        0x3ffe,
        0x1724,
        Entry {
            name: InstructionName::Rro,
            encoding: Encoding::RroR,
            properties: 0x0009,
        },
    ),
    (
        0x3fbe,
        0x0e24,
        Entry {
            name: InstructionName::Rro,
            encoding: Encoding::RroI,
            properties: 0x0021,
        },
    ),
    (
        0x3ffe,
        0x1324,
        Entry {
            name: InstructionName::Rro,
            encoding: Encoding::RroC,
            properties: 0x0001,
        },
    ),
    (
        0x3ffc,
        0x38d8,
        Entry {
            name: InstructionName::Rtt,
            encoding: Encoding::Rtt,
            properties: 0x8000,
        },
    ),
    (
        0x3ffe,
        0x3c32,
        Entry {
            name: InstructionName::S2r,
            encoding: Encoding::S2r,
            properties: 0x0001,
        },
    ),
    (
        0x3ffc,
        0x38dc,
        Entry {
            name: InstructionName::Sam,
            encoding: Encoding::Sam,
            properties: 0x8000,
        },
    ),
    (
        0x3ffe,
        0x1728,
        Entry {
            name: InstructionName::Sel,
            encoding: Encoding::SelR,
            properties: 0x080d,
        },
    ),
    (
        0x3fbe,
        0x0e28,
        Entry {
            name: InstructionName::Sel,
            encoding: Encoding::SelI,
            properties: 0x0825,
        },
    ),
    (
        0x3ffe,
        0x1328,
        Entry {
            name: InstructionName::Sel,
            encoding: Encoding::SelC,
            properties: 0x0805,
        },
    ),
    (
        0x3ffc,
        0x38b8,
        Entry {
            name: InstructionName::Setcrsptr,
            encoding: Encoding::Setcrsptr,
            properties: 0x8004,
        },
    ),
    (
        0x3ffc,
        0x38bc,
        Entry {
            name: InstructionName::Setlmembase,
            encoding: Encoding::Setlmembase,
            properties: 0x8004,
        },
    ),
    (
        0x3ffe,
        0x16fe,
        Entry {
            name: InstructionName::Shf,
            encoding: Encoding::ShfLR,
            properties: 0x004d,
        },
    ),
    (
        0x3ffe,
        0x173e,
        Entry {
            name: InstructionName::Shf,
            encoding: Encoding::ShfRR,
            properties: 0x004d,
        },
    ),
    (
        0x3fbe,
        0x0dbe,
        Entry {
            name: InstructionName::Shf,
            encoding: Encoding::ShfLI,
            properties: 0x0065,
        },
    ),
    (
        0x3fbe,
        0x0e3e,
        Entry {
            name: InstructionName::Shf,
            encoding: Encoding::ShfRI,
            properties: 0x0065,
        },
    ),
    (
        0x3ffe,
        0x3bc4,
        Entry {
            name: InstructionName::Shfl,
            encoding: Encoding::Shfl,
            properties: 0x014d,
        },
    ),
    (
        0x3ffe,
        0x1712,
        Entry {
            name: InstructionName::Shl,
            encoding: Encoding::ShlR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e12,
        Entry {
            name: InstructionName::Shl,
            encoding: Encoding::ShlI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x1312,
        Entry {
            name: InstructionName::Shl,
            encoding: Encoding::ShlC,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x170a,
        Entry {
            name: InstructionName::Shr,
            encoding: Encoding::ShrR,
            properties: 0x000d,
        },
    ),
    (
        0x3fbe,
        0x0e0a,
        Entry {
            name: InstructionName::Shr,
            encoding: Encoding::ShrI,
            properties: 0x0025,
        },
    ),
    (
        0x3ffe,
        0x130a,
        Entry {
            name: InstructionName::Shr,
            encoding: Encoding::ShrC,
            properties: 0x0005,
        },
    ),
    (
        0x3ffc,
        0x38a4,
        Entry {
            name: InstructionName::Ssy,
            encoding: Encoding::Ssy,
            properties: 0x8000,
        },
    ),
    (
        0x3800,
        0x2800,
        Entry {
            name: InstructionName::St,
            encoding: Encoding::St,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bb6,
        Entry {
            name: InstructionName::Stg,
            encoding: Encoding::Stg,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3bd4,
        Entry {
            name: InstructionName::Stl,
            encoding: Encoding::Stl,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3ba8,
        Entry {
            name: InstructionName::Stp,
            encoding: Encoding::Stp,
            properties: 0x8000,
        },
    ),
    (
        0x3ffe,
        0x3bd6,
        Entry {
            name: InstructionName::Sts,
            encoding: Encoding::Sts,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3a9c,
        Entry {
            name: InstructionName::SuatomB,
            encoding: Encoding::SuatomB,
            properties: 0x004d,
        },
    ),
    (
        0x3fd0,
        0x3a80,
        Entry {
            name: InstructionName::Suatom,
            encoding: Encoding::Suatom,
            properties: 0x000d,
        },
    ),
    (
        0x3ff0,
        0x3ae0,
        Entry {
            name: InstructionName::SuatomB2,
            encoding: Encoding::SuatomB2,
            properties: 0x004d,
        },
    ),
    (
        0x3ffe,
        0x3ab4,
        Entry {
            name: InstructionName::SuatomCasB,
            encoding: Encoding::SuatomCasB,
            properties: 0x01cd,
        },
    ),
    (
        0x3fa0,
        0x3aa0,
        Entry {
            name: InstructionName::SuatomCas,
            encoding: Encoding::SuatomCas,
            properties: 0x018d,
        },
    ),
    (
        0x3ffe,
        0x3ac4,
        Entry {
            name: InstructionName::SuldDB,
            encoding: Encoding::SuldDB,
            properties: 0x21c5,
        },
    ),
    (
        0x3ffe,
        0x3ac6,
        Entry {
            name: InstructionName::SuldD,
            encoding: Encoding::SuldD,
            properties: 0x1185,
        },
    ),
    (
        0x3ffe,
        0x3ac0,
        Entry {
            name: InstructionName::SuldB,
            encoding: Encoding::SuldB,
            properties: 0x21c5,
        },
    ),
    (
        0x3ffe,
        0x3ac2,
        Entry {
            name: InstructionName::Suld,
            encoding: Encoding::Suld,
            properties: 0x1185,
        },
    ),
    (
        0x3ffe,
        0x3ad4,
        Entry {
            name: InstructionName::SuredB,
            encoding: Encoding::SuredB,
            properties: 0x0045,
        },
    ),
    (
        0x3ffe,
        0x3ad6,
        Entry {
            name: InstructionName::Sured,
            encoding: Encoding::Sured,
            properties: 0x0005,
        },
    ),
    (
        0x3ffe,
        0x3acc,
        Entry {
            name: InstructionName::SustDB,
            encoding: Encoding::SustDB,
            properties: 0x2045,
        },
    ),
    (
        0x3ffe,
        0x3ace,
        Entry {
            name: InstructionName::SustD,
            encoding: Encoding::SustD,
            properties: 0x1005,
        },
    ),
    (
        0x3ffe,
        0x3ac8,
        Entry {
            name: InstructionName::SustB,
            encoding: Encoding::SustB,
            properties: 0x2045,
        },
    ),
    (
        0x3ffe,
        0x3aca,
        Entry {
            name: InstructionName::Sust,
            encoding: Encoding::Sust,
            properties: 0x1005,
        },
    ),
    (
        0x3ffe,
        0x3c3e,
        Entry {
            name: InstructionName::Sync,
            encoding: Encoding::Sync,
            properties: 0x4000,
        },
    ),
    (
        0x3e00,
        0x3000,
        Entry {
            name: InstructionName::Tex,
            encoding: Encoding::Tex,
            properties: 0x120d,
        },
    ),
    (
        0x3ff0,
        0x37a0,
        Entry {
            name: InstructionName::TexB,
            encoding: Encoding::TexB,
            properties: 0x220d,
        },
    ),
    (
        0x3f80,
        0x3600,
        Entry {
            name: InstructionName::Texs,
            encoding: Encoding::Texs,
            properties: 0x100f,
        },
    ),
    (
        0x3f80,
        0x3400,
        Entry {
            name: InstructionName::TexsF16,
            encoding: Encoding::TexsF16,
            properties: 0x100f,
        },
    ),
    (
        0x3fc0,
        0x3700,
        Entry {
            name: InstructionName::Tld,
            encoding: Encoding::Tld,
            properties: 0x120d,
        },
    ),
    (
        0x3fc0,
        0x3740,
        Entry {
            name: InstructionName::TldB,
            encoding: Encoding::TldB,
            properties: 0x220d,
        },
    ),
    (
        0x3f80,
        0x3680,
        Entry {
            name: InstructionName::Tlds,
            encoding: Encoding::Tlds,
            properties: 0x100f,
        },
    ),
    (
        0x3f80,
        0x3480,
        Entry {
            name: InstructionName::TldsF16,
            encoding: Encoding::TldsF16,
            properties: 0x100f,
        },
    ),
    (
        0x3f00,
        0x3200,
        Entry {
            name: InstructionName::Tld4,
            encoding: Encoding::Tld4,
            properties: 0x120d,
        },
    ),
    (
        0x3ff0,
        0x37b0,
        Entry {
            name: InstructionName::Tld4B,
            encoding: Encoding::Tld4B,
            properties: 0x220d,
        },
    ),
    (
        0x3ff0,
        0x37c0,
        Entry {
            name: InstructionName::Tld4s,
            encoding: Encoding::Tld4s,
            properties: 0x100f,
        },
    ),
    (
        0x3ff0,
        0x37e0,
        Entry {
            name: InstructionName::Tld4sF16,
            encoding: Encoding::Tld4sF16,
            properties: 0x100f,
        },
    ),
    (
        0x3ffe,
        0x37d6,
        Entry {
            name: InstructionName::Tmml,
            encoding: Encoding::Tmml,
            properties: 0x100d,
        },
    ),
    (
        0x3ffe,
        0x37d8,
        Entry {
            name: InstructionName::TmmlB,
            encoding: Encoding::TmmlB,
            properties: 0x200d,
        },
    ),
    (
        0x3ffe,
        0x37d0,
        Entry {
            name: InstructionName::Txa,
            encoding: Encoding::Txa,
            properties: 0x1005,
        },
    ),
    (
        0x3fe0,
        0x3780,
        Entry {
            name: InstructionName::Txd,
            encoding: Encoding::Txd,
            properties: 0x120d,
        },
    ),
    (
        0x3ff0,
        0x3790,
        Entry {
            name: InstructionName::TxdB,
            encoding: Encoding::TxdB,
            properties: 0x220d,
        },
    ),
    (
        0x3ffe,
        0x37d2,
        Entry {
            name: InstructionName::Txq,
            encoding: Encoding::Txq,
            properties: 0x1005,
        },
    ),
    (
        0x3ffe,
        0x37d4,
        Entry {
            name: InstructionName::TxqB,
            encoding: Encoding::TxqB,
            properties: 0x2005,
        },
    ),
    (
        0x3fc0,
        0x1500,
        Entry {
            name: InstructionName::Vabsdiff,
            encoding: Encoding::Vabsdiff,
            properties: 0x004d,
        },
    ),
    (
        0x3fe0,
        0x1400,
        Entry {
            name: InstructionName::Vabsdiff4,
            encoding: Encoding::Vabsdiff4,
            properties: 0x004d,
        },
    ),
    (
        0x3f00,
        0x0800,
        Entry {
            name: InstructionName::Vadd,
            encoding: Encoding::Vadd,
            properties: 0x004d,
        },
    ),
    (
        0x3fc0,
        0x17c0,
        Entry {
            name: InstructionName::Vmad,
            encoding: Encoding::Vmad,
            properties: 0x004d,
        },
    ),
    (
        0x3f80,
        0x0e80,
        Entry {
            name: InstructionName::Vmnmx,
            encoding: Encoding::Vmnmx,
            properties: 0x004d,
        },
    ),
    (
        0x3ffe,
        0x1436,
        Entry {
            name: InstructionName::Vote,
            encoding: Encoding::Vote,
            properties: 0x0a81,
        },
    ),
    (
        0x3ffe,
        0x1438,
        Entry {
            name: InstructionName::Votevtg,
            encoding: Encoding::Votevtg,
            properties: 0x0000,
        },
    ),
    (
        0x3f80,
        0x1000,
        Entry {
            name: InstructionName::Vset,
            encoding: Encoding::Vset,
            properties: 0x004d,
        },
    ),
    (
        0x3ffe,
        0x143c,
        Entry {
            name: InstructionName::Vsetp,
            encoding: Encoding::Vsetp,
            properties: 0x0c8c,
        },
    ),
    (
        0x3fc0,
        0x15c0,
        Entry {
            name: InstructionName::Vshl,
            encoding: Encoding::Vshl,
            properties: 0x004d,
        },
    ),
    (
        0x3fc0,
        0x1580,
        Entry {
            name: InstructionName::Vshr,
            encoding: Encoding::Vshr,
            properties: 0x004d,
        },
    ),
    (
        0x3ff0,
        0x16c0,
        Entry {
            name: InstructionName::Xmad,
            encoding: Encoding::XmadR,
            properties: 0x004d,
        },
    ),
    (
        0x3fb0,
        0x0d80,
        Entry {
            name: InstructionName::Xmad,
            encoding: Encoding::XmadI,
            properties: 0x0065,
        },
    ),
    (
        0x3f80,
        0x1380,
        Entry {
            name: InstructionName::Xmad,
            encoding: Encoding::XmadC,
            properties: 0x0045,
        },
    ),
    (
        0x3fe0,
        0x1440,
        Entry {
            name: InstructionName::Xmad,
            encoding: Encoding::XmadRc,
            properties: 0x0045,
        },
    ),
];
const fn table() -> [Entry; 16384] {
    let mut output = [INVALID; 16384];
    let mut specificity = [0; 16384];
    let mut p = 0;
    while p < PATTERNS.len() {
        let (mask, value, entry) = PATTERNS[p];
        let bits = mask.count_ones();
        let free = !mask & 0x3fff;
        let mut subset = free;
        loop {
            let index = (value | subset) as usize;
            if bits > specificity[index] {
                output[index] = entry;
                specificity[index] = bits;
            }
            if subset == 0 {
                break;
            }
            subset = (subset - 1) & free;
        }
        p += 1;
    }
    output
}
pub(super) static TABLE: [Entry; 16384] = table();
