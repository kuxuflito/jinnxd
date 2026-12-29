use super::lower_instruction;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::{
    ir::{Guard, InstructionBody, Opcode, Register, Value},
    maxwell::identify,
};
use serde_json::{Value as Json, json};
use std::collections::{BTreeMap, BTreeSet};

fn operand(value: Value) -> Json {
    match value {
        Value::Undefined => json!({"kind": "undefined"}),
        Value::Argument(index) => json!({"kind": "argument", "index": index}),
        Value::Constant(value) => json!({"kind": "constant", "value": value}),
        Value::Register(register) => {
            let (kind, index) = match register {
                Register::Gpr(index) => ("Gpr", index),
                Register::Predicate(index) => ("Predicate", index),
                Register::Flag(index) => ("Flag", index),
                Register::VertexOutput(index) => ("VertexOutput", index),
                Register::Uniform(index) => ("Uniform", index),
                Register::UniformPredicate(index) => ("UniformPredicate", index),
            };
            json!({"kind": kind, "index": index})
        }
        Value::Local(index) => json!({"kind": "local", "index": index}),
        Value::ConstantBuffer { slot, word } => json!({"kind": "cb", "slot": slot, "word": word}),
    }
}

#[test]
fn scalar_emission_and_predication_match_the_recording() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut cases = 0;
    let mut forms = BTreeSet::new();
    let mut guards = BTreeSet::new();
    let mut additions = BTreeSet::new();
    let mut truth_tables = BTreeSet::new();
    let mut conditions = BTreeSet::new();
    let mut predicate_modes = BTreeSet::new();
    let mut transfers = BTreeSet::new();
    let mut comparisons = BTreeSet::new();
    let mut float_fields = BTreeSet::new();
    let mut float_comparison_fields = BTreeSet::new();
    let mut integer_conversions = BTreeSet::new();
    let mut double_fields = BTreeSet::new();
    let mut invalid_float_pairs = BTreeSet::new();
    let mut mufu_operations = BTreeSet::new();
    let mut range_modes = BTreeSet::new();
    let mut half_fields = BTreeSet::new();
    let mut video_fields = BTreeSet::new();
    for line in recording.lines() {
        let expected: Json = serde_json::from_str(line).unwrap();
        let id = expected["input"]["id"].as_str().unwrap();
        let word = u64::from_str_radix(expected["input"]["word"].as_str().unwrap(), 16).unwrap();
        let form = expected["input"]["encoding"]
            .as_str()
            .expect("each input names its intended encoding");
        let instruction = identify(8, word);
        if matches!(
            form,
            "S2r"
                | "Vote"
                | "Fswzadd"
                | "Bar"
                | "Depbar"
                | "Membar"
                | "Ldc"
                | "Ldl"
                | "Lds"
                | "Stl"
                | "Sts"
                | "Atoms"
                | "Ld"
                | "Ldg"
                | "St"
                | "Stg"
        ) {
            continue; // Dedicated tests capture input and synchronization behavior.
        }
        assert_eq!(expected["encoding"], form, "original decoder form: {id}");
        assert_eq!(
            format!("{:?}", instruction.encoding),
            form,
            "native decoder form: {id}"
        );
        forms.insert(form.to_owned());
        let fields = &expected["fields"];
        if matches!(form, "Vmad" | "Vmnmx" | "Vsetp") {
            for (name, value) in fields.as_object().unwrap() {
                video_fields.insert((form.to_owned(), name.clone(), value.to_string()));
            }
        }
        if form.starts_with("Hadd")
            || form.starts_with("Hmul")
            || form.starts_with("Hfma")
            || form.starts_with("Hset")
        {
            for (name, value) in fields.as_object().unwrap() {
                half_fields.insert((form.to_owned(), name.clone(), value.to_string()));
            }
        }
        if form == "Mufu" {
            mufu_operations.insert(fields["MufuOp"].as_str().unwrap().to_owned());
        } else if form.starts_with("Rro") {
            range_modes.insert((form.to_owned(), fields["RroOp"].as_bool().unwrap()));
        }
        if form.starts_with("Dadd")
            || form.starts_with("Dmul")
            || form.starts_with("Dfma")
            || form.starts_with("Dmnmx")
        {
            for (name, value) in fields.as_object().unwrap() {
                double_fields.insert((form.to_owned(), name.clone(), value.to_string()));
            }
        }
        if form.starts_with("I2i") {
            integer_conversions.insert((
                form.to_owned(),
                fields["ISrcFmt"].as_str().unwrap().to_owned(),
                fields["IDstFmt"].as_str().unwrap().to_owned(),
                fields["ByteSel"].as_str().unwrap().to_owned(),
                fields["Sat"].as_bool().unwrap(),
            ));
        }
        if form.starts_with("Fcmp") || form.starts_with("Fset") || form.starts_with("Dset") {
            for (name, value) in fields.as_object().unwrap() {
                float_comparison_fields.insert((form.to_owned(), name.clone(), value.to_string()));
            }
        }
        if form.starts_with("Fadd")
            || form.starts_with("Fmul")
            || form.starts_with("Ffma")
            || form.starts_with("Fmnmx")
        {
            for (name, value) in fields.as_object().unwrap() {
                float_fields.insert((form.to_owned(), name.clone(), value.to_string()));
            }
        }
        let (predicate, inverted) = if fields.get("Pred").is_none() {
            assert!(
                instruction.properties & 0x8000 != 0 || form == "Lepc",
                "missing predicate decoder fields: {id}"
            );
            ((word >> 16) & 7, word & (1 << 19) != 0)
        } else {
            (
                fields["Pred"].as_u64().unwrap(),
                fields["PredInv"].as_bool().unwrap(),
            )
        };
        guards.insert((form.to_owned(), predicate, inverted));
        if matches!(form, "IaddR" | "IaddI" | "IaddC" | "Iadd32i") {
            additions.insert((
                form.to_owned(),
                fields["AvgMode"].as_str().unwrap().to_owned(),
                fields["WriteCC"].as_bool().unwrap(),
                fields["X"].as_bool().unwrap(),
            ));
        }
        if matches!(form, "Lop3R" | "Lop3I" | "Lop3C") {
            truth_tables.insert((form.to_owned(), fields["Imm"].as_u64().unwrap()));
        }
        if matches!(form, "Cset" | "Csetp") {
            conditions.insert((form.to_owned(), fields["Ccc"].as_str().unwrap().to_owned()));
        }
        if matches!(form, "Pset" | "Psetp") {
            predicate_modes.insert((
                form.to_owned(),
                fields["BoolOpAB"].as_str().unwrap().to_owned(),
                fields["BoolOpC"].as_str().unwrap().to_owned(),
            ));
        }
        if form.starts_with("P2r") || form.starts_with("R2p") {
            transfers.insert((
                form.to_owned(),
                fields["ByteSel"].as_str().unwrap().to_owned(),
                fields["Ccpr"].as_bool().unwrap(),
            ));
        }
        if form.starts_with("Icmp") || form.starts_with("Iset") {
            comparisons.insert((
                form.to_owned(),
                fields["IComp"].as_str().unwrap().to_owned(),
                fields["Signed"].as_bool().unwrap(),
                fields["X"].as_bool().unwrap_or(false),
            ));
        }
        if expected["input"]["admission"] == "invalid-half-double" {
            assert!(lower_instruction(instruction).is_err(), "{id}");
            assert!(expected["warnings"].as_array().unwrap().is_empty(), "{id}");
            let operations = expected["operations"].as_array().unwrap();
            let opcodes: Vec<_> = operations
                .iter()
                .map(|op| op["opcode"].as_str().unwrap())
                .collect();
            let source = fields["SrcFmt"].as_str().unwrap();
            let destination = fields["DstFmt"].as_str().unwrap();
            invalid_float_pairs.insert((
                form.to_owned(),
                source.to_owned(),
                destination.to_owned(),
            ));
            assert!(
                opcodes.contains(&if source == "F16" {
                    "UnpackHalf2x16"
                } else {
                    "PackDouble2x32"
                }),
                "{id}"
            );
            assert!(
                opcodes.contains(&if destination == "F64" {
                    "UnpackDouble2x32"
                } else {
                    "PackHalf2x16"
                }),
                "{id}"
            );
            assert!(
                !opcodes.iter().any(|opcode| opcode.starts_with("Convert")),
                "{id}"
            );
            cases += 1;
            continue;
        }
        let body = lower_instruction(instruction).unwrap();
        let recorded_operations = expected["operations"].as_array().unwrap();
        let branches: Vec<_> = recorded_operations
            .iter()
            .filter(|op| {
                matches!(
                    op["opcode"].as_str().unwrap(),
                    "BranchIfTrue" | "BranchIfFalse"
                )
            })
            .collect();
        match body.guard {
            Guard::Always | Guard::Never => assert!(branches.is_empty(), "{id}"),
            Guard::Predicate { index, inverted } => {
                assert_eq!(branches.len(), 1, "{id}");
                assert_eq!(
                    branches[0]["opcode"],
                    if inverted {
                        "BranchIfTrue"
                    } else {
                        "BranchIfFalse"
                    },
                    "{id}"
                );
                assert_eq!(
                    branches[0]["sources"],
                    json!([{"kind": "Predicate", "index": index}]),
                    "{id}"
                );
            }
        }
        let expected_body: Vec<_> = recorded_operations
            .iter()
            .filter(|op| {
                !matches!(
                    op["opcode"].as_str().unwrap(),
                    "MarkLabel" | "Return" | "BranchIfTrue" | "BranchIfFalse"
                )
            })
            .cloned()
            .collect();
        let actual_body: Vec<_> = body
            .operations
            .iter()
            .map(|op| {
                let mut operation = json!({"opcode": match op.opcode {
                    Opcode::ExponentB2F32 => "ExponentB2, FP32".to_owned(),
                    Opcode::LogarithmB2F32 => "LogarithmB2, FP32".to_owned(),
                    Opcode::DivideF32 => "Divide, FP32".to_owned(),
                    Opcode::ReciprocalSquareRootF32 => "ReciprocalSquareRoot, FP32".to_owned(),
                    Opcode::SquareRootF32 => "SquareRoot, FP32".to_owned(),
                    Opcode::DivideF64 => "Divide, FP64".to_owned(),
                    Opcode::ReciprocalSquareRootF64 => "ReciprocalSquareRoot, FP64".to_owned(),
                    Opcode::PackF16 => "PackHalf2x16".to_owned(),
                    Opcode::ConvertF64ToF32 => "ConvertFP64ToFP32".to_owned(),
                    Opcode::ConvertF32ToS32 => "ConvertFP32ToS32".to_owned(),
                    Opcode::ConvertF32ToU32 => "ConvertFP32ToU32".to_owned(),
                    Opcode::ConvertF64ToS32 => "ConvertFP64ToS32".to_owned(),
                    Opcode::ConvertF64ToU32 => "ConvertFP64ToU32".to_owned(),
                    Opcode::ConvertS32ToF32 => "ConvertS32ToFP32".to_owned(),
                    Opcode::ConvertU32ToF32 => "ConvertU32ToFP32".to_owned(),
                    Opcode::ConvertS32ToF64 => "ConvertS32ToFP64".to_owned(),
                    Opcode::ConvertU32ToF64 => "ConvertU32ToFP64".to_owned(),
                    Opcode::RoundF32 => "Round, FP32".to_owned(),
                    Opcode::FloorF32 => "Floor, FP32".to_owned(),
                    Opcode::CeilF32 => "Ceiling, FP32".to_owned(),
                    Opcode::TruncateF32 => "Truncate, FP32".to_owned(),
                    Opcode::RoundF64 => "Round, FP64".to_owned(),
                    Opcode::FloorF64 => "Floor, FP64".to_owned(),
                    Opcode::CeilF64 => "Ceiling, FP64".to_owned(),
                    Opcode::TruncateF64 => "Truncate, FP64".to_owned(),
                    Opcode::ClampF64 => "Clamp, FP64".to_owned(),
                    Opcode::UnpackF16Low | Opcode::UnpackF16High => "UnpackHalf2x16".to_owned(),
                    Opcode::MinimumS32 => "Minimum".to_owned(),
                    Opcode::AbsoluteS32 => "Absolute".to_owned(),
                    Opcode::ClampS32 => "Clamp".to_owned(),
                    Opcode::MaximumS32 => "Maximum".to_owned(),
                    Opcode::AddF32 => "Add, FP32".to_owned(),
                    Opcode::MultiplyF32 => "Multiply, FP32".to_owned(),
                    Opcode::FusedMultiplyAddF32 => "FusedMultiplyAdd, FP32".to_owned(),
                    Opcode::AbsoluteF32 => "Absolute, FP32".to_owned(),
                    Opcode::NegateF32 => "Negate, FP32".to_owned(),
                    Opcode::MinimumF32 => "Minimum, FP32".to_owned(),
                    Opcode::MaximumF32 => "Maximum, FP32".to_owned(),
                    Opcode::ClampF32 => "Clamp, FP32".to_owned(),
                    Opcode::CompareEqualF32 => "CompareEqual, FP32".to_owned(),
                    Opcode::CompareLessF32 => "CompareLess, FP32".to_owned(),
                    Opcode::CompareNotEqualF32 => "CompareNotEqual, FP32".to_owned(),
                    Opcode::CompareLessOrEqualF32 => "CompareLessOrEqual, FP32".to_owned(),
                    Opcode::CompareGreaterF32 => "CompareGreater, FP32".to_owned(),
                    Opcode::CompareGreaterOrEqualF32 => "CompareGreaterOrEqual, FP32".to_owned(),
                    Opcode::IsNanF32 => "IsNan, FP32".to_owned(),
                    Opcode::PackF64 => "PackDouble2x32".to_owned(),
                    Opcode::UnpackF64Low | Opcode::UnpackF64High => "UnpackDouble2x32".to_owned(),
                    Opcode::ConvertF32ToF64 => "ConvertFP32ToFP64".to_owned(),
                    Opcode::AddF64 => "Add, FP64".to_owned(),
                    Opcode::MultiplyF64 => "Multiply, FP64".to_owned(),
                    Opcode::FusedMultiplyAddF64 => "FusedMultiplyAdd, FP64".to_owned(),
                    Opcode::AbsoluteF64 => "Absolute, FP64".to_owned(),
                    Opcode::NegateF64 => "Negate, FP64".to_owned(),
                    Opcode::CompareEqualF64 => "CompareEqual, FP64".to_owned(),
                    Opcode::CompareLessF64 => "CompareLess, FP64".to_owned(),
                    Opcode::CompareNotEqualF64 => "CompareNotEqual, FP64".to_owned(),
                    Opcode::CompareLessOrEqualF64 => "CompareLessOrEqual, FP64".to_owned(),
                    Opcode::CompareGreaterF64 => "CompareGreater, FP64".to_owned(),
                    Opcode::CompareGreaterOrEqualF64 => "CompareGreaterOrEqual, FP64".to_owned(),
                    Opcode::IsNanF64 => "IsNan, FP64".to_owned(),
                    Opcode::MinimumF64 => "Minimum, FP64".to_owned(),
                    Opcode::MaximumF64 => "Maximum, FP64".to_owned(),
                    other => format!("{other:?}"),
                }, "destination": operand(op.destinations[0]),
                "sources": op.sources.iter().copied().map(operand).collect::<Vec<_>>()});
                if matches!(op.opcode, Opcode::UnpackF64Low | Opcode::UnpackF64High) {
                    operation["component"] = json!(u8::from(op.opcode == Opcode::UnpackF64High));
                }
                if matches!(op.opcode, Opcode::UnpackF16Low | Opcode::UnpackF16High) {
                    operation["component"] = json!(u8::from(op.opcode == Opcode::UnpackF16High));
                }
                operation
            })
            .collect();
        if matches!(
            expected["input"]["comparison"].as_str(),
            Some("boolean" | "results")
        ) {
            compare_results(&body, &expected_body, id);
        } else {
            assert_eq!(actual_body, expected_body, "{id}");
        }
        assert_eq!(json!(body.warnings), expected["warnings"], "{id}");
        cases += 1;
    }
    let required_forms = [
        "AtomCas",
        "AtomsCas",
        "B2r",
        "Bpt",
        "Cctl",
        "Cctll",
        "Cctlt",
        "Cs2r",
        "Getcrsptr",
        "Getlmembase",
        "Ide",
        "Lepc",
        "Pixld",
        "R2b",
        "Ram",
        "Sam",
        "Setcrsptr",
        "Setlmembase",
        "Stp",
        "Txa",
        "Isberd",
        "FchkR",
        "FchkI",
        "FchkC",
        "PrmtR",
        "PrmtI",
        "PrmtC",
        "PrmtRc",
        "IdpR",
        "IdpC",
        "ImadspR",
        "ImadspI",
        "ImadspC",
        "ImadspRc",
        "Vabsdiff",
        "Vabsdiff4",
        "Vadd",
        "Vset",
        "Vshl",
        "Vshr",
        "Votevtg",
        "Vmad",
        "Vmnmx",
        "Vsetp",
        "Hset2R",
        "Hset2I",
        "Hset2C",
        "Hsetp2R",
        "Hsetp2I",
        "Hsetp2C",
        "Hadd2R",
        "Hadd2I",
        "Hadd2C",
        "Hadd232i",
        "Hmul2R",
        "Hmul2I",
        "Hmul2C",
        "Hmul232i",
        "Hfma2R",
        "Hfma2I",
        "Hfma2C",
        "Hfma2Rc",
        "Hfma232i",
        "Mufu",
        "RroR",
        "RroI",
        "RroC",
        "F2fR",
        "F2fI",
        "F2fC",
        "F2iR",
        "F2iI",
        "F2iC",
        "I2fR",
        "I2fI",
        "I2fC",
        "MovR",
        "MovI",
        "MovC",
        "Mov32i",
        "SelR",
        "SelI",
        "SelC",
        "Nop",
        "IaddR",
        "IaddI",
        "IaddC",
        "Iadd32i",
        "Iadd3R",
        "Iadd3I",
        "Iadd3C",
        "ImadR",
        "ImadI",
        "ImadC",
        "ImadRc",
        "Imad32i",
        "ImulR",
        "ImulI",
        "ImulC",
        "Imul32i",
        "IscaddR",
        "IscaddI",
        "IscaddC",
        "Iscadd32i",
        "LeaR",
        "LeaI",
        "LeaC",
        "LeaHiR",
        "LeaHiC",
        "XmadR",
        "XmadI",
        "XmadC",
        "XmadRc",
        "LopR",
        "LopI",
        "LopC",
        "Lop32i",
        "Lop3R",
        "Lop3I",
        "Lop3C",
        "BfeR",
        "BfeI",
        "BfeC",
        "BfiR",
        "BfiI",
        "BfiC",
        "BfiRc",
        "FloR",
        "FloI",
        "FloC",
        "PopcR",
        "PopcI",
        "PopcC",
        "ShlR",
        "ShlI",
        "ShlC",
        "ShrR",
        "ShrI",
        "ShrC",
        "ShfLR",
        "ShfRR",
        "ShfLI",
        "ShfRI",
        "Pset",
        "Psetp",
        "Cset",
        "Csetp",
        "P2rR",
        "P2rI",
        "P2rC",
        "R2pR",
        "R2pI",
        "R2pC",
        "IcmpR",
        "IcmpI",
        "IcmpC",
        "IcmpRc",
        "IsetR",
        "IsetI",
        "IsetC",
        "IsetpR",
        "IsetpI",
        "IsetpC",
        "ImnmxR",
        "ImnmxI",
        "ImnmxC",
        "FaddR",
        "FaddI",
        "FaddC",
        "Fadd32i",
        "FmulR",
        "FmulI",
        "FmulC",
        "Fmul32i",
        "FfmaR",
        "FfmaI",
        "FfmaC",
        "FfmaRc",
        "Ffma32i",
        "FmnmxR",
        "FmnmxI",
        "FmnmxC",
        "FcmpR",
        "FcmpI",
        "FcmpC",
        "FcmpRc",
        "FsetR",
        "FsetI",
        "FsetC",
        "FsetpR",
        "FsetpI",
        "FsetpC",
        "I2iR",
        "I2iI",
        "I2iC",
        "DaddR",
        "DaddI",
        "DaddC",
        "DmulR",
        "DmulI",
        "DmulC",
        "DfmaR",
        "DfmaI",
        "DfmaC",
        "DfmaRc",
        "DmnmxR",
        "DmnmxI",
        "DmnmxC",
        "DsetR",
        "DsetI",
        "DsetC",
        "DsetpR",
        "DsetpI",
        "DsetpC",
    ];
    for form in required_forms {
        assert!(forms.contains(form), "missing instruction form {form}");
        for predicate in [0, 7] {
            for inverted in [false, true] {
                assert!(
                    guards.contains(&(form.to_owned(), predicate, inverted)),
                    "missing guard {form} P{predicate} inverse={inverted}"
                );
            }
        }
    }
    for form in [
        "Hadd2R", "Hadd2I", "Hadd2C", "Hadd232i", "Hmul2R", "Hmul2I", "Hmul2C", "Hmul232i",
        "Hfma2R", "Hfma2I", "Hfma2C", "Hfma2Rc", "Hfma232i",
    ] {
        for value in ["F16", "F32", "H0H0", "H1H1"] {
            assert!(
                half_fields.contains(&(
                    form.to_owned(),
                    "ASwizzle".to_owned(),
                    json!(value).to_string()
                )),
                "missing half input {form} {value}"
            );
        }
        if !form.ends_with("32i") {
            for value in ["F16", "F32", "MrgH0", "MrgH1"] {
                assert!(
                    half_fields.contains(&(
                        form.to_owned(),
                        "OFmt".to_owned(),
                        json!(value).to_string()
                    )),
                    "missing half output {form} {value}"
                );
            }
        }
    }
    for form in [
        "Hset2R", "Hset2I", "Hset2C", "Hsetp2R", "Hsetp2I", "Hsetp2C",
    ] {
        let field = if form.starts_with("Hset2") {
            "Cmp"
        } else if form.ends_with("R") {
            "FComp2"
        } else {
            "FComp"
        };
        for condition in [
            "F", "Lt", "Eq", "Le", "Gt", "Ne", "Ge", "Num", "Nan", "Ltu", "Equ", "Leu", "Gtu",
            "Neu", "Geu", "T",
        ] {
            assert!(
                half_fields.contains(&(
                    form.to_owned(),
                    field.to_owned(),
                    json!(condition).to_string()
                )),
                "missing half condition {form} {condition}"
            );
        }
    }
    for operation in [
        "Ex2", "Lg2", "Rcp", "Rsq", "Rcp64h", "Rsq64h", "Sqrt", "9", "10", "11", "12", "13", "14",
        "15",
    ] {
        assert!(
            mufu_operations.contains(operation),
            "missing MUFU operation {operation}"
        );
    }
    for form in ["RroR", "RroI", "RroC"] {
        for mode in [false, true] {
            assert!(
                range_modes.contains(&(form.to_owned(), mode)),
                "missing RRO mode {form} {mode}"
            );
        }
    }
    for form in ["F2fR", "F2fI", "F2fC"] {
        for (source, destination) in [("F16", "F64"), ("F64", "F16")] {
            assert!(invalid_float_pairs.contains(&(
                form.to_owned(),
                source.to_owned(),
                destination.to_owned()
            )));
        }
    }
    for form in ["I2iR", "I2iI", "I2iC"] {
        for source in ["U8", "U16", "U32", "3", "S8", "S16", "S32", "7"] {
            for destination in ["U8", "U16", "U32", "3", "S8", "S16", "S32", "7"] {
                for byte in ["B0", "B1", "B2", "B3"] {
                    for saturate in [false, true] {
                        assert!(
                            integer_conversions.contains(&(
                                form.to_owned(),
                                source.to_owned(),
                                destination.to_owned(),
                                byte.to_owned(),
                                saturate
                            )),
                            "missing I2I format {form} {source}/{destination} {byte} sat{saturate}"
                        );
                    }
                }
            }
        }
    }
    for form in [
        "DaddR", "DaddI", "DaddC", "DmulR", "DmulI", "DmulC", "DfmaR", "DfmaI", "DfmaC", "DfmaRc",
        "DmnmxR", "DmnmxI", "DmnmxC",
    ] {
        let mut booleans = vec!["WriteCC", "NegA"];
        if form.starts_with("Dadd") || form.starts_with("Dmnmx") {
            booleans.extend(["AbsA", "AbsB", "NegB"]);
        }
        if form.starts_with("Dfma") {
            booleans.push("NegC");
        }
        if form.starts_with("Dmnmx") {
            booleans.push("SrcPredInv");
        }
        for name in booleans {
            for value in ["false", "true"] {
                assert!(
                    double_fields.contains(&(form.to_owned(), name.to_owned(), value.to_owned())),
                    "missing double field {form} {name}={value}"
                );
            }
        }
        for rounding in if form.starts_with("Dmnmx") {
            &[][..]
        } else {
            &["Rn", "Rm", "Rp", "Rz"][..]
        } {
            assert!(
                double_fields.contains(&(
                    form.to_owned(),
                    "RoundMode".to_owned(),
                    json!(rounding).to_string()
                )),
                "missing double rounding field {form} {rounding}"
            );
        }
    }
    for form in [
        "FcmpR", "FcmpI", "FcmpC", "FcmpRc", "FsetR", "FsetI", "FsetC", "FsetpR", "FsetpI",
        "FsetpC", "DsetR", "DsetI", "DsetC", "DsetpR", "DsetpI", "DsetpC",
    ] {
        for condition in [
            "F", "Lt", "Eq", "Le", "Gt", "Ne", "Ge", "Num", "Nan", "Ltu", "Equ", "Leu", "Gtu",
            "Neu", "Geu", "T",
        ] {
            assert!(
                float_comparison_fields.contains(&(
                    form.to_owned(),
                    "FComp".to_owned(),
                    json!(condition).to_string()
                )),
                "missing FP comparison condition {form} {condition}"
            );
        }
        let mut booleans = if form.starts_with("F") {
            vec!["Ftz"]
        } else {
            Vec::new()
        };
        if form.starts_with("Fset") || form.starts_with("Dset") {
            booleans.extend(["AbsA", "AbsB", "NegA", "NegB", "SrcPredInv"]);
            if !form.starts_with("Dsetp") {
                booleans.push("WriteCC");
            }
            if !form.contains("setp") {
                booleans.push("BVal");
            }
            for mode in ["And", "Or", "Xor", "3"] {
                assert!(
                    float_comparison_fields.contains(&(
                        form.to_owned(),
                        "Bop".to_owned(),
                        json!(mode).to_string()
                    )),
                    "missing FP comparison Boolean mode {form} {mode}"
                );
            }
        }
        for name in booleans {
            for value in ["false", "true"] {
                assert!(
                    float_comparison_fields.contains(&(
                        form.to_owned(),
                        name.to_owned(),
                        value.to_owned()
                    )),
                    "missing FP comparison field {form} {name}={value}"
                );
            }
        }
    }
    for form in [
        "FaddR", "FaddI", "FaddC", "Fadd32i", "FmulR", "FmulI", "FmulC", "Fmul32i", "FfmaR",
        "FfmaI", "FfmaC", "FfmaRc", "Ffma32i", "FmnmxR", "FmnmxI", "FmnmxC",
    ] {
        let wide = form.ends_with("32i");
        let mut booleans = vec!["WriteCC"];
        if form.starts_with("Fadd") || form.starts_with("Fmnmx") {
            booleans.extend(["AbsA", "AbsB", "NegA", "NegB", "Ftz"]);
        }
        if form.starts_with("Ffma") {
            booleans.extend(["NegA", "NegC"]);
        }
        if form.starts_with("Fmul") && !wide {
            booleans.push("NegA");
        }
        if !form.starts_with("Fmnmx") && form != "Fadd32i" {
            booleans.push("Sat");
        }
        if form.starts_with("Fmnmx") {
            booleans.push("SrcPredInv");
        }
        for name in booleans {
            for value in ["false", "true"] {
                assert!(
                    float_fields.contains(&(form.to_owned(), name.to_owned(), value.to_owned())),
                    "missing FP field {form} {name}={value}"
                );
            }
        }
        let mut enums: Vec<(&str, &[&str])> = Vec::new();
        if !wide && !form.starts_with("Fmnmx") {
            enums.push(("RoundMode", &["Rn", "Rm", "Rp", "Rz"]));
        }
        if form.starts_with("Fmul") || form.starts_with("Ffma") {
            enums.push(("Fmz", &["0", "Ftz", "Fmz", "3"]));
        }
        if form.starts_with("Fmul") && !wide {
            enums.push((
                "Scale",
                &["NoScale", "D2", "D4", "D8", "M8", "M4", "M2", "7"],
            ));
        }
        for (name, values) in enums {
            for value in values {
                assert!(
                    float_fields.contains(&(
                        form.to_owned(),
                        name.to_owned(),
                        json!(value).to_string()
                    )),
                    "missing FP field {form} {name}={value}"
                );
            }
        }
    }
    for form in ["Vmad", "Vmnmx", "Vsetp"] {
        for field in ["ASelect", "BSelect"] {
            for selection in [
                "U8B0", "U8B1", "U8B2", "U8B3", "U16H0", "U16H1", "U32", "S8B0", "S8B1", "S8B2",
                "S8B3", "S16H0", "S16H1", "S32",
            ] {
                assert!(
                    video_fields.contains(&(
                        form.to_owned(),
                        field.to_owned(),
                        json!(selection).to_string()
                    )),
                    "missing video selection {form} {field}={selection}"
                );
            }
        }
        let fields = if form == "Vsetp" {
            &["BVideo"][..]
        } else if form == "Vmad" {
            &["BVideo", "Sat", "WriteCC"][..]
        } else {
            &["BVideo", "Sat", "WriteCC", "DFormat", "Mn"][..]
        };
        for field in fields {
            for value in [false, true] {
                assert!(
                    video_fields.contains(&(
                        form.to_owned(),
                        (*field).to_owned(),
                        json!(value).to_string()
                    )),
                    "missing video field {form} {field}={value}"
                );
            }
        }
    }
    for (form, field, values) in [
        ("Vmad", "AvgMode", &["NoNeg", "NegB", "NegA", "PlusOne"][..]),
        ("Vmad", "VideoScale", &["0", "Shr7", "Shr15", "3"][..]),
        (
            "Vmnmx",
            "VideoOp",
            &[
                "Mrg16h", "Mrg16l", "Mrg8b0", "Mrg8b2", "Acc", "Min", "Max", "7",
            ][..],
        ),
        (
            "Vsetp",
            "VComp",
            &["F", "Lt", "Eq", "Le", "Gt", "Ne", "Ge", "T"][..],
        ),
        ("Vsetp", "BoolOp", &["And", "Or", "Xor", "3"][..]),
    ] {
        for value in values {
            assert!(
                video_fields.contains(&(
                    form.to_owned(),
                    field.to_owned(),
                    json!(value).to_string()
                )),
                "missing video field {form} {field}={value}"
            );
        }
    }
    for form in ["IaddR", "IaddI", "IaddC", "Iadd32i"] {
        for mode in ["NoNeg", "NegA", "NegB", "PlusOne"] {
            for write_cc in [false, true] {
                for extended in [false, true] {
                    assert!(
                        additions.contains(&(form.to_owned(), mode.to_owned(), write_cc, extended)),
                        "missing add mode {form} {mode} CC={write_cc} X={extended}"
                    );
                }
            }
        }
    }
    for form in ["Lop3R", "Lop3I", "Lop3C"] {
        for table in 0..=255 {
            assert!(
                truth_tables.contains(&(form.to_owned(), table)),
                "missing {form} Boolean table {table:02x}"
            );
        }
    }
    for form in ["Cset", "Csetp"] {
        for condition in [
            "F", "Lt", "Eq", "Le", "Gt", "Ne", "Ge", "Num", "Nan", "Ltu", "Equ", "Leu", "Gtu",
            "Neu", "Geu", "T", "Off", "Lo", "Sff", "Ls", "Hi", "Sft", "Hs", "Oft", "CsmTa",
            "CsmTr", "CsmMx", "FcsmTa", "FcsmTr", "FcsmMx", "Rle", "Rgt",
        ] {
            assert!(
                conditions.contains(&(form.to_owned(), condition.to_owned())),
                "missing condition {form} {condition}"
            );
        }
    }
    for form in ["Pset", "Psetp"] {
        for a in ["And", "Or", "Xor", "3"] {
            for b in ["And", "Or", "Xor", "3"] {
                assert!(
                    predicate_modes.contains(&(form.to_owned(), a.to_owned(), b.to_owned())),
                    "missing predicate logic {form} {a}/{b}"
                );
            }
        }
    }
    for form in ["P2rR", "P2rI", "P2rC", "R2pR", "R2pI", "R2pC"] {
        for byte in ["B0", "B1", "B2", "B3"] {
            for flags in [false, true] {
                assert!(
                    transfers.contains(&(form.to_owned(), byte.to_owned(), flags)),
                    "missing transfer {form} {byte} flags={flags}"
                );
            }
        }
    }
    for form in [
        "IcmpR", "IcmpI", "IcmpC", "IcmpRc", "IsetR", "IsetI", "IsetC", "IsetpR", "IsetpI",
        "IsetpC",
    ] {
        for condition in ["F", "Lt", "Eq", "Le", "Gt", "Ne", "Ge", "T"] {
            for signed in [false, true] {
                for extended in if form.starts_with("Icmp") {
                    &[false][..]
                } else {
                    &[false, true][..]
                } {
                    assert!(
                        comparisons.contains(&(
                            form.to_owned(),
                            condition.to_owned(),
                            signed,
                            *extended
                        )),
                        "missing comparison {form} {condition} signed={signed} X={extended}"
                    );
                }
            }
        }
    }
    println!("Compared {cases} original scalar emission cases");
}

fn compare_results(native: &InstructionBody, original: &[Json], id: &str) {
    let operations: Vec<_> = original.iter().map(recorded::operation).collect();
    let original = InstructionBody {
        address: native.address,
        guard: native.guard,
        operations,
        warnings: Vec::new(),
    };
    for values in [
        [0xf0f0_f0f0, 0xcccc_cccc, 0xaaaa_aaaa],
        [0, 0, 0],
        [u32::MAX; 3],
        [0x1357_9bdf, 0xdead_beef, 0x0246_8ace],
    ] {
        let mut captured_cb = BTreeMap::new();
        for operation in &original.operations {
            for source in &operation.sources {
                if let Value::ConstantBuffer { slot, word } = source {
                    captured_cb.insert((*slot, *word), values[1]);
                }
            }
        }
        for flags in 0..16 {
            let mut state = [0; 266];
            state[1..4].copy_from_slice(&values);
            for (index, predicate) in state[255..262].iter_mut().enumerate() {
                *predicate = if flags & (1 << (index % 4)) != 0 {
                    u32::MAX
                } else {
                    0
                };
            }
            for (index, flag) in state[262..].iter_mut().enumerate() {
                *flag = if flags & (1 << index) != 0 {
                    u32::MAX
                } else {
                    0
                };
            }
            let mut expected = state;
            scalar::evaluate(&original, &mut expected, |slot, word| {
                *captured_cb
                    .get(&(slot, u32::from(word)))
                    .expect("recorded CB input must be captured")
            });
            scalar::evaluate(native, &mut state, |slot, word| {
                *captured_cb
                    .get(&(slot, u32::from(word)))
                    .expect("native CB input must be captured")
            });
            assert_eq!(state, expected, "{id} flags={flags} inputs={values:x?}");
        }
    }
}
