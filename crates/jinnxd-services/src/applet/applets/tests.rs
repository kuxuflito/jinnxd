//! Applet payloads compared with `tests/fixtures/applet-payloads.jsonl`,
//! recorded from a reference implementation.
use super::{cabinet, common::enum_name, controller, controller::SupportArg, error, web};
use crate::applet::provider::WebExit;
use serde_json::Value;

const FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/applet-payloads.jsonl"
));

fn cases(kind: &str) -> Vec<Value> {
    let cases: Vec<Value> = FIXTURE
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|case| case["kind"] == kind)
        .collect();
    assert!(!cases.is_empty(), "no {kind} cases");
    cases
}
fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
/// The recorded output: full length, hex with trailing zeros trimmed.
fn assert_output(actual: &[u8], expected: &Value) {
    assert_eq!(actual.len() as u64, expected["length"].as_u64().unwrap());
    let mut trimmed = actual;
    while let [rest @ .., 0] = trimmed {
        trimmed = rest;
    }
    assert_eq!(trimmed, hex(expected["hex"].as_str().unwrap()));
}
fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

#[test]
fn struct_sizes_match_the_recording() {
    let sizes = &cases("sizes")[0];
    for (name, size) in [
        ("controller_private", controller::PRIVATE_ARG_SIZE),
        ("controller_header", controller::HEADER_SIZE),
        ("controller_v7_marshal", controller::ARG_V7_SIZE),
        ("controller_pre7_marshal", controller::ARG_PRE7_SIZE),
        ("common_arguments", super::common::CommonArguments::SIZE),
        ("error_header", error::HEADER_SIZE),
        ("error_common", error::COMMON_ARG_SIZE),
        ("error_application", error::APPLICATION_ARG_SIZE),
        ("web_return", web::OLD_OUTPUT_SIZE),
        ("cabinet_start", cabinet::START_PARAM_SIZE),
        ("cabinet_return", cabinet::RETURN_VALUE_SIZE),
    ] {
        assert_eq!(sizes[name].as_u64().unwrap() as usize, size, "{name}");
    }
}

#[test]
fn controller_arguments_and_results_match_the_recording() {
    for case in cases("controller_result") {
        let output = controller::result_info(
            case["count"].as_i64().unwrap() as i8,
            case["selected"].as_u64().unwrap() as u32,
        );
        // The recording holds only the 12-byte result; the bytes after it
        // are zero.
        assert_eq!(output.len() as u64, case["length"].as_u64().unwrap());
        assert_eq!(output[..12], hex(text(&case["head"])));
        assert!(output[12..].iter().all(|&b| b == 0));
    }
    assert_output(&0u64.to_le_bytes(), &cases("controller_dummy")[0]["output"]);
    for case in cases("controller_private") {
        let data = hex(text(&case["data"]));
        let word = |offset: usize| u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
        assert_eq!(u64::from(word(0)), case["private_size"].as_u64().unwrap());
        assert_eq!(u64::from(word(4)), case["arg_size"].as_u64().unwrap());
        assert_eq!(
            enum_name(controller::MODES, i64::from(data[10])),
            text(&case["mode"])
        );
        assert_eq!(
            enum_name(controller::HOLD_TYPES, i64::from(word(16) as i32)),
            text(&case["hold"])
        );
        assert_eq!(
            controller::controller_types(word(12)),
            text(&case["styles"])
        );
    }
    for case in cases("controller_styles") {
        assert_eq!(
            controller::controller_types(case["value"].as_u64().unwrap() as u32),
            text(&case["text"])
        );
    }
    for case in cases("controller_arg") {
        let size = if case["version"] == 7 {
            controller::ARG_V7_SIZE
        } else {
            controller::ARG_PRE7_SIZE
        };
        let mut arg = hex(text(&case["data"]));
        arg.resize(size, 0);
        let parsed = SupportArg::read(size as u32, &arg).unwrap();
        assert_eq!(i64::from(parsed.min_players), case["min"].as_i64().unwrap());
        assert_eq!(i64::from(parsed.max_players), case["max"].as_i64().unwrap());
        assert_eq!(
            u64::from(parsed.take_over_connection),
            case["takeover"].as_u64().unwrap()
        );
        assert_eq!(
            u64::from(parsed.single_mode),
            case["single"].as_u64().unwrap()
        );
        assert_eq!(
            SupportArg::explain_text(size, &arg),
            case["explain"].as_bool().unwrap()
        );
        // A known size needs the whole argument; another size is rejected.
        assert!(SupportArg::read(size as u32, &arg[..size - 1]).is_err());
        assert!(SupportArg::read(7, &arg).is_err());
    }
}

#[test]
fn error_texts_and_codes_match_the_recording() {
    for case in cases("error_result_code") {
        let (module, description) =
            error::hex_to_result_code(case["code"].as_u64().unwrap() as u32);
        assert_eq!(u64::from(module), case["module"].as_u64().unwrap());
        assert_eq!(
            u64::from(description),
            case["description"].as_u64().unwrap()
        );
        assert_eq!(format!("{module}-{description:04}"), text(&case["text"]));
    }
    for case in cases("error_clean_text") {
        assert_eq!(
            error::clean_text(text(&case["input"])),
            text(&case["output"])
        );
    }
    for case in cases("error_type") {
        assert_eq!(
            enum_name(error::ERROR_TYPES, case["value"].as_i64().unwrap()),
            text(&case["text"])
        );
    }
    for case in cases("error_application") {
        let message = hex(text(&case["raw_message"]));
        let details = hex(text(&case["raw_details"]));
        assert_eq!(error::ascii_until_nul(&message), text(&case["message"]));
        let details = error::ascii_until_nul(&details);
        assert_eq!(details, text(&case["details"]));
        assert_eq!(
            !details.trim().is_empty(),
            case["has_details"].as_bool().unwrap()
        );
    }
    for case in cases("error_decode") {
        let decoded = error::decode_unicode(&hex(text(&case["bytes"])));
        assert_eq!(decoded, text(&case["text"]));
        let lines: Vec<String> = case["lines"]
            .as_array()
            .unwrap()
            .iter()
            .map(|line| text(line).to_owned())
            .collect();
        assert_eq!(error::split_lines(&decoded), lines);
    }
}

#[test]
fn web_arguments_and_outputs_match_the_recording() {
    let case = &cases("web_arguments")[0];
    let (shim, arguments) = web::parse_arguments(&hex(text(&case["data"]))).unwrap();
    assert_eq!(u64::from(shim), case["shim"].as_u64().unwrap());
    let expected = case["arguments"].as_array().unwrap();
    assert_eq!(arguments.len(), expected.len());
    for (argument, expected) in arguments.iter().zip(expected) {
        assert_eq!(u64::from(argument.kind), expected["type"].as_u64().unwrap());
        assert_eq!(
            enum_name(web::TLV_TYPES, i64::from(argument.kind)),
            text(&expected["name"])
        );
        assert_eq!(
            web::value_text(argument).unwrap(),
            text(&expected["value"]["value"])
        );
    }
    for case in cases("web_value") {
        let argument = web::WebArgument {
            kind: case["type"].as_u64().unwrap() as u16,
            value: hex(text(&case["value"])),
        };
        assert_eq!(
            web::value_text(&argument).is_err(),
            case["result"].get("error").is_some()
        );
    }
    for case in cases("web_parse_error") {
        assert!(web::parse_arguments(&hex(text(&case["data"]))).is_err());
    }
    for case in cases("web_output") {
        let output = web::output(
            case["shim"].as_u64().unwrap() as u32,
            case["version"].as_u64().unwrap() as u32,
            &<WebExit as crate::applet::provider::Cancellable>::cancelled(),
        );
        assert_output(&output, &case["output"]);
    }
    for case in cases("web_tlv_type") {
        assert_eq!(
            enum_name(web::TLV_TYPES, case["value"].as_i64().unwrap()),
            text(&case["text"])
        );
    }
}

#[test]
fn cabinet_return_values_match_the_recording() {
    for case in cases("cabinet") {
        let start = hex(text(&case["start"]));
        let result = &case["result"];
        let register_info = match case["type"].as_u64().unwrap() {
            0 => cabinet::nickname_register_info(&start, text(&case["name"])),
            1 | 3 => Ok([0; 0x100]),
            _ => Ok(cabinet::start_register_info(&start)),
        };
        match result.get("value") {
            Some(output) => assert_output(&cabinet::return_value(&register_info.unwrap()), output),
            None => assert!(register_info.is_err()),
        }
    }
}
