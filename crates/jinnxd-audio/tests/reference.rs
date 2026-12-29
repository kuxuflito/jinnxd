use jinnxd_audio::{AdpcmContext, decode_adpcm, decode_pcm_float, decode_pcm16};
use serde_json::Value;

fn numbers(value: &Value) -> Vec<i16> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i16)
        .collect()
}

#[test]
fn decoded_samples_and_history_match_the_recording() {
    for line in include_str!("../../../tests/fixtures/audio-samples.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let request = &record["request"];
        let n = |key: &str| request[key].as_u64().unwrap() as usize;
        let input: Vec<u8> = request["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let initial = numbers(&request["context"]);
        let mut context = AdpcmContext {
            pred_scale: initial[0],
            history0: initial[1],
            history1: initial[2],
        };
        let mut output = vec![12345; n("capacity")];
        let range = n("start") + n("offset")..n("end");
        let result = match request["kind"].as_str().unwrap() {
            "adpcm" => decode_adpcm(
                &input,
                range,
                &numbers(&request["coefficients"]),
                &mut context,
                &mut output,
            ),
            "pcm16" => decode_pcm16(&input, range, n("channel"), n("channels"), &mut output),
            "float" => decode_pcm_float(&input, range, n("channel"), n("channels"), &mut output),
            _ => panic!("unknown fixture kind"),
        };
        assert_eq!(
            result.unwrap(),
            record["count"].as_u64().unwrap() as usize,
            "{} count",
            request["id"]
        );
        assert_eq!(
            output,
            numbers(&record["output"]),
            "{} samples",
            request["id"]
        );
        assert_eq!(
            [context.pred_scale, context.history0, context.history1].as_slice(),
            numbers(&record["context"]),
            "{} history",
            request["id"]
        );
    }
}
