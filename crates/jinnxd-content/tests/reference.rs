use jinnxd_content::{
    SegmentKind::{Data, Ro, Text},
    parse_nro, parse_nso,
};

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn decoded_images_match_the_recording() {
    let mut cases = 0;
    for line in include_str!("data/content.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let bytes = hex(fields[2]);
        let result = if fields[1] == "nro" {
            parse_nro(&bytes, 1024)
        } else {
            parse_nso(&bytes, 1024)
        };
        if fields[3] == "rejected" {
            assert!(result.is_err(), "{}", fields[0]);
            continue;
        }
        let image = result.unwrap();
        assert_eq!(image.program().len(), fields[4].parse::<usize>().unwrap());
        assert_eq!(
            image.bss_range(),
            fields[5].parse::<u32>().unwrap()..fields[6].parse::<u32>().unwrap()
        );
        assert_eq!(image.build_id().as_slice(), hex(fields[7]));
        assert_eq!(
            image.mod0_offset(),
            if fields[8] == "-" {
                None
            } else {
                Some(fields[8].parse().unwrap())
            }
        );
        let mut covered = vec![false; image.program().len()];
        for (i, kind) in [Text, Ro, Data].into_iter().enumerate() {
            let segment = image.segment(kind);
            assert_eq!(
                segment.memory_offset,
                fields[9 + i * 2].parse::<u32>().unwrap()
            );
            assert_eq!(
                segment.data,
                hex(fields[10 + i * 2]),
                "{} {kind:?}",
                fields[0]
            );
            let start = segment.memory_offset as usize;
            covered[start..start + segment.data.len()].fill(true);
        }
        let nonzero_gaps = image
            .program()
            .iter()
            .zip(covered)
            .filter(|&(byte, covered)| !covered && *byte != 0)
            .count();
        assert_eq!(nonzero_gaps, fields[15].parse::<usize>().unwrap());
        cases += 1;
    }
    assert!(
        cases > 0,
        "reference recording contains no successful decodes"
    );
}
