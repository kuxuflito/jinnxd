use super::{dictionary::Dictionary, text};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const VERSION: u32 = 1;
const COMMON: usize = 16;
const TERMS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/ngc/terms.tsv"
));
const SIMILAR: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/ngc/similar.tsv"
));

pub(super) struct Bundled {
    regions: [[Dictionary; 3]; COMMON + 1],
    pub(super) similar: Dictionary,
    pub(super) substitutions: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl Bundled {
    pub(super) fn new() -> Self {
        let mut patterns: [[BTreeSet<Vec<u8>>; 3]; COMMON + 1] =
            std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new()));
        for line in TERMS.lines() {
            let mut fields = line.split('\t');
            let regions = fields.next().expect("bundled term has a region mask");
            let boundary = fields.next().expect("bundled term has a boundary class");
            let term = fields.next().expect("bundled term has text");
            let mut terminated = term.as_bytes().to_vec();
            terminated.push(0);
            let (mut compact, _) = text::strip(&terminated, text::SeparatorMode::Literal);
            compact.pop();
            let selected = if regions == "common" {
                1 << COMMON
            } else {
                u32::from_str_radix(regions, 16).expect("bundled region mask is hexadecimal")
            };
            for (region, [partial, complete, delimited]) in patterns.iter_mut().enumerate() {
                if selected & (1 << region) == 0 {
                    continue;
                }
                match boundary {
                    "substring" => {
                        partial.insert(term.as_bytes().to_vec());
                        partial.insert(compact.clone());
                    }
                    "both" => {
                        complete.insert(compact.clone());
                        for pattern in [term.as_bytes(), compact.as_slice()] {
                            let mut wrapped = b"\\b".to_vec();
                            wrapped.extend(pattern);
                            wrapped.extend(b"\\b");
                            delimited.insert(wrapped);
                        }
                    }
                    _ => unreachable!("bundled boundary class is known"),
                }
            }
        }
        let substitutions: BTreeMap<Vec<u8>, Vec<u8>> = SIMILAR
            .lines()
            .map(|line| {
                let (source, target) = line
                    .split_once('\t')
                    .expect("bundled substitution has two fields");
                (source.as_bytes().to_vec(), target.as_bytes().to_vec())
            })
            .collect();
        let similar = Dictionary::from_patterns(substitutions.keys().cloned().collect());
        Self {
            regions: patterns.map(|region| region.map(Dictionary::from_patterns)),
            similar,
            substitutions,
        }
    }

    pub(super) fn region(&self, region: i32) -> &[Dictionary; 3] {
        &self.regions[if region < 0 { COMMON } else { region as usize }]
    }
}
