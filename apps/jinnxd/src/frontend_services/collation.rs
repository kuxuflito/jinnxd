//! Text comparison as the user's culture compares it, ignoring case: the
//! library's name order and its search.
use icu_collator::{
    Collator, CollatorBorrowed, CollatorPreferences,
    options::{CollatorOptions, Strength},
};
use icu_locale_core::Locale;
use jinnxd_catalog::{LocaleCategory, user_locale};
use std::cmp::Ordering;
use unicode_segmentation::UnicodeSegmentation;

/// The collation of the user's locale at secondary strength: case is
/// ignored, accents count. A locale without its own collation, or none,
/// uses the root collation.
pub(super) struct Collation(CollatorBorrowed<'static>);
impl Collation {
    pub(super) fn for_user() -> Self {
        Self::new(&locale(&user_locale(LocaleCategory::Collation)))
    }
    fn new(locale: &Locale) -> Self {
        let mut options = CollatorOptions::default();
        options.strength = Some(Strength::Secondary);
        let collator = Collator::try_new(CollatorPreferences::from(locale), options)
            .or_else(|_| Collator::try_new(CollatorPreferences::default(), options))
            .expect("the compiled collation data holds the root collation");
        Self(collator)
    }
    pub(super) fn compare(&self, a: &str, b: &str) -> Ordering {
        self.0.compare(a, b)
    }
    /// Whether a run of `text`'s graphemes as long as `part` collates equal to
    /// it. An empty `part` is in every text.
    pub(super) fn contains(&self, text: &str, part: &str) -> bool {
        let length = part.graphemes(true).count();
        if length == 0 {
            return true;
        }
        let bounds: Vec<usize> = text
            .grapheme_indices(true)
            .map(|(index, _)| index)
            .chain([text.len()])
            .collect();
        bounds
            .windows(length + 1)
            .any(|run| self.compare(&text[run[0]..run[length]], part) == Ordering::Equal)
    }
}

/// The ICU locale of a POSIX (`de_DE.UTF-8@euro`) or Windows (`de-DE`)
/// locale name; `C`, `POSIX`, an empty or an unknown name is the root.
fn locale(name: &str) -> Locale {
    let tag = name
        .split(['.', '@'])
        .next()
        .unwrap_or("")
        .replace('_', "-");
    if tag == "C" || tag == "POSIX" {
        return Locale::UNKNOWN;
    }
    tag.parse().unwrap_or(Locale::UNKNOWN)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_collate_by_base_letter_and_accent_without_case() {
        let collation = Collation::new(&locale("en_US.UTF-8"));
        let mut names = ["Zelda", "Écrit", "ecrit", "Apple", "apple"];
        names.sort_by(|a, b| collation.compare(a, b));
        assert_eq!(names, ["Apple", "apple", "ecrit", "Écrit", "Zelda"]);
        assert_eq!(collation.compare("ABC", "abc"), Ordering::Equal);
        assert!(collation.contains("The Legend of ZELDA", "zelda"));
        assert!(!collation.contains("Écrit", "ecr"), "accents count");
        assert!(collation.contains("anything", ""));
        let swedish = Collation::new(&locale("sv_SE"));
        assert_eq!(swedish.compare("Æther", "Zelda"), Ordering::Greater);
    }
}
