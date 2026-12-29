# Independent NGC dictionary sources

The assets under `assets/ngc/` supply an independently licensed prohibited-term
policy. They contain no copied installed console dictionary. Their membership
and substitutions differ from Nintendo's data.

## Shutterstock word lists

[List of Dirty, Naughty, Obscene, and Otherwise Bad Words](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/tree/5faf2ba42d7b1c0977169ec3611df25a3c08eb13)
by Shutterstock, Inc., revision
`5faf2ba42d7b1c0977169ec3611df25a3c08eb13`.

© 2012–2020 Shutterstock, Inc.

The source lists and their adaptations are licensed under Creative Commons
Attribution 4.0 International; the full terms are in
[CC-BY-4.0.txt](CC-BY-4.0.txt). No additional project license restrictions apply
to these assets or their adaptations. Source authors do not endorse jinnxd.

Used files: `ja`, `en`, `fr`, `fr-CA-u-sd-caqc`, `es`, `de`, `it`, `nl`, `ko`,
`zh`, `pt` and `ru`. Changes: trim and single-scalar lowercase terms, remove
duplicates, combine French sources for Canada, alias base-language corpora to
the documented regions, derive Chinese script renderings, assign boundaries,
select two common entries and combine equal entries' region masks. No source
term is intentionally removed. The selection and adaptations contributed by
jinnxd are also offered under CC BY 4.0.

## OpenCC conversion data

[OpenCC](https://github.com/BYVoid/OpenCC/tree/556ed22496d650bd0b13b6c163be9814637970ae)
by BYVoid and contributors, version 1.1.9, revision
`556ed22496d650bd0b13b6c163be9814637970ae`, under
[Apache License 2.0](Apache-2.0.txt).

Chinese term renderings derive from `STCharacters.txt`, `STPhrases.txt`,
`TSCharacters.txt` and `TSPhrases.txt`. Generation uses a longest-phrase then
character lookup with the first listed replacement. Only resulting spellings
are embedded; OpenCC code and dictionaries are not bundled at runtime. These
derived spellings are modified combinations with the CC BY corpus and retain
both sources' attribution and applicable terms. No separate upstream NOTICE
file exists at this revision.

## Unicode data

Unicode 16.0.0 [confusables.txt](https://www.unicode.org/Public/security/16.0.0/confusables.txt),
[UnicodeData.txt](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt) and
[SpecialCasing.txt](https://www.unicode.org/Public/16.0.0/ucd/SpecialCasing.txt).

© 2024 Unicode, Inc. Unicode's redistribution terms are included in
[Unicode-3.0.txt](Unicode-3.0.txt).

Changes: retain only nonidentity mappings from one BMP Greek or Cyrillic
letter, unchanged by single-scalar lowercase mapping, to one ASCII letter
after that mapping. Case and character data also guide corpus generation.
This is a subset selected for the independent NGC policy, not the full Unicode
security skeleton. Unicode names, categories and case mappings remain pinned
to version 16.0.0.

Every fetched source, its URL and checksum are recorded in
`assets/ngc/sources.json`; generation is documented in `assets/ngc/README.md`.
