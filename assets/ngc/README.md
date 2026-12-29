# NGC dictionary revision 1

This is an independent prohibited-term policy for the existing sixteen-region
NGC check and mask commands. It differs from Nintendo's membership, regional
vocabularies and similar-form substitutions. The source corpus was assembled
for autocomplete suggestions and includes culturally sensitive terms, sexual
terms and ordinary words that can have offensive meanings. It is not a general
judgment about acceptable speech.

`terms.tsv` has three tab-separated fields: a hexadecimal region mask or
`common`, a boundary class, and a literal UTF-8 term. Equal regional terms with
the same boundary class share one row with combined region bits. Common entries
remain separate. There are no regular expressions or header lines.

`substring` supplies both the original literal term and its form with the
engine's literal separators removed. For `both`, remove those separators to
make its boundary candidate, and wrap both the original and compact forms in
literal `\b` markers at both ends for the boundary-pattern trie. Keep equal
patterns only once. Check sees original phrases; mask examines compact
candidates. Keep common independent from the region union.
The current policy does not assign one-sided boundaries, although installed
resources and the engine still support them.

`similar.tsv` contains one Unicode source scalar and its ASCII replacement,
separated by a tab. These 36 directional mappings apply once when the similar
flag is requested. They are a conservative subset of Unicode 16 confusables,
not a complete confusable skeleton or a transliteration scheme. NFKC remains
the separate existing option. Terms use single-scalar lowercase mapping; no
accent removal, stemming or inferred suffix expansion is performed.

| Region bit | Language | Source and policy | Terms |
| --- | --- | --- | --- |
| 0 | Japanese | `ja`, substring for Han/kana/Hangul terms | 180 |
| 1 | English, US | `en`, both boundaries | 403 |
| 2 | French, Canada | `fr` plus `fr-CA-u-sd-caqc`, both boundaries | 98 |
| 3 | Spanish, Latin America | `es`, both boundaries | 68 |
| 4 | English, UK/Australia | Same English corpus | 403 |
| 5 | French, France | `fr`, both boundaries | 91 |
| 6 | German | `de`, both boundaries | 66 |
| 7 | Italian | `it`, both boundaries | 168 |
| 8 | Spanish, Spain | Same Spanish corpus | 68 |
| 9 | Dutch | `nl`, both boundaries | 190 |
| 10 | Korean | `ko`, substring for Han/kana/Hangul terms | 72 |
| 11 | Simplified Chinese | Original `zh` plus simplified renderings | 329 |
| 12 | Portuguese, Portugal | `pt`, both boundaries | 76 |
| 13 | Russian | `ru`, both boundaries | 151 |
| 14 | Portuguese, Brazil | Same Portuguese corpus | 76 |
| 15 | Traditional Chinese | Original `zh` plus traditional renderings | 485 |

Chinese Han/kana/Hangul terms use substring matching. Other Japanese, Korean
and Chinese entries use both boundaries. Regional aliases do not imply equal
vocabularies. Script renderings do not supply regional Chinese slang or every
ambiguous spelling. Source renderings are retained in both Chinese regions.

Common consists of `clusterfuck` and `motherfucker`, explicitly selected long
obscene English compounds with both boundaries. They apply across masking
regions. The engine's existing common/system-region behavior for check remains
distinct from mask; the corpus does not redefine it.

The 1,941 term rows include two common entries. All sixteen regions have real
terms. Counts describe this revision and are not a regression gate or evidence
of equivalent console coverage.

## Sources and reproduction

Attribution, licenses, changes and source revisions are recorded in
[the dictionary notice](../../third-party/ngc-dictionary/README.md).
`sources.json` records exact download URLs and SHA-256 values for tracing and
input verification. Download each URL into a source directory at its JSON key
path, then run from the repository root:

```sh
python3 tools/ngc/generate.py SOURCE_DIRECTORY assets/ngc --report target/ngc-report.json
```

Generation uses the Python standard library. It verifies the pinned inputs,
combines the language corpora, lowercases and deduplicates terms, classifies
boundaries, combines region masks and derives substitutions. Chinese conversion
takes the longest matching OpenCC phrase, otherwise its character mapping,
and chooses the first listed replacement. This limited conversion recipe does
not implement OpenCC's complete segmentation algorithm. The report lists every
changed Chinese rendering for review. Generated assets have no runtime download
or conversion dependency.

The content revision is 1, independent of firmware and Nintendo dictionary
version numbers. Installed dictionary versions retain their own values. No
minimum-version compatibility or exact console membership is claimed.
