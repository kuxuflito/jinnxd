# Shared fonts

All six shared-font identities have embedded replacements for absent installed
titles. Installed fonts take precedence, and installed read failures propagate.

| Asset | Family | Measured mappings | Size |
| --- | --- | ---: | ---: |
| `standard.ttf` | Jinnxd Standard Regular | 8,128 | 2,100,816 bytes |
| `korean.ttf` | Jinnxd Korean Regular | 18,033 | 3,224,848 bytes |
| `chinese-simplified.ttf` | Jinnxd Chinese Simplified Regular | 28,776 | 4,525,628 bytes |
| `chinese-simplified-extended.ttf` | Jinnxd Chinese Simplified Extended Regular | 861 | 200,900 bytes |
| `chinese-traditional.ttf` | Jinnxd Chinese Traditional Regular | 14,945 | 3,809,468 bytes |
| `extended.ttf` | Jinnxd Extended Regular | 1,028 | 85,820 bytes |

The standard repertoire comes from `nintendo_udsg-r_std_003`, version 004, data
title `0100000000000811`. The Korean repertoire comes from
`nintendo_udsg-r_ko_003`, version 006, data title `0100000000000812`. The SC
repertoires come from `nintendo_udsg-r_org_zh-cn_003`, version 0.05, and
`nintendo_udsg-r_ext_zh-cn_003`, version 0.03, in title `0100000000000814`.
The TC repertoire comes from `nintendo_udjxh-db_zh-tw_003`, version 2.45, in title
`0100000000000813`; the extended repertoire comes from the measured version 2.4
font in title `0100000000000810`. All six assets are static TrueType with 1,024 units per em, an ascent of 901
and a descent of -123. Shapes and text spacing differ from the installed fonts.
Coverage does not establish identical shaping or text layout in every game.

The fonts are compiled into `jinnxd-services`, so the Linux and Windows binaries
contain them without a runtime asset directory or a download. Their licence and
source notices are in `third-party/shared-fonts/`, which package assembly includes
on both platforms.

## Reproduction

Use Python with fontTools 4.66.1. From the repository root:

```sh
python3 tools/fonts/generate.py --font standard --sources target/font-sources --fetch
python3 tools/fonts/generate.py --font korean --sources target/font-sources --fetch
python3 tools/fonts/generate.py --font chinese-simplified --sources target/font-sources --fetch
python3 tools/fonts/generate.py --font chinese-simplified-extended --sources target/font-sources --fetch
python3 tools/fonts/generate.py --font chinese-traditional --sources target/font-sources --fetch
python3 tools/fonts/extended.py --sources target/font-sources --fetch
```

`--fetch` downloads absent source fonts from pinned upstream revisions and checks
their SHA-256 digests. Without it, preparation uses the supplied source directory
and the existing UI Noto Sans asset. Generation does not read installed firmware.
The `*-codepoints.txt` files record measured character identifiers; they contain
no glyph outlines or executable font instructions.

The standard recipe subsets M PLUS 1p first, supplements missing characters with
Noto Sans JP at weight 400, and supplies six remaining characters from Noto Sans.
The Korean recipe takes Hangul from Nanum Gothic, supplements Hanja and other
characters from the full Korean Noto Sans CJK font, and fills remaining Latin and
symbols from Noto Sans, Noto Sans Math, Noto Sans Symbols 2 and M PLUS 1p. Korean
Noto retains default and Korean layout alternatives; other regional alternatives
are excluded. The 32 C0 controls use an empty glyph with advance 341.

The Chinese recipes take available glyphs from Droid Sans Fallback Full and
supplement them with full Noto Sans CJK SC at weight 400. Noto Sans Math supplies
the remaining main-font symbol. The extended font also uses Noto Sans, Noto Sans
Symbols 2 and M PLUS 1p. Noto CJK retains default and SC layout forms. The 39
private-use mappings have explicit aliases from Adobe's public GB1 mapping;
missing source glyphs fail preparation. Empty C0 controls have horizontal advance
341, vertical advance 1,024 and vertical bearing 1,024. Their cmap entries are
exactly the measured guest repertoire; layout closure glyphs are retained.

Traditional Chinese uses IBM Plex Sans TC with Noto TC and the existing symbol
sources. Explicit Unicode and source-scoped glyph-name aliases retain legacy
characters, including Array input-method symbols. Default and ZHT layout forms
remain. Tab and carriage return are empty, with horizontal advance 290,
vertical advance 1,024 and bearing zero. The TC-only stable glyph permutation
allows standard hmtx/vmtx tail compression without changing metrics, outlines
or shaping. Its metadata contains one complete OFL body and all source notices.

The [extended symbol recipe](EXTENDED.md) combines licensed Noto glyphs and
original artwork. Its 744 square aliases match measured fallback slots; all
278 meaningful private-use symbols have explicit recipes. Controls, controller
states, filled/outline variants and loading frames retain distinct forms.

Generation removes hinting, normalizes the em size, preserves shaping and
vertical layout, supplies vertical metrics where needed and names each derived
family separately. Source records retain copyright and trademark notices and
generate the packaged `Source-Metadata-NOTICE.txt`. All source licence files
remain in the package. Preparation checks the repertoire, static TrueType tables
and allocation. No installed outlines or runtime generation are required.

The standard, TC and SC extended recipe caps are 2,105,344, 3,813,376 and 204,800
bytes. The SC main cap is 7,767,312 bytes; together its two caps retain the
measured title budget of 7,972,112 bytes. Korean and extended-symbol caps are
3,672,868 and 180,236 bytes. Taking the larger of each cap and measured installed
payload independently, plus six headers, uses 17,824,872 bytes of the 17 MiB
block, leaving 920 bytes. The largest mixture of current assets and measured
installed files leaves 13,256 bytes; all six embedded assets leave 3,878,264.
This does not assume atomic selection of files sharing a title. Other firmware
revisions can contain different payload sizes.
