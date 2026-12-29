# NGC compatibility symbols

The supplementary-symbol ranges in
`crates/jinnxd-services/src/application/ngc/text.rs` derive from
[UnicodeData.txt for Unicode 16.0.0](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt).
The source SHA-256 is
`ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f`.
Unicode's copyright and redistribution terms are in [LICENSE.txt](LICENSE.txt).

Select records with general category `So` (Other_Symbol) and decomposition tag
`<compat>`, `<circle>` or `<square>`. The source contains 878 such characters.
The 756 BMP characters already classify as nonseparators through NGC's general
category check. The remaining 122 supplementary characters form the seven
ranges in the explicit override. These ranges keep compatibility symbols
within words when classifying canonical text.

The fields and tags follow
[Unicode 16 UAX #44](https://www.unicode.org/reports/tr44/tr44-34.html).
The following recipe derives the ranges from a local copy of UnicodeData.txt:

```python
from pathlib import Path

points = []
for line in Path("UnicodeData.txt").read_text().splitlines():
    fields = line.split(";")
    code = int(fields[0], 16)
    tag = fields[5].split(" ", 1)[0]
    if code > 0xffff and fields[2] == "So" and tag in {
        "<compat>", "<circle>", "<square>"
    }:
        points.append(code)

ranges = []
for code in sorted(points):
    if ranges and ranges[-1][1] + 1 == code:
        ranges[-1][1] = code
    else:
        ranges.append([code, code])
for start, end in ranges:
    print(f"0x{start:x}..=0x{end:x}")
```

The generated definition is pinned to Unicode 16.0.0. Updating the source
version requires checking the resulting character set against the guest
boundary contract; host Unicode updates do not select a different version.
