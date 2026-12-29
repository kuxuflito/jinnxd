#!/usr/bin/env python3
"""Prepare embedded shared fonts from pinned, licensed TrueType sources."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import tempfile
import urllib.request

from fontTools import subset
from fontTools.fontBuilder import FontBuilder
from fontTools.merge import Merger
from fontTools.ttLib import TTFont
from fontTools.ttLib.reorderGlyphs import reorderGlyphs
from fontTools.ttLib.tables._g_l_y_f import Glyph
from fontTools.ttLib.scaleUpem import scale_upem
from fontTools.varLib.instancer import instantiateVariableFont

from sources import FONTS, SOURCES

ROOT = Path(__file__).resolve().parents[2]
EM = 1024
ASCENT = 901
DESCENT = -123
# Measured horizontal advance of Korean and Chinese extended empty C0 controls.
CONTROL_ADVANCE = 341
TIMESTAMP = 2082844800  # 1970-01-01 in the OpenType epoch.


def repertoire(kind: str) -> set[int]:
    points = set()
    path = Path(__file__).with_name(f"{kind}-codepoints.txt")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        for entry in line.split():
            bounds = entry.split("-")
            points.update(range(int(bounds[0], 16), int(bounds[-1], 16) + 1))
    return points


def aliases(kind: str, required: set[int]) -> tuple[dict[int, int], dict[str, dict[int, str]]]:
    filename = FONTS[kind].get("aliases")
    character_aliases = {}
    glyph_aliases = {}
    if filename is None:
        return character_aliases, glyph_aliases
    seen = set()
    for line in Path(__file__).with_name(filename).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        guest = int(fields[0], 16)
        if guest not in required or guest in seen:
            raise ValueError(f"invalid or duplicate alias: {guest:04X}")
        seen.add(guest)
        if len(fields) == 2:
            character_aliases[guest] = int(fields[1], 16)
        elif len(fields) == 3 and fields[1] in FONTS[kind]["sources"]:
            glyph_aliases.setdefault(fields[1], {})[guest] = fields[2]
        else:
            raise ValueError(f"invalid alias source: {line}")
    return character_aliases, glyph_aliases


def source_paths(names: tuple[str, ...], directory: Path, fetch: bool) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        url, digest, _, _, _ = SOURCES[name]
        path = directory / name if url else ROOT / name
        if not path.exists() and fetch and url:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(64 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"source checksum differs: {name}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source checksum differs: {name}")
        paths.append(path)
    return paths


def prepare(
    path: Path, remaining: set[int], character_aliases: dict[int, int],
    glyph_aliases: dict[int, str],
) -> TTFont:
    font = TTFont(path, recalcTimestamp=False)
    cmap = font.getBestCmap()
    mapped_aliases = {
        guest: cmap[source] for guest, source in character_aliases.items() if source in cmap
    }
    for guest, glyph in glyph_aliases.items():
        if glyph not in font.getGlyphOrder():
            raise ValueError(f"source glyph absent from {path.name}: {glyph}")
        mapped_aliases[guest] = glyph
    for table in font["cmap"].tables:
        if table.isUnicode():
            table.cmap.update(mapped_aliases)
    selected = remaining & font.getBestCmap().keys()
    remaining.difference_update(selected)
    options = subset.Options()
    options.hinting = False
    regional_language = {
        "NotoSansCJKkr-VF.ttf": "KOR",
        "NotoSansCJKsc-VF.ttf": "ZHS",
        "IBMPlexSansTC-Regular.ttf": "ZHT",
        "NotoSansTC-VF.ttf": "ZHT",
    }.get(path.name)
    if regional_language is not None:
        # CJK sources retain the selected region's and default layout forms.
        options.layout_scripts = sorted({
            f"{record.ScriptTag}.{language}"
            for tag in ("GSUB", "GPOS")
            for record in font[tag].table.ScriptList.ScriptRecord
            for language in ("dflt", regional_language)
        })
    selector = subset.Subsetter(options=options)
    selector.populate(unicodes=selected)
    selector.subset(font)
    if "fvar" in font:
        instantiateVariableFont(font, {"wght": 400}, inplace=True)
    scale_upem(font, EM)
    if "vmtx" not in font:
        # Every merged part needs vertical metrics to retain vertical layout tables.
        builder = FontBuilder(font=font)
        builder.setupVerticalMetrics({
            glyph: (EM, ASCENT - getattr(font["glyf"][glyph], "yMax", 0))
            for glyph in font.getGlyphOrder()
        })
        builder.setupVerticalHeader(ascent=EM // 2, descent=-EM // 2)
    return font


def write_source_notice() -> None:
    lines = ["Embedded shared-font source copyright and trademark notices.", ""]
    for name, (_, _, _, copyright, trademark) in SOURCES.items():
        lines.extend((name, copyright))
        if trademark:
            lines.append(trademark)
        lines.append("")
    path = ROOT / "third-party/shared-fonts/Source-Metadata-NOTICE.txt"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def name_font(font: TTFont, recipe: dict) -> None:
    notices = ROOT / "third-party/shared-fonts"
    inputs = [SOURCES[name] for name in recipe["sources"]]
    licence_files = {recipe["licence"]} if "licence" in recipe else {source[2] for source in inputs}
    licence = "\n\n".join((notices / name).read_text(encoding="utf-8") for name in sorted(licence_files))
    copyright_text = " ".join(dict.fromkeys(source[3] for source in inputs))
    family = recipe["family"]
    font["name"].names.clear()
    names = {
        0: copyright_text, 1: family, 2: "Regular",
        3: f"{family} Regular 1.000", 4: f"{family} Regular",
        5: "Version 1.000", 6: family.replace(" ", "") + "-Regular",
        7: " ".join(dict.fromkeys(source[4] for source in inputs if source[4])),
        13: licence, 14: "https://openfontlicense.org/",
        16: family, 17: "Regular",
    }
    if "notice" in recipe:
        names[10] = (notices / recipe["notice"]).read_text(encoding="utf-8")
    for identifier, value in names.items():
        font["name"].setName(value, identifier, 3, 1, 0x409)


def add_controls(
    font: TTFont, controls: set[int], horizontal_advance: int, vertical_bearing: int,
) -> None:
    if not controls:
        return
    name = "sharedControl"
    font.setGlyphOrder([*font.getGlyphOrder(), name])
    font["glyf"][name] = Glyph()
    font["hmtx"][name] = (horizontal_advance, 0)
    font["vmtx"][name] = (EM, vertical_bearing)
    for table in font["cmap"].tables:
        if table.isUnicode():
            table.cmap.update(dict.fromkeys(controls, name))


def compact_metrics(font: TTFont) -> None:
    order = font.getGlyphOrder()
    advances = {glyph: (font["hmtx"][glyph][0], font["vmtx"][glyph][0]) for glyph in order[1:]}
    common = Counter(advances.values()).most_common(1)[0][0]
    # Repeated trailing advances share one metric record; glyph zero stays first.
    reordered = [order[0]]
    reordered.extend(glyph for glyph in order[1:] if advances[glyph] != common)
    reordered.extend(glyph for glyph in order[1:] if advances[glyph] == common)
    reorderGlyphs(font, reordered)


def generate(kind: str, paths: list[Path], output: Path, temporary: Path) -> None:
    recipe = FONTS[kind]
    required = repertoire(kind)
    character_aliases, glyph_aliases = aliases(kind, required)
    controls = required & set(range(32))
    remaining = required - controls
    with tempfile.TemporaryDirectory(dir=temporary) as directory:
        parts = []
        for index, (source_name, path) in enumerate(zip(recipe["sources"], paths, strict=True)):
            font = prepare(path, remaining, character_aliases, glyph_aliases.get(source_name, {}))
            part = Path(directory) / f"{index}.ttf"
            font.save(part)
            parts.append(str(part))
        if remaining:
            raise ValueError(f"uncovered codepoints: {sorted(remaining)}")
        font = Merger().merge(parts)
    add_controls(
        font, controls, recipe.get("control_advance", CONTROL_ADVANCE),
        recipe.get("control_vertical_bearing", ASCENT),
    )
    if recipe.get("exact_cmap", False):
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap = {point: glyph for point, glyph in table.cmap.items() if point in required}
    if recipe.get("compact_metrics", False):
        compact_metrics(font)
    font.recalcTimestamp = False
    font["head"].created = font["head"].modified = TIMESTAMP
    font["hhea"].ascent = font["OS/2"].sTypoAscender = ASCENT
    font["hhea"].descent = font["OS/2"].sTypoDescender = DESCENT
    font["hhea"].lineGap = font["OS/2"].sTypoLineGap = 0
    name_font(font, recipe)
    output.parent.mkdir(parents=True, exist_ok=True)
    font.save(output)
    with TTFont(output) as check:
        missing = required - check.getBestCmap().keys()
        if missing or "glyf" not in check or "fvar" in check:
            raise ValueError("generated font does not provide the required static TrueType repertoire")
        if check["head"].unitsPerEm != EM or output.stat().st_size > recipe["max_bytes"]:
            raise ValueError("generated font exceeds the guest layout budget")
    print(f"{output}: {output.stat().st_size} bytes, {len(required)} required codepoints")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", choices=FONTS, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="download absent pinned source fonts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = source_paths(FONTS[args.font]["sources"], args.sources, args.fetch)
    write_source_notice()
    output = args.output or ROOT / "assets/fonts" / f"{args.font}.ttf"
    generate(args.font, paths, output, args.sources)


if __name__ == "__main__":
    main()
