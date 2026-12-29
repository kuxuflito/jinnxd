#!/usr/bin/env python3
"""Prepare the extended shared font from licensed fonts and original artwork."""

import argparse
import json
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.ttLib import TTFont

import extended_icons as icons
from extended_shapes import Artwork, arrow_arc, badge, cross, face
from generate import ASCENT, DESCENT, EM, TIMESTAMP, name_font, source_paths

FONT_INPUTS = (
    ("Noto Sans", "assets/ui/font.ttf"),
    ("Noto Sans Math", "NotoSansMath-Regular.ttf"),
    ("Noto Sans Symbols 2", "NotoSansSymbols2-Regular.ttf"),
)
INPUTS = tuple(filename for _, filename in FONT_INPUTS)
DRAWINGS = {
    "arrow_arc": arrow_arc, "badge": badge, "cross": cross, "face": face,
    "clock": icons.clock, "target": icons.target, "spinner": icons.spinner,
    "marker": icons.marker, "hand": icons.hand, "pad": icons.pad,
    "power": icons.power, "home": icons.home, "capture": icons.capture,
    "footprints": icons.footprints, "coin": icons.coin, "cards": icons.cards,
    "buttons": icons.buttons, "direction_button": icons.direction_button,
    "sign": icons.sign, "stick": icons.stick, "dpad": icons.dpad,
    "controller": icons.controller, "news": icons.news, "shop": icons.shop,
    "applications": icons.applications, "chevron": icons.chevron,
    "unsupported": icons.unsupported, "movie_camera": icons.movie_camera,
    "phone": icons.phone, "display": icons.display, "volume": icons.volume,
    "gear": icons.gear,
}


def load_sources(paths):
    fonts = {}
    for (family, _), path in zip(FONT_INPUTS, paths, strict=True):
        font = TTFont(path, recalcTimestamp=False)
        if "glyf" not in font or "fvar" in font:
            raise ValueError(f"expected a static TrueType source: {family}")
        fonts[family] = font
    return fonts


def draw(fonts, recipe):
    art = Artwork(fonts)
    arguments = dict(recipe)
    kind = arguments.pop("kind")
    if kind == "glyph":
        art.source(arguments["font"], int(arguments["source"][2:], 16))
    elif kind == "text":
        art.text(**arguments)
    elif kind != "empty":
        DRAWINGS[kind](art, **arguments)
    return art.glyph()


def prepare(manifest, fonts, output):
    builder = FontBuilder(EM, isTTF=True)
    missing = {"kind": "glyph", "font": "Noto Sans Symbols 2", "source": "U+25A1"}
    glyphs = {".notdef": draw(fonts, missing)}
    advances = {".notdef": EM}
    characters = {}
    cache = {}
    for entry in manifest["entries"]:
        point = int(entry["codepoint"][2:], 16)
        if point in characters:
            raise ValueError(f"duplicate guest codepoint: {point:04X}")
        key = json.dumps([entry["advance"], entry["recipe"]], sort_keys=True)
        name = cache.get(key)
        if name is None:
            name = f"symbol{len(glyphs):04d}"
            glyphs[name] = draw(fonts, entry["recipe"])
            advances[name] = entry["advance"]
            cache[key] = name
        characters[point] = name
    builder.setupGlyphOrder(list(glyphs))
    builder.setupCharacterMap(characters)
    builder.setupGlyf(glyphs)
    builder.setupHorizontalMetrics({name: (advances[name], getattr(glyph, "xMin", 0))
                                    for name, glyph in glyphs.items()})
    builder.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT, lineGap=0)
    builder.setupVerticalMetrics({name: (EM, ASCENT - getattr(glyph, "yMax", 0))
                                  for name, glyph in glyphs.items()})
    builder.setupVerticalHeader(ascent=EM // 2, descent=-EM // 2)
    builder.setupNameTable({})
    builder.setupOS2(sTypoAscender=ASCENT, sTypoDescender=DESCENT, sTypoLineGap=0,
                     usWinAscent=ASCENT, usWinDescent=-DESCENT)
    builder.setupPost()
    builder.setupMaxp()
    font = builder.font
    font.recalcTimestamp = False
    font["head"].created = font["head"].modified = TIMESTAMP
    name_font(font, {"family": manifest["family"], "sources": INPUTS,
                     "notice": "Extended-Derivative-NOTICE.txt"})
    output.parent.mkdir(parents=True, exist_ok=True)
    font.save(output)
    with TTFont(output) as check:
        if check.getBestCmap().keys() != characters.keys():
            raise ValueError("generated extended cmap differs from the guest assignments")
        if "fvar" in check or "glyf" not in check or check["head"].unitsPerEm != EM:
            raise ValueError("extended font must be static TrueType with 1024 units per em")
        if output.stat().st_size > manifest["max_bytes"]:
            raise ValueError("extended font exceeds its shared-memory allocation")
        for point, name in check.getBestCmap().items():
            if check["hmtx"][name][0] != advances[characters[point]]:
                raise ValueError(f"generated advance differs at {point:04X}")
    print(f"{output}: {output.stat().st_size} bytes, {len(characters)} guest mappings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("extended-mapping.json").read_text(encoding="utf-8"))
    paths = source_paths(INPUTS, arguments.sources, arguments.fetch)
    fonts = load_sources(paths)
    output = arguments.output or Path(__file__).resolve().parents[2] / "assets/fonts/extended.ttf"
    prepare(manifest, fonts, output)


if __name__ == "__main__":
    main()
