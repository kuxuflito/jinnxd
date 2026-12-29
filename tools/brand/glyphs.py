"""Pinned font downloads and text set as SVG outline paths.

Every face comes from the google/fonts repository at one commit and is checked
against its SHA-256 before use. Variable faces are instanced at the weight the
artwork uses, so the paths do not depend on a renderer's variation support.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import urllib.request

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

FONTS_COMMIT = "9862abc066c9b83bf84c3e8ed1fc2d8d48f9bbf0"
FONTS_URL = "https://raw.githubusercontent.com/google/fonts/" + FONTS_COMMIT + "/"


@dataclass(frozen=True)
class Source:
    path: str
    sha256: str
    axes: tuple[tuple[str, float], ...] = ()


RAMPART_ONE = Source("ofl/rampartone/RampartOne-Regular.ttf",
                     "a4c60ee835175fa147eb483fac0dd8ff9007c37884ef77af86b0a868fa554d49")
CINZEL = Source("ofl/cinzel/Cinzel[wght].ttf",
                "f4d83d34d1f6c741193e4acf4b3dff9531e5a67b6aa65228d00a7db72a4e0f34", (("wght", 400),))
MONTSERRAT_LIGHT = Source("ofl/montserrat/Montserrat[wght].ttf",
                          "0f7b311b2f3279e4eef9b2f968bcdbab6e28f4daeb1f049f4f278a902bcd82f7", (("wght", 300),))
NOTO_SANS_BOLD = Source("ofl/notosans/NotoSans[wdth,wght].ttf",
                        "bfb7bb691513f12e734dc346c03a03f784912432d7e3fa8e56efcf906fe86b3d",
                        (("wdth", 100), ("wght", 700)))


def number(value: float) -> str:
    """A coordinate with two decimals and no trailing zeros."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


class Face:
    """One font instance: advances, outlines and ink bounds in font units."""

    def __init__(self, source: Source, cache: Path):
        file = cache / Path(source.path).name
        if not file.exists():
            with urllib.request.urlopen(FONTS_URL + source.path.replace("[", "%5B").replace("]", "%5D"),
                                        timeout=60) as response:
                content = response.read()
            cache.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != source.sha256:
            raise ValueError(f"{file} has SHA-256 {digest}, expected {source.sha256}")
        font = TTFont(file)
        if source.axes:
            font = instantiateVariableFont(font, dict(source.axes))
        self.units = font["head"].unitsPerEm
        self.ascent = font["hhea"].ascent
        self.descent = -font["hhea"].descent
        self._cmap = font.getBestCmap()
        self._metrics = font["hmtx"]
        self._glyphs = font.getGlyphSet()

    def _name(self, character: str) -> str:
        return self._cmap[ord(character)]

    def advance(self, character: str) -> float:
        """The advance width in em."""
        return self._metrics[self._name(character)][0] / self.units

    def bounds(self, character: str) -> tuple[float, float, float, float]:
        """The ink box in em, y up: left, bottom, right, top."""
        pen = BoundsPen(self._glyphs)
        self._glyphs[self._name(character)].draw(pen)
        return tuple(value / self.units for value in pen.bounds)

    def cap_height(self) -> float:
        """The height of H in em."""
        return self.bounds("H")[3]

    def path(self, character: str, x: float, baseline: float, size: float) -> str:
        """The glyph's outline as SVG path data at `size` user units per em,
        its origin at (`x`, `baseline`) in y-down coordinates."""
        pen = SVGPathPen(self._glyphs, ntos=number)
        scale = size / self.units
        self._glyphs[self._name(character)].draw(TransformPen(pen, (scale, 0, 0, -scale, x, baseline)))
        return pen.getCommands()


@dataclass(frozen=True)
class Placed:
    """A glyph placed in y-down user units."""
    face: Face
    character: str
    x: float
    baseline: float
    size: float

    def path(self) -> str:
        return self.face.path(self.character, self.x, self.baseline, self.size)

    def ink(self) -> tuple[float, float, float, float]:
        """The ink box in user units, y down: left, top, right, bottom."""
        left, bottom, right, top = self.face.bounds(self.character)
        return (self.x + left * self.size, self.baseline - top * self.size,
                self.x + right * self.size, self.baseline - bottom * self.size)


def ink(glyphs: list[Placed]) -> tuple[float, float, float, float]:
    """The union of the glyphs' ink boxes."""
    boxes = [glyph.ink() for glyph in glyphs]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def line(face: Face, text: str, x: float, baseline: float, size: float, spacing: float = 0.0) -> list[Placed]:
    """`text` set from `x` with `spacing` user units between letters, as CSS
    letter-spacing places them."""
    placed = []
    for character in text:
        placed.append(Placed(face, character, x, baseline, size))
        x += face.advance(character) * size + spacing
    return placed


def width(face: Face, text: str, size: float, spacing: float = 0.0) -> float:
    """The advance of `text` from its first letter to the end of its last,
    without trailing spacing."""
    return sum(face.advance(character) for character in text) * size + spacing * (len(text) - 1)
