"""The SVG documents of the 魔神 mark, the JINNXD wordmark, the game-card file
icons and the menu's status icons."""

from math import cos, pi, sin

from glyphs import Face, Placed, ink, line, number, width

GROUND = "#060608"
TILE = "#121318"
TILE_LINE = "#24252D"
INK = "#F2F2F4"
EMBER = "#E65C1F"
SILVER = "#C6C8CE"
AMBER = "#FFB352"
MENU_GROUND = "#0B0B0E"

MARK = "魔神"
# The mark on its tile: glyphs at 0.4 of the side, letters drawn 0.04 em
# closer, a corner radius of 0.2 of the side, and a hard ember shadow of
# 6 units at a 360-unit side.
MARK_SIZE = 0.4
MARK_SPACING = -0.04
TILE_RADIUS = 0.2
SHADOW = 6 / 360
# Sides at or below this many pixels draw no shadow and no inset line.
PLAIN_SIDE = 32

# The wordmark: Cinzel capitals with the second N and the X in light
# Montserrat, both faces scaled to one cap height; letters 0.30 em apart and
# the N and X of the ligature 0.27 em closer.
WORD = "JINNXD"
LIGATURE = (3, 4)
TRACKING = 0.30
LIGATURE_KERN = -0.27


def svg(width_: float, height: float, body: str, view: tuple[float, float, float, float] | None = None) -> str:
    view = view or (0, 0, width_, height)
    box = " ".join(number(v) for v in view)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{number(width_)}" height="{number(height)}" '
            f'viewBox="{box}">{body}</svg>\n')


def paths(glyphs: list[Placed]) -> str:
    return "".join(glyph.path() for glyph in glyphs)


def shadowed(glyphs: list[Placed], offset: float) -> str:
    """The glyphs in ink over a copy offset by `offset` in ember."""
    body = f'<path fill="{INK}" d="{paths(glyphs)}"/>'
    if offset == 0:
        return body
    shift = number(offset)
    return (f'<defs><path id="majin" d="{paths(glyphs)}"/></defs>'
            f'<use href="#majin" fill="{EMBER}" transform="translate({shift} {shift})"/>'
            f'<use href="#majin" fill="{INK}"/>')


def mark_glyphs(face: Face, side: float) -> list[Placed]:
    """魔神 centred on a tile of `side` units with a line height of one em,
    as a browser places the line."""
    size = MARK_SIZE * side
    spacing = MARK_SPACING * size
    span = width(face, MARK, size, spacing) + spacing
    top = (side - size) / 2
    baseline = top + (size - (face.ascent + face.descent) / face.units * size) / 2 + face.ascent / face.units * size
    return line(face, MARK, (side - span) / 2, baseline, size, spacing)


def shadow_offset(side: int) -> float:
    """The shadow offset in whole pixels at a raster side, at least one pixel
    above the plain sizes."""
    return 0 if side <= PLAIN_SIDE else max(1, round(side * SHADOW))


def tile(face: Face, side: float, offset: float) -> str:
    """The mark on its tile, `side` units square."""
    radius = number(TILE_RADIUS * side)
    body = f'<rect width="{number(side)}" height="{number(side)}" rx="{radius}" fill="{TILE}"/>'
    if offset:
        inner = number(side - 1)
        body += (f'<rect x="0.5" y="0.5" width="{inner}" height="{inner}" rx="{number(TILE_RADIUS * side - 0.5)}" '
                 f'fill="none" stroke="{TILE_LINE}"/>')
    return svg(side, side, body + shadowed(mark_glyphs(face, side), offset))


def picture(face: Face, side: int) -> str:
    """The mark on a square of the tile colour, for an opaque square
    picture."""
    body = f'<rect width="{side}" height="{side}" fill="{TILE}"/>'
    return svg(side, side, body + shadowed(mark_glyphs(face, side), shadow_offset(side)))


def master_tile(face: Face) -> str:
    """The scalable tile: 360 units with the full shadow."""
    return tile(face, 360, SHADOW * 360)


def mark(face: Face) -> str:
    """The mark without its tile, in the units of `master_tile`."""
    left, top, width_, height = 48, 119, 272, 153
    return svg(width_, height, shadowed(mark_glyphs(face, 360), SHADOW * 360), (left, top, width_, height))


def raster_tile(face: Face, side: int) -> str:
    """The tile drawn for one raster side, its shadow snapped to pixels."""
    return tile(face, side, shadow_offset(side))


def wordmark(letters: Face, ligature: Face, x: float, middle: float, em: float) -> list[Placed]:
    """JINNXD from `x` with its cap height centred on `middle`."""
    cap = letters.cap_height() * em
    baseline = middle + cap / 2
    placed = []
    for index, character in enumerate(WORD):
        face = ligature if index in LIGATURE else letters
        size = cap / face.cap_height()
        placed.append(Placed(face, character, x, baseline, size))
        x += face.advance(character) * size
        x += TRACKING * em + (LIGATURE_KERN * em if index == LIGATURE[0] else 0)
    return placed


def lockup(majin: Face, letters: Face, ligature: Face) -> str:
    """The mark beside the wordmark on the ground: the mark at 128 units per
    em with an 8-unit shadow, the wordmark at 88, 56 units apart."""
    mark_size, offset, gap, em = 128, 8, 56, 88
    padding, height = 72, 256
    middle = height / 2
    glyphs = line(majin, MARK, padding, 0, mark_size)
    _, top, _, bottom = ink(glyphs)
    glyphs = line(majin, MARK, padding, middle - (top + bottom) / 2, mark_size)
    word = wordmark(letters, ligature, padding + width(majin, MARK, mark_size) + gap, middle, em)
    right = ink(word)[2] + padding
    nx = [word[i] for i in LIGATURE]
    rest = [glyph for i, glyph in enumerate(word) if i not in LIGATURE]
    body = (f'<rect width="{number(right)}" height="{height}" rx="16" fill="{GROUND}"/>'
            + shadowed(glyphs, offset)
            + f'<path fill="{SILVER}" d="{paths(rest)}"/><path fill="{AMBER}" d="{paths(nx)}"/>')
    return svg(right, height, body)


# The filled game card on a 72 × 96 view box: body, slot notch, recessed
# label with an ember band carrying the file type, a dark bottom strip and the
# insertion arrow.
CARD = "#4A4D5C"
CARD_EDGE = "#6E7387"
LABEL = "#121318"
CARD_TEXT_SIZE = 12
CARD_TEXT_SPACING = 1
CARD_TEXT_BASELINE = 26.5


def cartridge(face: Face, label: str) -> str:
    text_width = width(face, label, CARD_TEXT_SIZE, CARD_TEXT_SPACING)
    text = line(face, label, 36 - text_width / 2, CARD_TEXT_BASELINE, CARD_TEXT_SIZE, CARD_TEXT_SPACING)
    body = (f'<path d="M12 4h48a8 8 0 0 1 8 8v72a8 8 0 0 1-8 8H12a8 8 0 0 1-8-8V12a8 8 0 0 1 8-8z" '
            f'fill="{CARD}" stroke="{CARD_EDGE}" stroke-width="1.5"/>'
            f'<path d="M27 5h18" stroke="{CARD_EDGE}" stroke-width="3" stroke-linecap="round"/>'
            f'<rect x="11" y="13" width="50" height="63" rx="3" fill="{LABEL}"/>'
            f'<path d="M14 13h44a3 3 0 0 1 3 3v14H11V16a3 3 0 0 1 3-3z" fill="{EMBER}"/>'
            f'<path fill="{INK}" d="{paths(text)}"/>'
            f'<rect x="11" y="68" width="50" height="8" fill="{MENU_GROUND}"/>'
            f'<path d="M31 81h10l-5 5z" fill="{CARD_EDGE}"/>')
    # Square, so the card keeps its proportions in the library's square
    # artwork slot.
    return svg(96, 96, body, (-12, 0, 96, 96))


# Precompile status icons on a 26-unit view box: a disc with a lightning bolt
# (prepared or partly prepared), a clock (queued), a refresh arrow (stale), an
# exclamation mark (failed) and a progress ring in 24 steps.
READY = "#7CC4F5"
FAILED = "#EF7A6A"
MUTED = "#9C9EA8"
TRACK = "#33353F"
BOLT = "M14.5 3 6 14.2h5.2L9.6 23 18 11.6h-5.2L14.5 3z"
RING_STEPS = 24


def status_icon(body: str) -> str:
    return svg(26, 26, f'<circle cx="13" cy="13" r="12" fill="{MENU_GROUND}"/>{body}')


STATUS_ICONS = {
    "prepared": f'<path d="{BOLT}" fill="{READY}"/>',
    "queued": f'<circle cx="13" cy="13" r="7.5" fill="none" stroke="{MUTED}" stroke-width="2.2"/>'
              f'<path d="M13 9v4.4l3 1.8" fill="none" stroke="{MUTED}" stroke-width="2.2" stroke-linecap="round"/>',
    "partial": f'<path d="{BOLT}" fill="none" stroke="{MUTED}" stroke-width="1.6" stroke-linejoin="round"/>'
               f'<path d="M6.9 13 6 14.2h5.2L9.6 23 16.97 13z" fill="{MUTED}"/>',
    "stale": f'<path d="M19.3 9.2A7.2 7.2 0 1 0 20 14" fill="none" stroke="{AMBER}" stroke-width="2.4" '
             f'stroke-linecap="round"/><path d="M20.8 4.8v5.6h-5.6z" fill="{AMBER}"/>',
    "failed": f'<path d="M13 7v8" stroke="{FAILED}" stroke-width="2.8" stroke-linecap="round"/>'
              f'<circle cx="13" cy="19" r="1.6" fill="{FAILED}"/>',
}


def ring(step: int) -> str:
    """The track with a clockwise arc from twelve o'clock covering
    step / (RING_STEPS - 1) of the circle, around a small bolt."""
    body = f'<circle cx="13" cy="13" r="10.5" fill="none" stroke="{TRACK}" stroke-width="2.5"/>'
    fraction = step / (RING_STEPS - 1)
    if fraction >= 1:
        body += f'<circle cx="13" cy="13" r="10.5" fill="none" stroke="{READY}" stroke-width="2.5"/>'
    elif fraction > 0:
        angle = 2 * pi * fraction - pi / 2
        x, y = 13 + 10.5 * cos(angle), 13 + 10.5 * sin(angle)
        large = 1 if fraction > 0.5 else 0
        body += (f'<path d="M13 2.5A10.5 10.5 0 {large} 1 {x:.4f} {y:.4f}" fill="none" stroke="{READY}" '
                 f'stroke-width="2.5"/>')
    return status_icon(body + f'<path d="{BOLT}" fill="{INK}" transform="translate(4.2 4.2) scale(.68)"/>')
