"""Original outline primitives and licensed glyph composition for shared symbols."""

import math

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen, RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

CIRCLE_CURVE = 0.5522847498307936


class Artwork:
    """Draw clockwise ink contours and counterclockwise cutouts in font units."""

    def __init__(self, fonts):
        self.fonts = fonts
        self.glyph_pen = TTGlyphPen(None)
        self.pen = Cu2QuPen(self.glyph_pen, max_err=0.8)

    def glyph(self):
        return self.glyph_pen.glyph()

    def polygon(self, points, tone="ink"):
        points = list(points)
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))
        if (area > 0) == (tone == "ink"):
            points.reverse()
        self.pen.moveTo(points[0])
        for point in points[1:]:
            self.pen.lineTo(point)
        self.pen.closePath()

    def circle(self, x, y, radius, tone="ink"):
        pen = self.pen if tone == "ink" else ReverseContourPen(self.pen)
        c = radius * CIRCLE_CURVE
        pen.moveTo((x + radius, y))
        pen.curveTo((x + radius, y - c), (x + c, y - radius), (x, y - radius))
        pen.curveTo((x - c, y - radius), (x - radius, y - c), (x - radius, y))
        pen.curveTo((x - radius, y + c), (x - c, y + radius), (x, y + radius))
        pen.curveTo((x + c, y + radius), (x + radius, y + c), (x + radius, y))
        pen.closePath()

    def rectangle(self, x, y, width, height, radius=0, tone="ink"):
        if not radius:
            self.polygon([(x, y), (x, y + height), (x + width, y + height), (x + width, y)], tone)
            return
        pen = self.pen if tone == "ink" else ReverseContourPen(self.pen)
        r = min(radius, width / 2, height / 2)
        c = r * (1 - CIRCLE_CURVE)
        pen.moveTo((x + r, y))
        pen.curveTo((x + c, y), (x, y + c), (x, y + r))
        pen.lineTo((x, y + height - r))
        pen.curveTo((x, y + height - c), (x + c, y + height), (x + r, y + height))
        pen.lineTo((x + width - r, y + height))
        pen.curveTo((x + width - c, y + height), (x + width, y + height - c), (x + width, y + height - r))
        pen.lineTo((x + width, y + r))
        pen.curveTo((x + width, y + c), (x + width - c, y), (x + width - r, y))
        pen.closePath()

    def line(self, start, end, width=48, tone="ink"):
        x, y = start
        dx, dy = end[0] - x, end[1] - y
        length = math.hypot(dx, dy)
        if not length:
            raise ValueError("zero-length artwork stroke")
        ox, oy = -dy * width / (2 * length), dx * width / (2 * length)
        self.polygon([(x + ox, y + oy), (end[0] + ox, end[1] + oy),
                      (end[0] - ox, end[1] - oy), (x - ox, y - oy)], tone)

    def ring(self, x, y, radius, width=48):
        self.circle(x, y, radius)
        self.circle(x, y, radius - width, "cutout")

    def frame(self, kind="circle", fill="outline"):
        if kind == "circle":
            self.circle(512, 384, 430)
            if fill == "outline":
                self.circle(512, 384, 370, "cutout")
        elif kind == "oval":
            self.rectangle(82, 74, 860, 620, 310)
            if fill == "outline":
                self.rectangle(142, 134, 740, 500, 250, "cutout")
        else:
            radius = {"square": 0, "rounded": 100, "shoulder": 150}[kind]
            self.rectangle(82, -46, 860, 860, radius)
            if fill == "outline":
                self.rectangle(142, 14, 740, 740, max(0, radius - 60), "cutout")

    def place(self, recording, box=(92, -36, 840, 840), tone="ink"):
        bounds = BoundsPen(None)
        recording.replay(bounds)
        if bounds.bounds is None:
            raise ValueError("empty source artwork")
        left, bottom, right, top = bounds.bounds
        x, y, width, height = box
        scale = min(width / (right - left), height / (top - bottom))
        transform = (scale, 0, 0, scale,
                     x + (width - (right - left) * scale) / 2 - left * scale,
                     y + (height - (top - bottom) * scale) / 2 - bottom * scale)
        pen = self.pen if tone == "ink" else ReverseContourPen(self.pen)
        recording.replay(TransformPen(pen, transform))

    def text(self, text, box=(240, 145, 544, 470), tone="ink"):
        font = self.fonts["Noto Sans"]
        glyphs = font.getGlyphSet()
        cmap = font.getBestCmap()
        recording = RecordingPen()
        position = 0
        for letter in text:
            name = cmap[ord(letter)]
            source = DecomposingRecordingPen(glyphs)
            glyphs[name].draw(source)
            source.replay(TransformPen(recording, (1, 0, 0, 1, position, 0)))
            position += font["hmtx"][name][0]
        self.place(recording, box, tone)

    def source(self, family, point):
        font = self.fonts[family]
        glyphs = font.getGlyphSet()
        recording = DecomposingRecordingPen(glyphs)
        glyphs[font.getBestCmap()[point]].draw(recording)
        self.place(recording)


def triangle(art, center, direction, radius=130, tone="ink"):
    angle = {"right": 0, "up": math.pi / 2, "left": math.pi, "down": -math.pi / 2}[direction]
    points = [(center[0] + radius * math.cos(angle + a), center[1] + radius * math.sin(angle + a))
              for a in (0, 2.35, -2.35)]
    art.polygon(points, tone)


def house(art, tone="ink"):
    art.polygon([(265, 325), (265, 150), (760, 150), (760, 325),
                 (830, 325), (512, 620), (194, 325)], tone)
    art.rectangle(453, 150, 118, 190, tone="cutout" if tone == "ink" else "ink")


def badge(art, label, frame="circle", fill="outline"):
    art.frame(frame, fill)
    art.text(label, tone="cutout" if fill == "filled" else "ink")


def cross(art, fill="plain", weight="regular"):
    if fill != "plain":
        art.frame("square", "filled")
    art.text("X", (180, 45, 664, 664) if weight == "heavy" else (260, 125, 504, 504),
             "cutout" if fill != "plain" else "ink")


def face(art, mood, frame="square"):
    art.frame(frame)
    art.rectangle(275, 430, 110, 65)
    art.rectangle(640, 430, 110, 65)
    if mood == "angry":
        art.line((245, 600), (410, 505), 55)
        art.line((615, 505), (780, 600), 55)
    if mood in ("angry", "sad"):
        points = [(330, 170), (390, 220), (635, 220), (695, 170)]
    elif mood == "happy":
        points = [(310, 270), (400, 160), (625, 160), (715, 270)]
    else:
        points = [(340, 220), (685, 220)]
    for a, b in zip(points, points[1:]):
        art.line(a, b, 55)


def arrow_arc(art, turn, side):
    center = (640, 384) if side == "left" else (384, 384)
    # The curve occupies one side of an imagined stick, without an L/R badge.
    start, end = (105, 255) if side == "left" else (-75, 75)
    points = [(center[0] + 300 * math.cos(math.radians(a)),
               center[1] + 380 * math.sin(math.radians(a)))
              for a in range(start, end + 1, 10)]
    for a, b in zip(points, points[1:]):
        art.line(a, b, 65)
    at_top = (side == "left") == (turn == "clockwise")
    tip = points[0] if (side == "left") == at_top else points[-1]
    triangle(art, tip, "up" if at_top else "down", 125)


def outline(art, points, width=48):
    for first, second in zip(points, points[1:] + points[:1]):
        art.line(first, second, width)
        art.circle(*first, width / 2)
