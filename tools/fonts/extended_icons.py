"""Original geometric artwork for the extended shared-font repertoire."""

import math

from fontTools.pens.transformPen import TransformPen

from extended_shapes import cross, house, outline, triangle


def clock(art):
    art.ring(512, 355, 310, 60)
    art.line((512, 355), (512, 570), 65)
    art.line((512, 355), (670, 355), 65)
    art.line((280, 80), (230, -20), 55)
    art.line((744, 80), (794, -20), 55)
    art.rectangle(160, 670, 220, 110, 45)
    art.rectangle(644, 670, 220, 110, 45)


def target(art):
    art.ring(512, 384, 380, 115)
    art.circle(512, 384, 125)


def spinner(art, phase):
    for index in range(8):
        angle = math.pi / 2 - index * math.pi / 4
        art.circle(512 + 285 * math.cos(angle), 384 + 285 * math.sin(angle),
                   95 if index == phase else 42)


def marker(art):
    art.frame("square")
    cross(art)


def hand(art, pose, player):
    if pose == "point":
        points = [(310, 10), (270, 180), (150, 300), (150, 430), (220, 470),
                  (300, 390), (300, 710), (335, 780), (405, 780), (440, 710),
                  (440, 480), (495, 530), (560, 505), (610, 525), (680, 490),
                  (740, 420), (740, 160), (680, 30)]
    elif pose == "grab":
        points = [(285, 25), (250, 180), (180, 300), (180, 430), (240, 475),
                  (305, 430), (305, 570), (365, 620), (435, 585), (485, 625),
                  (555, 590), (615, 620), (685, 560), (730, 480), (730, 170), (665, 25)]
    else:
        points = [(280, 20), (230, 200), (120, 390), (145, 460), (210, 480),
                  (290, 350), (265, 670), (310, 730), (370, 715), (405, 495),
                  (405, 755), (450, 805), (515, 780), (525, 500), (560, 740),
                  (610, 775), (665, 745), (635, 480), (695, 660), (750, 675),
                  (800, 625), (750, 350), (705, 160), (655, 20)]
    outline(art, points, 45)
    if player:
        art.text(str(player), (355, 110, 255, 275))


def pad(art, label="", rim="round"):
    if rim == "octagon":
        points = [(512 + 420 * math.cos(math.pi / 8 + i * math.pi / 4),
                   384 + 420 * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
        outline(art, points, 45)
    art.ring(512, 384, 325, 45)
    art.ring(512, 384, 255, 35)
    if label:
        art.text(label, (392, 219, 240, 330))


def power_mark(art, tone="ink"):
    angles = [math.radians(a) for a in range(130, 411, 10)]
    outer = [(512 + 256 * math.cos(a), 350 + 256 * math.sin(a)) for a in angles]
    inner = [(512 + 204 * math.cos(a), 350 + 204 * math.sin(a)) for a in reversed(angles)]
    art.polygon(outer + inner, tone)
    art.rectangle(486, 350, 52, 360, tone=tone)


def power(art, frame="none", fill="outline"):
    if frame != "none":
        art.frame(frame, fill)
    power_mark(art, "cutout" if fill == "filled" else "ink")


def home(art, frame="none", fill="outline"):
    if frame == "none":
        transformed(art, (1.5, 0, 0, 1.5, -256, -192), house)
        return
    art.frame(frame, fill)
    house(art, "cutout" if fill == "filled" else "ink")


def capture(art, fill):
    art.frame("square", fill)
    if fill == "outline":
        art.ring(512, 384, 240, 55)
    else:
        art.circle(512, 384, 240, "cutout")
        art.circle(512, 384, 185)


def foot(art):
    art.rectangle(-115, -20, 230, 430, 115)
    art.rectangle(-90, -230, 180, 150, 70)


def footprints(art):
    for x, y, angle in [(330, 360, -0.2), (700, 400, 0.2)]:
        c, s = math.cos(angle), math.sin(angle)
        transformed(art, (c, s, -s, c, x, y), foot)


def coin(art):
    art.ring(512, 384, 410, 55)
    art.ring(512, 384, 300, 35)
    art.rectangle(380, 215, 265, 335, 40)
    art.rectangle(435, 270, 155, 225, 15, "cutout")


def cards(art):
    art.rectangle(120, 190, 715, 435, 60)
    art.rectangle(170, 240, 615, 335, 20, "cutout")
    # The rear card has only its exposed top and right edges.
    art.line((195, 710), (895, 710), 50)
    art.line((895, 710), (895, 275), 50)


def buttons(art, selected, fill="outline"):
    positions = {"up": (512, 670), "right": (795, 384),
                 "down": (512, 98), "left": (229, 384)}
    for direction, (x, y) in positions.items():
        art.circle(x, y, 125)
        if fill == "outline" and direction not in selected:
            art.circle(x, y, 77, "cutout")
        elif fill == "filled" and direction in selected:
            triangle(art, (x, y), direction, 70, "cutout")


def direction_button(art, direction, fill):
    art.frame("circle", fill)
    triangle(art, (512, 384), direction, 245, "cutout" if fill == "filled" else "ink")


def sign(art, label, fill):
    if label == "-":
        points = [(120, 285), (120, 485), (904, 485), (904, 285)]
    else:
        points = [(400, -5), (400, 275), (120, 275), (120, 495), (400, 495),
                  (400, 775), (620, 775), (620, 495), (900, 495), (900, 275),
                  (620, 275), (620, -5)]
    if fill == "filled":
        art.polygon(points)
    else:
        outline(art, points, 48)


def stick(art, label, press, fill):
    center = 315 if press == "press" else 420
    radius = 360 if press == "press" else 390
    base = (-110, 85) if press == "press" else (-55, 105)
    art.rectangle(420, base[0], 184, base[1], 45)
    art.circle(512, center, radius)
    art.circle(512, center, radius - 55, "cutout")
    if fill == "filled":
        art.circle(512, center, radius - 88)
    else:
        art.ring(512, center, radius - 85, 22)
    if label:
        art.text(label, (357, center - 200, 310, 400), "cutout" if fill == "filled" else "ink")
    if press == "press":
        triangle(art, (512, 780), "down", 160)
        art.rectangle(465, 845, 94, 50)


def dpad(art, selected, fill):
    points = [(360, -20), (360, 225), (115, 225), (115, 545), (360, 545),
              (360, 790), (665, 790), (665, 545), (910, 545), (910, 225),
              (665, 225), (665, -20)]
    if fill == "filled":
        art.polygon(points)
    else:
        outline(art, points, 48)
    positions = {"up": (512, 650), "down": (512, 120),
                 "left": (255, 384), "right": (770, 384)}
    for direction in selected:
        triangle(art, positions[direction], direction, 95, "cutout" if fill == "filled" else "ink")


def joycon(art, side="left", attachment="bare", markings="visible"):
    art.rectangle(330, -20, 360, 810, 130)
    if attachment == "rail":
        rail = 705 if side == "left" else 265
        art.rectangle(rail, -55, 55, 900, 15)
        art.rectangle(rail - 25, 790, 105, 45, 15)
    stick_y, buttons_y = (590, 295) if side == "left" else (250, 590)
    art.circle(510, stick_y, 85, "cutout")
    for x, y in [(510, buttons_y + 90), (600, buttons_y),
                 (510, buttons_y - 90), (420, buttons_y)]:
        art.circle(x, y, 32, "cutout")
    if markings == "visible":
        if side == "left":
            art.rectangle(390, 720, 90, 28, tone="cutout")
        else:
            art.text("+", (550, 720, 70, 70), "cutout")


def transformed(art, matrix, function, **arguments):
    pen = art.pen
    art.pen = TransformPen(pen, matrix)
    try:
        function(art, **arguments)
    finally:
        art.pen = pen


def controller(art, variant):
    if variant in ("left", "right", "left_rail", "right_rail"):
        side, _, attachment = variant.partition("_")
        joycon(art, side, attachment or "bare")
    elif variant in ("horizontal", "horizontal_left", "horizontal_right"):
        side = "right" if variant.endswith("right") else "left"
        matrix = (0, -1, 1, 0, 128, 900) if side == "right" else (0, 1, -1, 0, 896, -128)
        transformed(art, matrix, joycon, side=side,
                    markings="hidden" if variant == "horizontal" else "visible")
    elif variant in ("pair", "grip_pair"):
        if variant == "grip_pair":
            art.rectangle(496, 150, 64, 530)
            art.polygon([(130, 40), (80, 200), (140, 640), (200, 690), (200, 140)])
            art.polygon([(925, 40), (975, 200), (915, 640), (856, 690), (856, 140)])
        transformed(art, (0.82, 0, 0, 0.82, -70, 70), joycon, side="left")
        transformed(art, (0.82, 0, 0, 0.82, 290, 70), joycon, side="right")
    elif variant == "grip":
        art.rectangle(370, 175, 285, 550, 55)
        art.polygon([(200, -5), (135, 100), (220, 640), (330, 690), (330, 125)])
        art.polygon([(824, -5), (889, 100), (804, 640), (694, 690), (694, 125)])
    elif variant == "tablet":
        art.rectangle(70, 125, 884, 530, 100)
        art.rectangle(210, 195, 604, 390, 30, "cutout")
        art.circle(145, 480, 35, "cutout")
        art.circle(879, 295, 35, "cutout")
    elif variant == "remote":
        art.rectangle(350, -30, 325, 850, 75)
        art.text("+", (410, 565, 205, 205), "cutout")
        art.circle(512, 400, 65, "cutout")
        art.text("1", (465, 180, 95, 135), "cutout")
        art.text("2", (465, 15, 95, 135), "cutout")
    elif variant == "gamepad":
        art.rectangle(60, 80, 904, 620, 135)
        art.rectangle(260, 160, 504, 450, 25, "cutout")
        art.text("+", (100, 370, 110, 150), "cutout")
        for x, y in [(850, 500), (900, 435), (850, 370), (800, 435)]:
            art.circle(x, y, 24, "cutout")
    elif variant == "pro":
        art.polygon([(75, 40), (30, 125), (140, 650), (310, 745),
                     (715, 745), (885, 650), (995, 125), (950, 40),
                     (795, 80), (690, 255), (335, 255), (230, 80)])
        art.circle(310, 520, 85, "cutout")
        art.circle(660, 365, 85, "cutout")
        art.text("+", (330, 295, 125, 125), "cutout")
        for x, y in [(775, 600), (840, 535), (775, 470), (710, 535)]:
            art.circle(x, y, 27, "cutout")
    elif variant == "menu":
        angle = -math.pi / 4
        c, s = math.cos(angle), math.sin(angle)
        transformed(art, (c, s, -s, c, 512 - c * 510 + s * 385,
                         384 - s * 510 - c * 385), joycon, side="right")
    else:
        raise ValueError(f"unknown controller artwork: {variant}")


def news(art):
    points = [(120, 120), (120, 760), (900, 760), (900, 120),
              (635, 120), (512, -10), (390, 120)]
    outline(art, points, 55)
    art.line((145, 450), (875, 450), 55)
    art.line((225, 285), (540, 285), 55)


def shop(art):
    outline(art, [(110, 30), (180, 600), (840, 600), (910, 30)], 55)
    outline(art, [(370, 545), (370, 805), (655, 805), (655, 545)], 55)


def applications(art):
    for x in (100, 560):
        for y in (-25, 435):
            art.rectangle(x, y, 365, 365)
            art.rectangle(x + 50, y + 50, 265, 265, tone="cutout")


def chevron(art, direction):
    points = {"up": [(220, 230), (512, 560), (805, 230)],
              "down": [(220, 540), (512, 210), (805, 540)],
              "left": [(665, 80), (335, 384), (665, 690)],
              "right": [(360, 80), (690, 384), (360, 690)]}[direction]
    for a, b in zip(points, points[1:]):
        art.line(a, b, 80)


def unsupported(art):
    art.ring(512, 384, 410, 60)
    art.line((235, 660), (790, 105), 65)


def movie_camera(art):
    art.circle(335, 635, 145)
    art.circle(640, 635, 145)
    art.rectangle(200, 130, 520, 360, 55)
    art.polygon([(720, 220), (900, 100), (900, 520), (720, 400)])


def phone(art, style):
    art.rectangle(290, -30, 445, 850, 65)
    art.rectangle(335, 190 if style == "keypad" else 90,
                  355, 520 if style == "keypad" else 640, 15, "cutout")
    if style == "keypad":
        for x in (370, 470, 570):
            for y in (30, 105):
                art.rectangle(x, y, 60, 35, tone="cutout")
    else:
        art.circle(512, 25, 24, "cutout")


def display(art, label, style):
    art.rectangle(100, 175, 824, 600, 65)
    art.rectangle(155, 255, 714, 460, 20, "cutout")
    art.text(label, (270, 345, 484, 290))
    if style == "television":
        art.rectangle(470, 40, 84, 135)
        art.rectangle(265, -10, 494, 50)
    else:
        art.polygon([(100, 175), (30, -20), (995, -20), (924, 175)])
        art.rectangle(400, 35, 225, 40, tone="cutout")


def volume(art):
    art.polygon([(80, 265), (80, 505), (245, 505), (470, 700), (470, 70), (245, 265)])
    for radius in (190, 310, 430):
        angles = [math.radians(a) for a in range(-45, 46, 9)]
        outer = [(460 + (radius + 22) * math.cos(a), 384 + (radius + 22) * math.sin(a)) for a in angles]
        inner = [(460 + (radius - 22) * math.cos(a), 384 + (radius - 22) * math.sin(a)) for a in reversed(angles)]
        art.polygon(outer + inner)


def gear(art):
    points = []
    for tooth in range(12):
        for fraction, radius in [(0, 340), (0.2, 340), (0.2, 435), (0.8, 435), (0.8, 340)]:
            angle = 2 * math.pi * (tooth + fraction) / 12
            points.append((512 + radius * math.cos(angle), 384 + radius * math.sin(angle)))
    art.polygon(points)
    art.circle(512, 384, 235, "cutout")
