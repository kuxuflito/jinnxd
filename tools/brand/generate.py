"""Writes jinnxd's brand artwork, file-type icons and menu icons from their
vector sources: SVG masters, menu SVG icons, the cartridge PNG rasters, the
Windows icon resource and the window icon.

Needs Python 3.11, fontTools, Pillow and the resvg command line renderer.
Usage: python3 tools/brand/generate.py [--resvg PATH] [--fonts DIRECTORY]
"""

import argparse
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree

from fontTools import version as fonttools_version
from PIL import Image, __version__ as pillow_version

import artwork
from glyphs import CINZEL, MONTSERRAT_LIGHT, NOTO_SANS_BOLD, RAMPART_ONE, Face
import resources

ROOT = Path(__file__).resolve().parents[2]
BRAND = ROOT / "assets/brand"
ART = ROOT / "assets/art"
UI = ROOT / "assets/ui"
DEFAULT_USER = ROOT / "crates/jinnxd-services/src/application/assets/default-user.jpg"

# The library versions the committed files were written with; others may
# change path coordinates or JPEG bytes.
FONTTOOLS_VERSION = "4.66.1"
PILLOW_VERSION = "12.3.0"

HICOLOR_SIDES = (16, 24, 32, 48, 64, 128, 256, 512)
WINDOWS_SIDES = (16, 24, 32, 48, 64, 256)
WINDOW_ICON_SIDE = 64
CARTRIDGES = ("nca", "nro", "nso", "nsp", "nup", "xci")
CARTRIDGE_SIDE = 256
# Console profile pictures are 256-pixel square JPEG images.
PROFILE_PICTURE_SIDE = 256

# Controller parts the mapping sheet highlights, by their element id in the
# source drawing. Shoulders are one filled path; the others are a group whose
# first child is the body and whose further children are the printed symbol.
CONTROLLER_PARTS = {
    "A": "button-a", "B": "button-b", "X": "button-x", "Y": "button-y",
    "L": "left-shoulder", "R": "right-shoulder",
    "LS": "left-analog-stick", "RS": "right-analog-stick", "Dpad": "directional-pad",
    "Plus": "plus-button", "Minus": "minus-button",
}
SYMBOL_PARTS = ("A", "B", "X", "Y", "Plus", "Minus", "Dpad")
SVG_NAMESPACE = "http://www.w3.org/2000/svg"


class Renderer:
    def __init__(self, resvg: str, scratch: Path):
        self.resvg = resvg
        self.scratch = scratch

    def png(self, document: str, size: tuple[int, int] | None = None) -> bytes:
        """`document` rendered by resvg at `size`, or at its own size."""
        source = self.scratch / "document.svg"
        output = self.scratch / "document.png"
        source.write_text(document, encoding="utf-8")
        command = [self.resvg]
        if size:
            command += ["--width", str(size[0]), "--height", str(size[1])]
        subprocess.run(command + [str(source), str(output)], check=True)
        return output.read_bytes()

    def image(self, document: str, size: tuple[int, int] | None = None) -> Image.Image:
        return Image.open(BytesIO(self.png(document, size))).convert("RGBA")


def write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)
    print(path.relative_to(ROOT))


def brand(renderer: Renderer, majin: Face, letters: Face, ligature: Face) -> None:
    write(BRAND / "mark-tile.svg", artwork.master_tile(majin))
    write(UI / "icons/mark.svg", artwork.mark(majin))
    write(BRAND / "lockup.svg", artwork.lockup(majin, letters, ligature))
    tiles = {side: renderer.png(artwork.raster_tile(majin, side), (side, side)) for side in HICOLOR_SIDES}
    for side, png in tiles.items():
        write(BRAND / f"hicolor/{side}x{side}/apps/jinnxd.png", png)
    write(BRAND / "jinnxd.res", resources.icon_resource([(side, tiles[side]) for side in WINDOWS_SIDES]))
    window = Image.open(BytesIO(tiles[WINDOW_ICON_SIDE])).convert("RGBA")
    write(BRAND / f"window-icon-{WINDOW_ICON_SIDE}.rgba", window.tobytes())


def default_user(renderer: Renderer, majin: Face) -> None:
    """The picture of the profile jinnxd creates when none exists."""
    side = PROFILE_PICTURE_SIDE
    image = renderer.image(artwork.picture(majin, side), (side, side)).convert("RGB")
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=92, subsampling=0)
    write(DEFAULT_USER, buffer.getvalue())


def cartridges(renderer: Renderer, face: Face) -> None:
    for name in CARTRIDGES:
        document = artwork.cartridge(face, name.upper())
        write(ART / f"cartridges/{name}.svg", document)
        write(UI / f"cartridges/{name}.png", renderer.png(document, (CARTRIDGE_SIDE, CARTRIDGE_SIDE)))


def status_icons() -> None:
    for name, body in artwork.STATUS_ICONS.items():
        write(UI / f"prep/{name}.svg", artwork.status_icon(body))
    for step in range(artwork.RING_STEPS):
        write(UI / f"prep/ring-{step:02d}.svg", artwork.ring(step))


def controller() -> None:
    """The controller drawing and one vector overlay per part in the same view
    box, with the part in the highlight colour and its symbol in the menu ground."""
    ElementTree.register_namespace("", SVG_NAMESPACE)
    drawing = ElementTree.parse(ART / "controller.svg").getroot()
    write(UI / "controller/base.svg", ElementTree.tostring(drawing, encoding="unicode") + "\n")
    view_box = drawing.get("viewBox")
    width_attr = drawing.get("width")
    height_attr = drawing.get("height")
    shoulders = next(element for element in drawing.iter() if element.get("id") == "shoulder-buttons")
    # The shoulder group holds left-shoulder, right-shoulder and then the unnamed
    # top bridge between them; the front shell's first path is its larger outer
    # body, drawn under the lighter face. Both cover parts of the shoulders.
    bridge = list(shoulders)[-1]
    front_shell = next(element for element in drawing.iter() if element.get("id") == "front-shell")
    shell_outer = list(front_shell)[0]
    for name, identifier in CONTROLLER_PARTS.items():
        overlay = ElementTree.Element(
            f"{{{SVG_NAMESPACE}}}svg",
            {"width": width_attr, "height": height_attr, "viewBox": view_box, "fill": "none"},
        )
        part = deepcopy(next(element for element in drawing.iter() if element.get("id") == identifier))
        if name in ("L", "R"):
            part.set("fill", artwork.EMBER)
            # Clip shoulder highlights behind the top bridge and front shell,
            # matching their stacking order in controller.svg.
            x, y, w, h = view_box.split()
            defs = ElementTree.SubElement(overlay, f"{{{SVG_NAMESPACE}}}defs")
            mask = ElementTree.SubElement(
                defs,
                f"{{{SVG_NAMESPACE}}}mask",
                {"id": "cutout", "maskUnits": "userSpaceOnUse", "x": x, "y": y, "width": w, "height": h},
            )
            ElementTree.SubElement(
                mask, f"{{{SVG_NAMESPACE}}}rect", {"x": x, "y": y, "width": w, "height": h, "fill": "#ffffff"}
            )
            for occluder in (bridge, shell_outer):
                cut = deepcopy(occluder)
                cut.set("fill", "#000000")
                mask.append(cut)
            part.set("mask", "url(#cutout)")
        else:
            body, *symbol = list(part)
            body.set("fill", artwork.EMBER)
            body.set("stroke", artwork.EMBER)
            if name in SYMBOL_PARTS:
                for element in symbol:
                    for attribute in ("fill", "stroke"):
                        if element.get(attribute):
                            element.set(attribute, artwork.MENU_GROUND)
        overlay.append(part)
        write(UI / f"controller/{name}.svg", ElementTree.tostring(overlay, encoding="unicode") + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resvg", default="resvg", help="the resvg executable")
    parser.add_argument("--fonts", type=Path, default=ROOT / "target/brand-fonts",
                        help="where the pinned fonts are downloaded")
    args = parser.parse_args()
    for name, found, expected in (("fontTools", fonttools_version, FONTTOOLS_VERSION),
                                  ("Pillow", pillow_version, PILLOW_VERSION)):
        if found != expected:
            print(f"warning: {name} {found} is not {expected}; the output may differ from the committed files",
                  file=sys.stderr)
    with tempfile.TemporaryDirectory() as scratch:
        renderer = Renderer(args.resvg, Path(scratch))
        majin = Face(RAMPART_ONE, args.fonts)
        brand(renderer, majin, Face(CINZEL, args.fonts), Face(MONTSERRAT_LIGHT, args.fonts))
        default_user(renderer, majin)
        cartridges(renderer, Face(NOTO_SANS_BOLD, args.fonts))
        status_icons()
        controller()


if __name__ == "__main__":
    main()
