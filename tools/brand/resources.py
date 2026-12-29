"""The Windows icon resource: a compiled resource file (.res) holding one
icon group, which the linker embeds in jinnxd.exe."""

import struct

RT_ICON = 3
RT_GROUP_ICON = 14
# MOVEABLE | DISCARDABLE for the images, and PURE as well for the group, as
# resource compilers write them.
ICON_FLAGS = 0x1010
GROUP_FLAGS = 0x1030
LANGUAGE_EN_US = 0x0409
GROUP_ID = 1


def entry(kind: int, name: int, data: bytes, flags: int, language: int) -> bytes:
    """One resource: its header, with numeric type and name, and its data
    padded to four bytes."""
    header = struct.pack("<IIHHHHIHHII", len(data), 32, 0xFFFF, kind, 0xFFFF, name, 0, flags, language, 0, 0)
    return header + data + bytes(-len(data) % 4)


def icon_resource(images: list[tuple[int, bytes]]) -> bytes:
    """A .res file whose icon group holds `images`, square PNG images by side
    in pixels, as icon resources 1 to n."""
    output = entry(0, 0, b"", 0, 0)
    group = struct.pack("<HHH", 0, 1, len(images))
    for number, (side, png) in enumerate(images, start=1):
        output += entry(RT_ICON, number, png, ICON_FLAGS, LANGUAGE_EN_US)
        # A side of 256 is written as 0.
        group += struct.pack("<BBBBHHIH", side % 256, side % 256, 0, 0, 1, 32, len(png), number)
    return output + entry(RT_GROUP_ICON, GROUP_ID, group, GROUP_FLAGS, LANGUAGE_EN_US)
