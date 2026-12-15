"""Small, deterministic visual fixtures for the native decision endpoint."""
import base64
import struct
import zlib

VERSION = "decision-image-v1"
IMAGE_SCOPES = {"image", "both"}
SIDE = 224
COLORS = {
    "red": (230, 52, 61), "blue": (43, 107, 232),
    "green": (28, 149, 83), "yellow": (235, 181, 29),
}


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(shapes):
    pixels = bytearray(bytes((242, 244, 249)) * SIDE * SIDE)
    for shape, color, cx, cy, radius in shapes:
        rgb = bytes(COLORS[color])
        for y in range(cy - radius, cy + radius + 1):
            for x in range(cx - radius, cx + radius + 1):
                dx, dy = x - cx, y - cy
                if shape == "circle" and dx * dx + dy * dy > radius * radius:
                    continue
                if shape == "triangle" and 2 * abs(dx) > dy + radius:
                    continue
                if shape == "diamond" and abs(dx) + abs(dy) > radius:
                    continue
                offset = 3 * (y * SIDE + x)
                pixels[offset:offset + 3] = rgb
    stride = SIDE * 3
    rows = b"".join(b"\x00" + pixels[i:i + stride] for i in range(0, len(pixels), stride))
    header = struct.pack(">IIBBBBB", SIDE, SIDE, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def fixtures():
    counts = (
        [(112, 112)], [(65, 75), (156, 145)],
        [(61, 69), (162, 58), (111, 158)],
        [(62, 62), (162, 62), (62, 162), (162, 162)],
    )
    shapes = ("square", "circle", "diamond", "triangle")
    colors = tuple(COLORS)
    groups = (
        ("Color recognition", "What color is the central square?", colors,
         [(color, [("square", color, 112, 112, 50)]) for color in colors]),
        ("Shape recognition", "What shape is centered in the image?", shapes,
         [(shape, [(shape, "blue", 112, 112, 57)]) for shape in shapes]),
        ("Object counting", "How many green circles are visible?", ("one", "two", "three", "four"),
         [(answer, [("circle", "green", x, y, 24) for x, y in positions])
          for answer, positions in zip(("one", "two", "three", "four"), counts)]),
        ("Spatial relation", "Where is the red circle relative to the blue square?", ("left", "right", "above", "below"),
         [(answer, [("square", "blue", bx, by, 29), ("circle", "red", rx, ry, 29)])
          for answer, bx, by, rx, ry in (("left", 157, 112, 67, 112), ("right", 67, 112, 157, 112),
                                        ("above", 112, 157, 112, 67), ("below", 112, 67, 112, 157))]),
    )
    case_id = 0
    for category, question, choices, examples in groups:
        for index, (expected, drawing) in enumerate(examples):
            case_id += 1
            shift = 2 * index % len(choices)
            keys = choices[shift:] + choices[:shift]
            yield {"id": case_id, "category": category, "state": "Use the supplied image as evidence.",
                   "question": question, "options": {key: key.capitalize() for key in keys},
                   "expected": expected, "image": png(drawing)}
