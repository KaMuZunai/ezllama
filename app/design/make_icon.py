"""Draws the app icon (icon.png, 1024 px) and prints the header logo's SVG paths from the same pixel grid.
    python make_icon.py && npm run tauri icon design/icon.png
"""
from PIL import Image, ImageDraw

LOOM, WOOL, MARIGOLD, COCHINEAL, TEAL, DARK = "#281f2c", "#f4ecdf", "#f0b23c", "#d9477f", "#37b3a5", "#1e1721"
# W wool, e eye, M cochineal, G marigold, T teal
GRID = [
    "........W.W.....",
    "........W.W.....",
    ".......WWWWW....",
    ".......WWWWWWW..",
    ".......WWWeWWW..",
    ".......WWWWWW...",
    ".......WWWW.....",
    ".......WWWW.....",
    ".......MMMM.....",
    ".......GGGG.....",
    ".......TTTT.....",
    "..WWWWWWWWW.....",
    ".WWWWWWWWWW.....",
    ".WWWWWWWWWW.....",
    "..WW.....WW.....",
    "..WW.....WW.....",
]
COLORS = {"W": WOOL, "e": DARK, "M": COCHINEAL, "G": MARIGOLD, "T": TEAL}

S = 1024
im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.rounded_rectangle([40, 40, S - 40, S - 40], radius=200, fill=LOOM)
cell = 52
ox, oy = (S - 16 * cell) // 2 + cell, (S - 16 * cell) // 2
for y, row in enumerate(GRID):
    for x, c in enumerate(row):
        if c in COLORS:
            d.rectangle([ox + x * cell, oy + y * cell, ox + (x + 1) * cell - 1, oy + (y + 1) * cell - 1], fill=COLORS[c])
im.save("icon.png")

# the header logo: head and neck only (rows 0-10, columns 7-13), as SVG rects merged per row
rects = []
for y, row in enumerate(GRID[:11]):
    x = 0
    while x < 16:
        c = row[x]
        if c in COLORS:
            x0 = x
            while x < 16 and row[x] == c:
                x += 1
            rects.append((COLORS[c], x0 - 7, y, x - x0))
        else:
            x += 1
by = {}
for col, x, y, w in rects:
    by.setdefault(col, []).append(f"M{x} {y}h{w}v1h-{w}z")
for col, ps in by.items():
    print(f'<path fill="{col}" d="{"".join(ps)}" />')
