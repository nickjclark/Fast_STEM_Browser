"""Draws the program's icon: an electron beam narrowing onto one lit atom column, with dim columns
beside it, on a dark purple tile. Each size is drawn on its own (the small ones with a wider beam
and fewer columns) so it stays clear in a taskbar.

Writes assets/icon/: icon_<size>.png for 16 to 1024 px, icon.ico (Windows) and icon.icns (Mac).
Needs Pillow.

    python scripts/make_icon.py
"""
import pathlib
from PIL import Image, ImageDraw, ImageFilter

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "icon"
SS = 8  # each size is drawn this many times larger, then shrunk

BG_TOP, BG_BOT = (44, 18, 74), (16, 10, 32)
BEAM = (255, 140, 60)
HOT = (255, 236, 170)
DIM = (150, 70, 160)


def tile(S):
    grad = Image.new("RGB", (1, 256))
    for y in range(256):
        t = y / 255
        grad.putpixel((0, y), tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOT)))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(0.22 * S), fill=255)
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    im.paste(grad.resize((S, S)), (0, 0), mask)
    return im, mask


def glow(S, cx, cy, r, colour, strength):
    g = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(g).ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour + (int(255 * strength),))
    return g.filter(ImageFilter.GaussianBlur(r * 0.6))


def draw(s):
    S = s * SS
    im, mask = tile(S)
    d = ImageDraw.Draw(im, "RGBA")
    small = s <= 24
    px, py = S * 0.5, S * 0.68          # where the beam lands
    top_w = S * (0.30 if small else 0.27)
    ytop = -S * 0.02

    # dim columns beside and below the lit one
    r = S * (0.085 if small else 0.065)
    gap = S * (0.30 if small else 0.24)
    cols = [(-1, 0), (1, 0)] if small else [(-2, 0), (-1, 0), (1, 0), (2, 0), (-1.5, 0.75), (-0.5, 0.75), (0.5, 0.75), (1.5, 0.75)]
    for i, j in cols:
        cx, cy = px + i * gap, py + j * gap * 0.866
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=DIM + (255,))

    # the beam, brighter towards where it lands
    cone = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cone)
    steps = 40
    for k in range(steps):
        t0, t1 = k / steps, (k + 1) / steps
        y0, y1 = ytop + (py - ytop) * t0, ytop + (py - ytop) * t1
        w0, w1 = top_w * (1 - t0), top_w * (1 - t1)
        a = int(255 * (0.20 + 0.55 * t1 ** 1.5))
        cd.polygon([(px - w0, y0), (px + w0, y0), (px + w1, y1), (px - w1, y1)], fill=BEAM + (a,))
    im = Image.alpha_composite(im, cone)
    d = ImageDraw.Draw(im, "RGBA")
    lw = max(int(S * (0.045 if small else 0.022)), 1)
    d.line([(px - top_w, ytop), (px, py)], fill=HOT + (230,), width=lw)
    d.line([(px + top_w, ytop), (px, py)], fill=HOT + (230,), width=lw)

    # the lit column
    R = S * (0.13 if small else 0.10)
    im = Image.alpha_composite(im, glow(S, px, py, R * 2.2, BEAM, 0.9))
    d = ImageDraw.Draw(im, "RGBA")
    d.ellipse([px - R, py - R, px + R, py + R], fill=HOT + (255,))

    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    return out.resize((s, s), Image.LANCZOS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256, 512, 1024]
    icons = {s: draw(s) for s in sizes}
    for s, im in icons.items():
        im.save(OUT / f"icon_{s}.png")
    ico = [icons[s] for s in (16, 24, 32, 48, 64, 128, 256)]
    ico[-1].save(OUT / "icon.ico", sizes=[(i.width, i.height) for i in ico], append_images=ico[:-1])
    icons[1024].save(OUT / "icon.icns", append_images=[icons[s] for s in (16, 32, 64, 128, 256, 512)])
    print("Written:", OUT)


if __name__ == "__main__":
    main()
