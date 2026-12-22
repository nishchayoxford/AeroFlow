"""Replay the laminar Python case, checking loads before rendering a fixed-palette GIF."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import RegularGridInterpolator

from aeroflow.foil import fields, foil
from aeroflow.geometry import thickness
from aeroflow.solver import mid, simulate

RESULTS = Path("results/numerics")
W, H = 960, 380
LIMIT = 12


def clock():
    return np.arange(80, 6401, 80) * 0.00125


def encode(omega):
    if not np.isfinite(omega).all():
        raise ValueError("Non-finite field")
    return np.rint(100 * (1 + np.clip(omega / LIMIT, -1, 1))).astype(np.uint8)


def replay():
    cfg = json.loads((RESULTS / "study.json").read_text())["foil"]["wake"]["parameters"]
    c = foil(**cfg)
    if c.steps != 6400 or c.dt != 0.00125 or c.stride != 10:
        raise ValueError("Expected the published wake schedule")
    c.steps = 80
    ref = np.loadtxt(RESULTS / "wake.csv", delimiter=",", skiprows=1).reshape(80, 8, 6)
    for i, t in enumerate(clock()):
        result = simulate(c)
        c.u, c.v = result["u"], result["v"]
        block = result["history"].copy()
        block[:, 0] += i * c.steps * c.dt
        np.testing.assert_allclose(block, ref[i], rtol=1e-8, atol=1e-10)
        u, v, omega = fields(c, result)
        yield t, mid(c.x), mid(c.y), omega, block[-1, 1:3]


def font(size, weight="regular"):
    return ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans", weight=weight)), size)


def render(out):
    # Equal image scale along both axes; one y reversal, no temporal interpolation.
    x = np.arange(W) / 300 - 0.25
    y = (243 - np.arange(H)) / 300
    body = (x[None, :] >= 0) & (x[None, :] <= 1) & (abs(y[:, None]) <= thickness(x))
    mask = Image.fromarray(body)
    cmap = LinearSegmentedColormap.from_list(
        "curl",
        [
            "#b2f9ff",
            "#2bcbff",
            "#137ad1",
            "#144375",
            "#061427",
            "#813145",
            "#ff6035",
            "#ffb344",
            "#fff4ba",
        ],
        N=201,
    )
    palette = (cmap(np.arange(201))[:, :3] * 255).round().astype("uint8").ravel().tolist()
    palette += [241, 250, 251, 151, 179, 203, 56, 226, 205, 5, 17, 34, 32, 59, 84]
    palette += [0] * (768 - len(palette))
    frames = []
    bold = font(17, "bold")
    normal = font(16)
    small = font(14)
    clipped = []
    for t, xc, yc, omega, loads in replay():
        field = RegularGridInterpolator((yc, xc), omega)((y[:, None], x[None, :]))
        clipped.append(np.mean(abs(field[~body]) > LIMIT))
        img = Image.fromarray(encode(field))
        img.putpalette(palette)
        img.paste(201, mask=mask)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W - 1, 46), fill=204)
        d.text((23, 13), "Spanwise vorticity", font=bold, fill=201)
        d.text((235, 14), "Re  1,000    /    12°", font=normal, fill=202)
        d.text((636, 14), "−12", font=small, fill=201)
        for k in range(201):
            d.line((674 + k, 18, 674 + k, 28), fill=k)
        d.text((885, 14), "+12", font=small, fill=201)
        d.rectangle((0, 332, W - 1, H - 1), fill=204)
        d.text((23, 346), f"tU∞/c   {t:.1f}", fill=203, font=bold)
        d.text((640, 346), f"CL   {loads[0]:.3f}      CD   {loads[1]:.3f}", fill=201, font=bold)
        d.line((184, 357, 584, 357), fill=205, width=3)
        d.line((184, 357, 184 + round(t * 50), 357), fill=203, width=3)
        frames.append(img)
    out.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        palette=palette,
        loop=0,
        duration=100,
        disposal=1,
        optimize=False,
    )
    print("Frames:", len(frames), "max clipped fraction of sampled fluid raster:", max(clipped))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
