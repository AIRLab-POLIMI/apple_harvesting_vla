"""Build the hedge_v2 apple textures: the five the collection draws from, with colours scaled so that, in the plain
glossy material of `harvest.env.looks.gloss`, the apples match the colour of the lab apples in the wrist camera.

    $BUILD -B scripts/build_apple_textures.py        (Pillow and numpy, no Isaac; writes harvest/assets/apples_v2/)

GAINS multiply the linear RGB of each texture. A gain is the median skin colour of the lab apples in images of the
real wrist camera, divided by the colour the texture renders at in the simulated wrist camera (scripts/look.py). The
original textures belong to hedge_v1 and are not modified.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS = Path(__file__).parents[1] / "harvest" / "assets"      # harvest.robot.ASSETS, without importing Isaac
OUT = ASSETS / "apples_v2"
GAINS = {       # source path relative to ASSETS: linear RGB gain
    "usd/hedge_v2/apple_albedo_yellow_crown.png": (1.25, 0.98, 0.63),
    "usd/apple_texture/apple_albedo2.png": (0.48, 0.32, 0.57),
    "usd/apple_texture/apple_dark.png": (0.71, 1.22, 1.96),
    "usd/apple_texture/apple_dark2.png": (0.44, 0.69, 1.13),
    "usd/apple_texture/apple_albedo3.jpeg": (0.60, 0.50, 1.01)}


def linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def srgb(linear_rgb: np.ndarray) -> np.ndarray:
    c = np.clip(linear_rgb, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def target(source: str) -> Path:
    return OUT / f"{Path(source).stem}.jpg"


def main():
    # no options: the parser provides --help and rejects any argument before a texture is written
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(exist_ok=True)
    for source, gain in GAINS.items():
        rgb = np.asarray(Image.open(ASSETS / source).convert("RGB"), dtype=np.float64) / 255.0
        done = srgb(linear(rgb) * np.array(gain))
        Image.fromarray(np.round(done * 255).astype(np.uint8)).save(target(source), quality=95)
        print(f"{target(source).relative_to(ASSETS)}  {rgb.shape[1]}x{rgb.shape[0]}  gain {gain}")


if __name__ == "__main__":
    main()
