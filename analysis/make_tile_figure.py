import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        type=Path,
        default=Path(
            "benchmark_k1_magnitude/cases/"
            "c0_s2026_k1_p0.0040_noise_00.npz"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/fig0_overlapping_tiles.png"),
    )
    args = parser.parse_args()

    tiles = np.load(args.case)["tiles"]
    lo, hi = np.percentile(tiles, (1, 99.7))
    tiles = np.clip((tiles.astype(float) - lo) / (hi - lo), 0, 1)
    tiles = (255 * tiles).astype(np.uint8)

    size, step = 300, 255
    canvas = Image.new("RGB", (size + 2 * step, size + 2 * step), "white")
    for i, tile in enumerate(tiles):
        y, x = divmod(i, 3)
        image = Image.fromarray(tile).resize((size, size), Image.Resampling.LANCZOS)
        canvas.paste(image.convert("RGB"), (x * step, y * step))

    draw = ImageDraw.Draw(canvas, "RGBA")
    overlap = size - step
    draw.rectangle((step, 0, step + overlap, size), fill=(245, 166, 35, 95))
    draw.rectangle((0, step, size, step + overlap), fill=(245, 166, 35, 95))
    for y in range(3):
        for x in range(3):
            left, top = x * step, y * step
            draw.rectangle(
                (left, top, left + size, top + size),
                outline=(18, 91, 152, 255),
                width=3,
            )
            draw.rectangle(
                (left + 7, top + 7, left + 43, top + 29),
                fill=(255, 255, 255, 210),
            )
            draw.text(
                (left + 14, top + 10),
                f"T{3 * y + x + 1}",
                fill=(0, 0, 0, 255),
            )

    draw.text((step + 7, 132), "15%", fill=(0, 0, 0, 255))
    draw.text((132, step + 8), "15%", fill=(0, 0, 0, 255))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)


if __name__ == "__main__":
    main()
