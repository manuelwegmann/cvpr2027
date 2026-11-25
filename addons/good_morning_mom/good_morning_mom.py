"""A sunrise plot that wishes Mom a happy morning.

Usage:
    python good_morning_mom.py                       # writes good_morning_mom.png
    python good_morning_mom.py --text "Guten Morgen, Mama!"
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle


def draw(text, subtitle, out):
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)

    # Dawn sky: deep blue at the top fading to peach at the horizon.
    sky = LinearSegmentedColormap.from_list(
        "dawn", ["#ffd6a5", "#ffadad", "#bdb2ff", "#5e60ce"]
    )
    grad = np.linspace(0, 1, 512).reshape(-1, 1)
    ax.imshow(grad, extent=(0, 10, 0, 6.5), origin="lower", cmap=sky,
              aspect="auto", zorder=0)

    # Last few stars fading out near the top.
    sx, sy = rng.uniform(0, 10, 40), rng.uniform(4.6, 6.5, 40)
    ax.scatter(sx, sy, s=rng.uniform(1, 6, 40), c="white",
               alpha=np.clip((sy - 4.6) / 1.9, 0.1, 0.9), zorder=1)

    # The sun: soft glow, rays, and the disc peeking over the hills.
    cx, cy = 5.0, 1.55
    for r, a in [(2.4, 0.06), (1.8, 0.10), (1.3, 0.16)]:
        ax.add_patch(Circle((cx, cy), r, color="#fff3b0", alpha=a, zorder=2))
    for ang in np.linspace(np.pi * 0.05, np.pi * 0.95, 13):
        ax.plot([cx + 1.15 * np.cos(ang), cx + 1.75 * np.cos(ang)],
                [cy + 1.15 * np.sin(ang), cy + 1.75 * np.sin(ang)],
                color="#ffe066", lw=3, solid_capstyle="round", alpha=0.85,
                zorder=2)
    ax.add_patch(Circle((cx, cy), 0.95, color="#ffd23f", zorder=3))

    # Rolling hills in front of the sun.
    x = np.linspace(0, 10, 400)
    hills = [
        (1.30 + 0.25 * np.sin(0.9 * x + 0.5) + 0.12 * np.sin(2.3 * x), "#7fb069", 4),
        (0.80 + 0.30 * np.sin(0.7 * x + 2.0) + 0.10 * np.sin(3.1 * x), "#5a8f4e", 5),
        (0.35 + 0.20 * np.sin(1.1 * x + 4.0), "#3d6b3a", 6),
    ]
    for y, color, z in hills:
        ax.fill_between(x, 0, y, color=color, zorder=z)

    # A few tiny flowers on the front hill.
    fx = rng.uniform(0.3, 9.7, 18)
    fy = 0.35 + 0.20 * np.sin(1.1 * fx + 4.0) - rng.uniform(0.05, 0.25, 18)
    ax.scatter(fx, fy, s=28, c=rng.choice(["#ff6f91", "#ffc75f", "#ffffff"], 18),
               edgecolors="none", zorder=7)

    # Two birds.
    for bx, by, s in [(7.3, 4.3, 0.22), (7.9, 4.6, 0.16)]:
        t = np.linspace(-1, 1, 50)
        ax.plot(bx + s * t, by + s * 0.5 * np.sqrt(np.abs(t)),
                color="#3a3a5c", lw=1.6, zorder=3)

    # A heart drawn with the classic parametric curve, floating above the sun.
    t = np.linspace(0, 2 * np.pi, 400)
    hx = 16 * np.sin(t) ** 3
    hy = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    k = 0.028
    ax.fill(cx + k * hx, 3.9 + k * hy, color="#ff4d6d", zorder=8)
    ax.plot(cx + k * hx, 3.9 + k * hy, color="white", lw=1.5, zorder=8)

    # The message.
    ax.text(5, 5.35, text, ha="center", va="center", fontsize=40,
            fontweight="bold", color="white", family="DejaVu Serif",
            zorder=9)
    ax.text(5, 4.6, subtitle, ha="center", va="center", fontsize=15,
            style="italic", color="white", alpha=0.95, zorder=9)

    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="Good morning, Mom!")
    p.add_argument("--subtitle", default="Wishing you a sunny, happy day ☀")
    p.add_argument("--out", default=str(Path(__file__).with_name("good_morning_mom.png")))
    a = p.parse_args()
    draw(a.text, a.subtitle, a.out)
