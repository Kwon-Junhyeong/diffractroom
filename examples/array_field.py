"""Compare the image source method (ISM) and diffractroom at a doorway."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diffractroom import MicArray, Room, numba_available
from scenes import door_grid, outdir


def plot(x, y, source, array, paths, image, total, frequency, dest):
    """Draw both fields on the same scale and mark the direct paths at the array."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), width_ratios=[1, 1, .77], layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#cdd3d7")
    for ax, response, title in zip(axes[:2], [image, total], ["ISM", "diffractroom"]):
        level = 20 * np.log10(np.maximum(np.abs(response), 1e-3))
        mesh = ax.pcolormesh(x, y, level, shading="nearest", vmin=-45, vmax=0, cmap=cmap, rasterized=True)
        ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
        ax.set_title(f"{title} at {frequency:g} Hz", loc="left", fontsize=11)
        for p, label in [(source, "S"), (array.centre, "M")]:
            ax.scatter(*p[:2], s=25, color="white", edgecolors="black")
            ax.annotate(label, p[:2], (5, 4), textcoords="offset points", color="white", weight="bold",
                        bbox=dict(boxstyle="round,pad=.15", fc="#143041", ec="none", alpha=.85))
    fig.colorbar(mesh, ax=axes, location="bottom", pad=.07, shrink=.64, aspect=40,
                 label="Level relative to free field at 1 m (dB)", ticks=[-45, -30, -15, 0])

    ax = axes[2]
    ax.set_title("Direct path at the array", loc="left", fontsize=11)
    direct, = [p for p in paths if not p["events"]]
    offset = 100 * (array.positions[:, :2] - array.centre)
    sx, sy = source[:2]
    cx, cy = array.centre
    dy = np.array([-6., 6.])
    boundary = 100 * (sx - cx + (cy + dy / 100 - sy) * (5.6 - sx) / (6. - sy))
    ax.fill_betweenx(dy, -6, boundary, color="#e2eaee")
    ax.plot(boundary, dy, "--", lw=1, color="#415b69")
    for i, ((u, v), visible) in enumerate(zip(offset, direct["present"])):
        ax.scatter(u, v, s=65, color="#00766b" if visible else "white", edgecolor="#00766b")
        ax.annotate(f"M{i}", (u, v), (14 if visible else -14, 6), textcoords="offset points", ha="center")
    ax.set(aspect="equal", xlim=(-6, 6), ylim=(-6, 6), xlabel="x offset (cm)", ylabel="y offset (cm)")
    ax.text(-5.5, -1., "Blocked", fontsize=9, color="#334d5c")
    ax.text(1.1, 0., "Visible", fontsize=9, color="#00766b")
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"array_field.{ext}", dpi=180)
    plt.close(fig)


def main():
    room = Room(door_grid(), device="cpu", btm_kernel="numba" if numba_available() else "torch")
    source = (4.5, 4.5, 1.4)
    array = MicArray.square((6.775, 7.6, .2))
    paths = room.array_paths(source, array, lmax=8.)
    x = 2.5 + .2 * np.arange(36)
    y = 4.1 + .2 * np.arange(28)
    freqs = [250., 500., 750., 1000.]
    parts = room.transfer_grid(source, x, y, .2, freqs, lmax=8., components=True)
    plot(x, y, source, array, paths, parts["spec"][:, :, 1], sum(parts.values())[:, :, 1], freqs[1], Path(outdir()))


if __name__ == "__main__":
    main()
