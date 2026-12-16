"""Plot plan paths and their unfolded height profiles through a doorway."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diffractroom import Room
from scenes import door_grid, outdir


def main():
    room = Room(door_grid())
    source = (4.5, 4.5, 1.4)
    mic = (3., 7.6, .2)
    paths = room.path_geometry(source, mic, lmax=8., limit=3)
    left, low = room.corners.min(axis=0)
    right, high = room.corners.max(axis=0)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), gridspec_kw={"height_ratios": [2.2, 1]}, layout="constrained")
    fig.get_layout_engine().set(w_pad=.12, h_pad=.1)
    for i, path in enumerate(paths):
        plan, profile = axes[:, i]
        x, y, z = path["points"].T
        along = np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        plan.set(xlim=(2.4, 7.2), ylim=(4, 8.2), aspect="equal", xticks=range(3, 8), yticks=range(4, 9))
        for a, b in [(2.4, left), (right, 7.2)]:
            plan.fill_between([a, b], low, high, color="#dadfe3", edgecolor="#24384a")
        plan.set_title(f'({chr(97 + i)})  {path["length"]:.3f} m,  {1000 * path["delay"]:.2f} ms', loc="left", pad=9)
        plan.annotate("S", (x[0], y[0]), (-16, -3), textcoords="offset points")
        plan.annotate("M", (x[-1], y[-1]), (6, 3), textcoords="offset points")
        profile.set(xlim=(-.2, 7), ylim=(0, 2), xticks=range(7), yticks=[0, 1, 2])
        for ax, u, v in [(plan, x, y), (profile, along, z)]:
            ax.plot(u, v, color="#007970", lw=2)
            ax.scatter(u[[0, -1]], v[[0, -1]], color="#173650", s=30, zorder=3)
            for j, (kind, _) in enumerate(path["events"], 1):
                marker = "o" if kind == "corner" else "s"
                ax.scatter(u[j], v[j], marker=marker, color="#ce5400", s=32, edgecolor="white", lw=.6, zorder=4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
        profile.vlines(along[1:-1], 0., z[1:-1], color="#ce5400", lw=1, ls=":")
        plan.set_xlabel("x (m)")
        profile.set_xlabel("Distance along plan path (m)")
    axes[0, 0].set_ylabel("y (m)")
    axes[1, 0].set_ylabel("Height (m)")
    for ext in ("svg", "png"):
        fig.savefig(Path(outdir()) / f"path_geometry.{ext}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
