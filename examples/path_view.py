"""Save a doorway path and draw two views from its coordinates."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diffractroom import Room
from diffractroom.plot import PathView, project
from scenes import door_grid, outdir


def main():
    room = Room(door_grid())
    path = room.path_geometry((4.5, 4.5, 1.4), (3., 7.6, .2), lmax=8., limit=1)[0]
    folder = Path(outdir())
    PathView(room, path).save(folder / "door.npz")
    view = PathView.load(folder / "door.npz")

    fig, (plan, cutaway) = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    view.draw(plan)
    xy = view.points[0, :, :2]
    plan.scatter(*xy[1:-1].T, s=15, color="#263944", zorder=3)
    plan.set(xlim=(2.4, 7.2), ylim=(4., 8.2), xlabel="x (m)", ylabel="y (m)")
    plan.spines[["top", "right"]].set_visible(False)

    tops = np.full(len(view.walls), view.height)
    tops[view.walls[:, :, 1].min(axis=1) <= xy[2, 1]] = .15
    camera = dict(yaw=25, elevation=46)
    view.draw(cutaway, cut=tops, **camera)
    for i, label, marker in [(0, "Source", "o"), (-1, "Microphone", "s")]:
        point = view.points[0, i]
        x, y = project(point, **camera)
        foot = project([*point[:2], 0.], **camera)
        cutaway.plot([x, foot[0]], [y, foot[1]], lw=.8, color="#586166")
        for ax, pos in [(plan, xy[i]), (cutaway, (x, y))]:
            ax.scatter(*pos, marker=marker, s=25, color="#173650", zorder=4)
        plan.annotate(label, xy[i], xytext=(7, -4 if i == 0 else 4), textcoords="offset points", fontsize=9)
        offset = (14, -32) if i == 0 else (14, 12)
        cutaway.annotate(f"{label}\n{point[2]:.1f} m", (x, y), xytext=offset, textcoords="offset points",
                         va="center", fontsize=9, arrowprops=dict(arrowstyle="-", color="#586166", lw=.7,
                                                                  connectionstyle="angle,angleA=0,angleB=90"))
    cutaway.set_axis_off()
    plan.set_title("Doorway", loc="left", fontsize=10)
    cutaway.set_title("Height above the floor", loc="left", fontsize=10)
    for ext in ("pdf", "svg"):
        fig.savefig(folder / f"door.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
