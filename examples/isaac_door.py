"""The door scene of moving_array.py built as a USD stage in Isaac Sim, heard by a microphone array on a moving prim.

Checks the Isaac Sim bridge (diffractroom.isaac) against the package alone:
1. the occupancy grid made by the occupancy-map generator from the PhysX collision boxes equals door_grid;
2. the microphone positions read from the stage follow the prim: a prim moved by the script before every update
   ("kinematic"), and a rigid body moved by the physics engine at 0.5 m/s ("physics"; its pose is also read from
   PhysX in every step and compared);
3. the blocks made by IsaacAudio during the physics steps equal those of an Auralizer of door_grid fed with the same
   positions and block lengths, sample by sample.

Run with the Python of Isaac Sim (6.0), headless, from this folder:
    python isaac_door.py [--experience app.kit] [--device cpu] [--distance 2.0]   -> output/isaac_door.json
With --experience isaac_headless.kit (USD, PhysX and the occupancy-map generator, no renderer) and
CUDA_VISIBLE_DEVICES="" it runs on the CPU alone.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--experience", default="", help="Kit experience file (default: that of SimulationApp)")
ap.add_argument("--device", default="cpu", help="device of the engine")
ap.add_argument("--distance", type=float, default=2.0, help="length of each drive (m)")
ap.add_argument("--extra", action="append", default=[], help="extra Kit argument, e.g. --/physics/cudaDevice=-1")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "extra_args": args.extra}, experience=args.experience)

import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffractroom import Auralizer, MicArray, Room  # noqa: E402
from diffractroom.isaac import IsaacAudio, _vec, room_from_stage  # noqa: E402
from scenes import MIC_Z, SRC_Z, door_grid, outdir  # noqa: E402

FS, SPEED, Y, X0, H = 16000, 0.5, 4.0, 7.0, 2.5
SRC = (3.0, 9.0, SRC_Z)
KW = dict(fs=FS, duration=0.1, tol=0.1, fmax=2000.0)
OFFSETS = MicArray.square((0.0, 0.0, MIC_Z)).positions          # in the frame of the robot prim
# walls of door_grid (cells of 0.2 m): the outer ring and the wall at y = 6.0-6.2 m with the door at x = 5.6-6.6 m
WALLS = [(0.0, 0.0, 12.4, 0.2), (0.0, 12.2, 12.4, 12.4), (0.0, 0.2, 0.2, 12.2), (12.2, 0.2, 12.4, 12.2),
         (0.2, 6.0, 5.6, 6.2), (6.6, 6.0, 12.2, 6.2)]


def build_stage():
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/World/physics").CreateGravityMagnitudeAttr(0.0)
    for k, (x0, y0, x1, y1) in enumerate(WALLS):
        cube = UsdGeom.Cube.Define(stage, "/World/walls/w%d" % k)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, H / 2))
        # 1 cm inside the cells: a face exactly on a cell boundary may mark the next cell or not (occupancy_from_stage)
        xf.AddScaleOp().Set(Gf.Vec3d(x1 - x0 - 0.02, y1 - y0 - 0.02, H))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    spk = UsdGeom.Xform.Define(stage, "/World/speaker")
    spk.AddTranslateOp().Set(Gf.Vec3d(*SRC))
    return stage


def add_robots(stage):
    """Two prims at (X0, Y): one moved by the script, one rigid body moved by the physics engine (no collider), added
    after the map so that the steps played for the map do not move the body (stopping the timeline does not reset
    it)."""
    robot = UsdGeom.Xform.Define(stage, "/World/robot")
    move = robot.AddTranslateOp()
    move.Set(Gf.Vec3d(X0, Y, 0.0))
    body = UsdGeom.Xform.Define(stage, "/World/robot_rb")
    body.AddTranslateOp().Set(Gf.Vec3d(X0, Y, 0.0))
    rb = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rb.CreateVelocityAttr(Gf.Vec3f(SPEED, 0.0, 0.0))
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(1.0)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    return move


def drive(room, ref, path, move=None):
    """One drive of the array on the prim at path: moved by the script (move given) or by the physics engine."""
    audio = IsaacAudio(room, path, OFFSETS, **KW)
    sig = np.random.default_rng(0).standard_normal(FS * 2)
    audio.add_source("noise", "/World/speaker", sig)
    p0 = audio.positions()
    physx = omni.physx.get_physx_interface()
    log, cmd = [], [X0]

    def record(block, t):
        if move is not None:
            pose = np.array([cmd[0], Y, 0.0])
        else:
            tr = physx.get_rigidbody_transformation(path)
            pose = np.array(_vec(tr["position"]), float)
        log.append((pose, audio.positions(), block))

    audio.on_block(record)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    t0 = time.time()
    while audio.time < args.distance / SPEED and audio.error is None:
        if move is not None:
            cmd[0] = X0 + SPEED * audio.time            # pose of the prim for the next physics steps
            move.Set(Gf.Vec3d(cmd[0], Y, 0.0))
        app.update()
    timeline.stop()
    audio.close()
    if audio.error is not None:
        raise audio.error
    el = time.time() - t0

    want = np.array([pose + OFFSETS for pose, _, _ in log])          # the robot prim is not rotated
    got = np.array([p for _, p, _ in log])
    aur = Auralizer(ref, **KW)
    aur.set_array(p0)
    aur.add_source("noise", SRC, sig)
    diff = 0.0
    for _, p, block in log:
        aur.set_array(p)
        diff = max(diff, float(np.abs(aur.step(block.shape[1]) - block).max()))
    xs = got[:, :, 0].mean(1)
    res = dict(seconds_simulated=audio.time, seconds=el, physics_steps=len(log),
               samples=sum(b.shape[1] for _, _, b in log), samples_expected=int(round(audio.time * FS)),
               x_from=float(xs[0]), x_to=float(xs[-1]), position_error_m=float(np.abs(got - want).max()),
               response_sets=audio.aur.computed, max_abs_difference=diff,
               peak=float(max(np.abs(b).max() for _, _, b in log)))
    if move is None:            # the stage holds the pose of the start of the step, PhysX that of its end
        res["position_error_vs_previous_step_m"] = float(np.abs(got[1:] - want[:-1]).max())
    return res


def main():
    stage = build_stage()
    for _ in range(3):
        app.update()
    out = {}
    t0 = time.time()
    room = room_from_stage((3.1, 3.1), H, cell=0.2, xi=18.0, preset="fast", device=args.device)
    ref = Room(door_grid(), cell=0.2, height=H, xi=18.0, preset="fast", device=args.device)
    occ, occ_ref = room.geometry.occ, ref.geometry.occ
    same = occ.shape == occ_ref.shape and bool(np.array_equal(occ, occ_ref))
    out["grid"] = dict(shape=list(occ.shape), origin=room.origin.tolist(), equal=same, seconds=time.time() - t0,
                       differing_cells=None if occ.shape != occ_ref.shape else int(np.sum(occ != occ_ref)))
    print("grid from the stage", occ.shape, "origin", room.origin, "equal to door_grid:", same, flush=True)
    move = add_robots(stage)
    for _ in range(3):
        app.update()
    out["physics"] = drive(room, ref, "/World/robot_rb")
    print("physics", out["physics"], flush=True)
    out["kinematic"] = drive(room, ref, "/World/robot", move)
    print("kinematic", out["kinematic"], flush=True)
    path = os.path.join(outdir(), "isaac_door.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)


try:
    main()
except Exception:                   # app.close() ends the process with status 0, so a failure leaves without it
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
app.close()
