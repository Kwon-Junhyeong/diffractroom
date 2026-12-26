"""Compare path counts, transfer functions and diffuse tails with the stored float64 reference."""
import json
import os

import numpy as np
import pytest

from diffractroom import MicArray, Room, random_floorplan
from diffractroom.tail import tail_ir

REF = np.load(os.path.join(os.path.dirname(__file__), "data", "reference.npz"))
META = json.loads(str(REF["meta"]))
KINDS = ("spec", "d1", "d2", "d3")
RTOL = 1e-9          # relative to the largest |G| of the case
ENGINE = dict(fourth_order=False, third_order_far=3.0, third_order_pairs="face", close_triples=False)


def _room(case, **kw):
    name = case["name"]
    return Room(REF[name + "_occ"], cell=0.2, height=2.5, xi=case["xi"], preset=case["preset"], device="cpu",
                **dict(ENGINE, **case["overrides"]), **kw)


def max_rel_diff(case, parts):
    name = case["name"]
    reference = {k: REF[f"{name}_{k}"] for k in KINDS}
    for k, expected in reference.items():
        assert parts[k].shape == expected.shape, (name, k, parts[k].shape, expected.shape)
        assert np.isfinite(parts[k]).all(), (name, k)
    scale = np.max(np.abs(sum(reference.values())))
    return max(float(np.max(np.abs(parts[k] - reference[k]))) for k in KINDS) / scale


@pytest.mark.parametrize("k", KINDS)
def test_reference_rejects_nonfinite_component(k):
    case = META[0]
    parts = {s: REF[f"{case['name']}_{s}"] for s in KINDS}
    parts[k].flat[0] = np.nan
    with pytest.raises(AssertionError, match=k):
        max_rel_diff(case, parts)


@pytest.mark.parametrize("case", META, ids=[c["name"] for c in META])
def test_transfer_matches_reference(case):
    if case["overrides"].get("double_diffraction") != "utd":
        pytest.importorskip("torch")
    name = case["name"]
    room = _room(case)
    parts = room.transfer(REF[name + "_src"], MicArray(REF[name + "_mics"]), REF["freqs"], lmax=case["lmax"],
                          components=True)
    assert max_rel_diff(case, parts) < RTOL
    npaths = [[len(room.paths(REF[name + "_src"], m, near=REF[name + "_mics"][:, :2].mean(0)).get(k, []))
               for k in KINDS] for m in REF[name + "_mics"]]
    assert np.array_equal(np.array(npaths), REF[name + "_npaths"])


@pytest.mark.parametrize("case", [c for c in META if c["overrides"].get("double_diffraction") == "utd"],
                         ids=lambda c: c["name"])
def test_numpy_backend_matches_reference(case):
    name = case["name"]
    room = _room(case, backend="numpy")
    parts = room.transfer(REF[name + "_src"], MicArray(REF[name + "_mics"]), REF["freqs"], lmax=case["lmax"],
                          components=True)
    assert max_rel_diff(case, parts) < RTOL


def test_floorplan_generator_matches_reference():
    assert np.array_equal(random_floorplan(707), REF["random707_occ"])


def test_tail_matches_reference():
    mics = REF["tail_mics"]
    h = tail_ir(REF["random707_occ"], 0.2, 2.5, REF["tail_src"], [mics[:4], mics[4:]], 18.0, 16000.0, 3200,
                t_join=0.05, seed=3)
    ref = REF["tail"]
    assert np.max(np.abs(np.concatenate(h) - ref)) <= 1e-12 * np.max(np.abs(ref))
