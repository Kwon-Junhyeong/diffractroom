"""Path search and diffraction settings for each preset."""
import math

import numpy as np

PARAMETERS = {
    "max_reflections": "wall reflections of a specular path",
    "diffraction_reflections": "wall reflections per leg of a diffraction path",
    "floor_ceiling_order": "order m of the floor/ceiling images (up to 2m + 1 reflections; 4m + 3 images per path "
                           "before the length cut), or None to omit floor and ceiling reflections",
    "double_diffraction": "'btm' (every corner pair by BTM), 'hybrid' (BTM for pairs along a shared face and pairs "
                          "closer than btm_near, UTD for the others), 'utd' (UTD only and no third or fourth order; no "
                          "PyTorch needed)",
    "btm_near": "hybrid: corner pairs with a middle leg shorter than this (m) use BTM",
    "third_order": "third-order diffraction through a close corner pair and a far corner",
    "third_order_reflections": "additional limit on wall reflections per leg of third- and fourth-order paths",
    "third_order_far": "shortest leg (m) to the far corner of a third-order path (and between the units of a "
                       "fourth-order path)",
    "fourth_order": "fourth-order diffraction: chains of a close pair with a second close pair (two doors) or with "
                    "two far corners (reflections per leg and spacing as for third order)",
    "shortest_fifth": "include the shortest path if it bends at five corners (two BTM pairs and one UTD corner)",
    "third_order_pairs": "close pairs of third and fourth order: 'face' (two corners sharing a face, a wall end or "
                         "door jamb) or 'close' (also two corners closer than third_order_far with a free leg between "
                         "them), or 'relative' (also accept a shorter gap to the next corner or pair if the gap "
                         "exceeds each pair's width)",
    "close_triples": "three corners in a row closer than third_order_far (both legs between them free) by "
                     "third-order BTM: alone (third order) and, with fourth_order, after or before a far corner",
    "btm_span": "half length (m) of the BTM edge integration around the stationary points",
    "btm_ppw": "BTM edge grid points per wavelength at the highest frequency",
    "btm_margin": "BTM integration points arriving up to this far (m) after the last path are summed",
    "max_length": "longest 3D path kept and plan path searched (m) when lmax is not given; Room.rir stops at "
                  "c * duration if that is shorter",
}

PRESETS = {
    "fast": dict(max_reflections=4, diffraction_reflections=3, floor_ceiling_order=2, double_diffraction="hybrid",
                 btm_near=3.0, third_order=True, third_order_reflections=1, third_order_far=1.5, fourth_order=True,
                 third_order_pairs="close", close_triples=False, btm_span=2.0, btm_ppw=8.5, btm_margin=3.0,
                 max_length=16.0, shortest_fifth=False),
    "quick": dict(max_reflections=4, diffraction_reflections=3, floor_ceiling_order=2, double_diffraction="hybrid",
                  btm_near=3.0, third_order=True, third_order_reflections=1, third_order_far=3.0, fourth_order=False,
                  third_order_pairs="face", close_triples=False, btm_span=2.0, btm_ppw=8.5, btm_margin=3.0,
                  max_length=16.0, shortest_fifth=False),
    "accurate": dict(max_reflections=6, diffraction_reflections=3, floor_ceiling_order=4, double_diffraction="btm",
                     btm_near=3.0, third_order=True, third_order_reflections=1, third_order_far=1.5,
                     fourth_order=True, third_order_pairs="close", close_triples=False, btm_span=4.0, btm_ppw=8.5,
                     btm_margin=3.0, max_length=16.0, shortest_fifth=False),
}


def resolve(preset="fast", **overrides):
    """Parameters of a preset with overrides applied: dict. Unknown names raise a ValueError."""
    if preset not in PRESETS:
        raise ValueError("unknown preset %r (choose from %s)" % (preset, ", ".join(PRESETS)))
    bad = sorted(set(overrides) - set(PARAMETERS))
    if bad:
        raise ValueError("unknown parameter(s): %s" % ", ".join(bad))
    p = dict(PRESETS[preset], **overrides)
    if p["double_diffraction"] not in ("btm", "hybrid", "utd"):
        raise ValueError("double_diffraction must be 'btm', 'hybrid' or 'utd'")
    if p["third_order_pairs"] not in ("face", "close", "relative"):
        raise ValueError("third_order_pairs must be 'face', 'close' or 'relative'")
    if not isinstance(p["shortest_fifth"], bool):
        raise ValueError("shortest_fifth must be a boolean")
    if p["shortest_fifth"] and p["double_diffraction"] == "utd":
        raise ValueError("shortest_fifth requires double_diffraction='btm' or 'hybrid'")
    p["floor_ceiling_order"] = _image_order(p["floor_ceiling_order"])
    for k in ("max_reflections", "diffraction_reflections", "third_order_reflections"):
        if not (_number(k, p[k]) >= 0 and float(p[k]).is_integer()):
            raise ValueError("%s must be a whole number, 0 or more" % k)
    for k in ("btm_span", "btm_ppw", "max_length"):
        if not (0 < _number(k, p[k]) < math.inf):
            raise ValueError("%s must be a finite positive number" % k)
    for k in ("btm_near", "btm_margin", "third_order_far"):
        if not _number(k, p[k]) >= 0:
            raise ValueError("%s must be 0 or more" % k)
    return p


def _image_order(value, name="floor_ceiling_order"):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not (_number(name, value) >= 0 and float(value).is_integer()):
        raise ValueError("%s must be a nonnegative integer or None to omit floor and ceiling reflections" % name)
    return int(value)


def _number(name, v):
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number" % name) from None


def model_kwargs(p):
    """Keyword arguments of model.Model for the parameters p (see resolve)."""
    mode = p["double_diffraction"]
    return dict(max_order=int(p["max_reflections"]), max_order_diff=int(p["diffraction_reflections"]),
                max_len=float(p["max_length"]), mz=p["floor_ceiling_order"], btm=mode != "utd",
                btm_near=math.inf if mode == "btm" else float(p["btm_near"]), btm_span=float(p["btm_span"]),
                btm_ppw=float(p["btm_ppw"]), btm_margin=float(p["btm_margin"]), order3=bool(p["third_order"]),
                mod3=int(p["third_order_reflections"]), d3_far=float(p["third_order_far"]),
                order4=bool(p["fourth_order"]), triples=bool(p["close_triples"]), pairs=p["third_order_pairs"],
                shortest_fifth=p["shortest_fifth"])
