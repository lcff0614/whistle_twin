#!/usr/bin/env python3
import json
import pickle
import sys
from pathlib import Path


def f(x):
    return None if x is None else float(x)


def profile_points_from_labium(profile, L):
    """
    Demakein profile uses x=0 at foot, x=L at mouthpiece.
    This converts it to x=0 at labium/mouthpiece side.
    """
    pts = []

    for p, lo, hi in zip(profile.pos, profile.low, profile.high):
        p = float(p)
        lo = float(lo)
        hi = float(hi)

        pts.append({
            "x_from_foot_mm": p,
            "x_mm": L - p,
            "diameter_low_mm": lo,
            "diameter_high_mm": hi,
            "diameter_mm": 0.5 * (lo + hi),
            "radius_mm": 0.25 * (lo + hi)
        })

    pts.sort(key=lambda item: item["x_mm"])
    return pts


def bore_segments_from_points(points):
    segs = []

    for a, b in zip(points[:-1], points[1:]):
        segs.append({
            "x0_mm": a["x_mm"],
            "x1_mm": b["x_mm"],
            "diameter0_mm": a["diameter_mm"],
            "diameter1_mm": b["diameter_mm"],
            "radius0_mm": a["radius_mm"],
            "radius1_mm": b["radius_mm"],
            "area0_mm2": 3.141592653589793 * a["radius_mm"] ** 2,
            "area1_mm2": 3.141592653589793 * b["radius_mm"] ** 2
        })

    return segs


def extract_body(inst, label):
    L = float(inst.length)

    inner_points = profile_points_from_labium(inst.inner, L)
    outer_points = profile_points_from_labium(inst.outer, L)

    holes = []
    n_holes = len(inst.hole_diameters)

    for i in range(n_holes):
        x_outer_foot = float(inst.hole_positions[i])
        x_inner_foot = float(inst.inner_hole_positions[i])

        holes.append({
            "demakein_index": i,
            "note": "Demakein index 0 is the bottom / foot-most hole",
            "x_outer_from_foot_mm": x_outer_foot,
            "x_inner_from_foot_mm": x_inner_foot,
            "x_outer_from_labium_mm": L - x_outer_foot,
            "x_inner_from_labium_mm": L - x_inner_foot,
            "diameter_mm": float(inst.hole_diameters[i]),
            "radius_mm": 0.5 * float(inst.hole_diameters[i]),
            "chimney_height_mm": float(inst.hole_lengths[i]),
            "angle_deg": float(inst.hole_angles[i])
        })

    return {
        "label": label,
        "length_mm": L,
        "closed_top": bool(inst.closed_top),
        "inner_profile_points": inner_points,
        "outer_profile_points": outer_points,
        "main_bore_segments": bore_segments_from_points(inner_points),
        "toneholes": holes
    }


def extract_mouthpiece_initial_guess(designer):
    """
    This is not a full jet-drive calibration.
    It only extracts Demakein whistle-head default geometry as a starting guess.
    """
    maker = designer.get_whistle_maker()

    bore = float(maker.bore)
    outside = float(maker.outside)
    gap_width_ratio = float(maker.gap_width)
    gap_length_ratio = float(maker.gap_length)

    # From Demakein make_whistle.py:
    # gap_length = bore * gap_length
    # airway_ysize = bore * gap_width
    # airway_xsize = 2.0
    return {
        "source": "Demakein Make_whistle_head initial guess",
        "bore_diameter_mm": bore,
        "outside_diameter_mm": outside,
        "gap_width_ratio": gap_width_ratio,
        "gap_length_ratio": gap_length_ratio,

        "windway_height_h_mm_initial": 2.0,
        "windway_width_b_mm_initial": bore * gap_width_ratio,
        "flue_to_labium_W_mm_initial": bore * gap_length_ratio,

        "effective_gap_diameter_mm": float(maker.effective_gap_diameter()),
        "effective_gap_height_mm": float(maker.effective_gap_height()),

        "labium_offset_y0_mm_initial": 0.0,
        "comment": (
            "Use these as jet-drive initial values only. "
            "For real tone matching, h, W, b and y0 should be fitted or measured."
        )
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage:\n"
            "  python export_demakein_geometry.py D_whistle/data.pickle geometry.json"
        )

    pickle_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    with pickle_path.open("rb") as fp:
        designer = pickle.load(fp)

    # The unpatched instrument is the optimized body.
    inst_physical = designer.instrument

    # Demakein uses patch_instrument() for whistle acoustic tuning.
    # For first TMM reproduction, this patched version is usually the better baseline.
    inst_acoustic = designer.patch_instrument(inst_physical)

    geometry = {
        "schema": "whistle_geometry_v0",
        "unit": "mm",
        "source": {
            "tool": "Demakein",
            "input_pickle": str(pickle_path),
            "note": (
                "Demakein internal coordinate is x=0 at foot, x=length at mouthpiece. "
                "This JSON also provides x_from_labium coordinates."
            )
        },

        "coordinate_system": {
            "x_mm": "0 at labium / source side, positive toward foot end",
            "demakein_x_mm": "0 at foot end, length at mouthpiece",
            "conversion": "x_mm = length_mm - demakein_x_mm"
        },

        "body_physical_unpatched": extract_body(inst_physical, "physical_unpatched"),
        "body_acoustic_patched": extract_body(inst_acoustic, "acoustic_patched_used_by_demakein"),

        "mouthpiece_initial_guess": extract_mouthpiece_initial_guess(designer),

        "fingerings": [
            {
                "note": item[0],
                "closed_by_demakein_index": list(map(int, item[1])),
                "comment": "1 = closed, 0 = open, order is bottom/foot-most hole to top hole"
            }
            for item in designer.fingerings
        ]
    }

    out_path.write_text(
        json.dumps(geometry, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()