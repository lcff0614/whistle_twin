import json
import numpy as np
from pathlib import Path

import tmm_impedance

from tmm_impedance import (
    BODY_KEY,
    F_MIN,
    F_MAX,
    N_FREQ,
    TRANSPOSE_SEMITONES,
    note_to_freq,
    cents_error,
    input_impedance_for_fingering,
    nearest_peak_to_target,
)


JSON_PATH = Path("D_whistle_geometry.json")

TONEHOLE_ENDCORR_FACTOR_FIXED = 2.75
HEAD_ENDCORR_MM_FIXED = 0.0

CHECK_NOTES = ["D4", "E4", "F#4", "G4", "A4", "B4", "C5", "C#5"]
CROSS_NOTES = ["C5", "C#5"]


def evaluate(data, closed_factor, notes):
    tmm_impedance.HEAD_ENDCORR_MM = HEAD_ENDCORR_MM_FIXED
    tmm_impedance.TONEHOLE_ENDCORR_FACTOR = TONEHOLE_ENDCORR_FACTOR_FIXED
    tmm_impedance.CLOSED_TONEHOLE_ENDCORR_FACTOR = float(closed_factor)

    body = data[BODY_KEY]
    freqs = np.linspace(F_MIN, F_MAX, N_FREQ)

    errors = {}

    for item in data["fingerings"]:
        note = item["note"]

        if note not in notes:
            continue

        fingering = item["closed_by_demakein_index"]
        target_f = note_to_freq(note, TRANSPOSE_SEMITONES)

        Z = input_impedance_for_fingering(body, fingering, freqs)
        Yabs = np.abs(1.0 / Z)

        peak_idx = nearest_peak_to_target(freqs, Yabs, target_f)

        if peak_idx is None:
            errors[note] = None
            continue

        peak_f = freqs[peak_idx]
        err = cents_error(peak_f, target_f)
        errors[note] = float(err)

    valid = np.array([e for e in errors.values() if e is not None])

    return {
        "closed_factor": float(closed_factor),
        "mean_abs": float(np.mean(np.abs(valid))),
        "max_abs": float(np.max(np.abs(valid))),
        "errors": errors
    }


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    factors = np.linspace(0.0, 2.0, 21)

    best_all = None
    best_cross = None

    print(f"{'closed':>8} {'mean_abs_all':>14} {'max_abs_all':>12} {'C_err':>10} {'C#_err':>10}")
    print("-" * 64)

    for factor in factors:
        result_all = evaluate(data, factor, CHECK_NOTES)
        result_cross = evaluate(data, factor, CROSS_NOTES)

        c_err = result_all["errors"].get("C5")
        cs_err = result_all["errors"].get("C#5")

        print(
            f"{factor:8.3f} "
            f"{result_all['mean_abs']:14.1f} "
            f"{result_all['max_abs']:12.1f} "
            f"{c_err:10.1f} "
            f"{cs_err:10.1f}"
        )

        if best_all is None or result_all["mean_abs"] < best_all["mean_abs"]:
            best_all = result_all

        if best_cross is None or result_cross["mean_abs"] < best_cross["mean_abs"]:
            best_cross = result_cross

    print()
    print("Best overall:")
    print(best_all)

    print()
    print("Best on C/C# only:")
    print(best_cross)


if __name__ == "__main__":
    main()