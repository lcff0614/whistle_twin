import json
import math
import numpy as np
from pathlib import Path

from tmm_impedance import (
    BODY_KEY,
    F_MIN,
    F_MAX,
    N_FREQ,
    TRANSPOSE_SEMITONES,
    note_to_midi,
    note_to_freq,
    midi_to_note,
    cents_error,
    input_impedance_for_fingering,
    nearest_peak_to_target,
)

import tmm_impedance


JSON_PATH = Path("D_whistle_geometry.json")

FIRST_REGISTER = ["D4", "E4", "F#4", "G4", "A4", "B4", "C5", "C#5"]


def evaluate_factor(data, factor):
    tmm_impedance.TONEHOLE_ENDCORR_FACTOR = factor

    body = data[BODY_KEY]
    freqs = np.linspace(F_MIN, F_MAX, N_FREQ)

    errors = []

    for item in data["fingerings"]:
        json_note = item["note"]

        if json_note not in FIRST_REGISTER:
            continue

        fingering = item["closed_by_demakein_index"]
        target_f = note_to_freq(json_note, TRANSPOSE_SEMITONES)

        Z = input_impedance_for_fingering(body, fingering, freqs)
        Yabs = np.abs(1.0 / Z)

        peak_idx = nearest_peak_to_target(freqs, Yabs, target_f)

        if peak_idx is None:
            continue

        peak_f = freqs[peak_idx]
        err = cents_error(peak_f, target_f)
        errors.append(err)

    if not errors:
        return None

    errors = np.array(errors)

    return {
        "factor": factor,
        "mean_error": float(np.mean(errors)),
        "mean_abs_error": float(np.mean(np.abs(errors))),
        "max_abs_error": float(np.max(np.abs(errors))),
        "errors": errors.tolist()
    }


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    factors = np.linspace(1.5, 5.0, 15)

    print(f"{'factor':>8} {'mean':>10} {'mean_abs':>10} {'max_abs':>10}")
    print("-" * 44)

    best = None

    for factor in factors:
        result = evaluate_factor(data, factor)

        if result is None:
            continue

        print(
            f"{result['factor']:8.3f} "
            f"{result['mean_error']:10.1f} "
            f"{result['mean_abs_error']:10.1f} "
            f"{result['max_abs_error']:10.1f}"
        )

        if best is None or result["mean_abs_error"] < best["mean_abs_error"]:
            best = result

    print()
    print("Best:")
    print(best)


if __name__ == "__main__":
    main()