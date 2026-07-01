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

# 第一轮先排除 C natural，因为它是 cross fingering。
# 先把普通顺序指法压准。
FIT_NOTES = ["D4", "E4", "F#4", "G4", "A4", "B4", "C#5"]

# 后面单独检查 C5。
CHECK_NOTES = ["D4", "E4", "F#4", "G4", "A4", "B4", "C5", "C#5"]


def evaluate(data, head_mm, factor, notes):
    tmm_impedance.HEAD_ENDCORR_MM = float(head_mm)
    tmm_impedance.TONEHOLE_ENDCORR_FACTOR = float(factor)

    body = data[BODY_KEY]
    freqs = np.linspace(F_MIN, F_MAX, N_FREQ)

    errors = []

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
            return None

        peak_f = freqs[peak_idx]
        err = cents_error(peak_f, target_f)
        errors.append(err)

    errors = np.array(errors)

    return {
        "head_mm": float(head_mm),
        "factor": float(factor),
        "mean": float(np.mean(errors)),
        "mean_abs": float(np.mean(np.abs(errors))),
        "max_abs": float(np.max(np.abs(errors))),
        "errors": errors.tolist(),
    }


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    head_values = np.linspace(0.0, 20.0, 21)
    factor_values = np.linspace(1.5, 4.5, 13)

    best = None

    print(f"{'head/mm':>8} {'factor':>8} {'mean':>10} {'mean_abs':>10} {'max_abs':>10}")
    print("-" * 54)

    for head_mm in head_values:
        for factor in factor_values:
            result = evaluate(data, head_mm, factor, FIT_NOTES)

            if result is None:
                continue

            if best is None or result["mean_abs"] < best["mean_abs"]:
                best = result

            print(
                f"{result['head_mm']:8.2f} "
                f"{result['factor']:8.3f} "
                f"{result['mean']:10.1f} "
                f"{result['mean_abs']:10.1f} "
                f"{result['max_abs']:10.1f}"
            )

    print()
    print("Best on regular fingerings:")
    print(best)

    print()
    print("Check including C natural:")
    check = evaluate(data, best["head_mm"], best["factor"], CHECK_NOTES)
    print(check)


if __name__ == "__main__":
    main()