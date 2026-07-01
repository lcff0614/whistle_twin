import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.signal import find_peaks
except ImportError as exc:
    raise SystemExit(
        "scipy is required. Install it with:\n"
        "  pip install scipy"
    ) from exc


import tmm_impedance

from tmm_impedance import (
    BODY_KEY,
    TRANSPOSE_SEMITONES,
    note_to_midi,
    midi_to_note,
    note_to_freq,
    input_impedance_for_fingering,
)


JSON_PATH = Path("D_whistle_geometry.json")

OUT_DIR = Path("modal_fits")
OUT_DIR.mkdir(exist_ok=True)

# Wider than pitch-check range because tone color needs higher modes.
F_MIN = 100.0
F_MAX = 5000.0
N_FREQ = 30000

# Keep only strongest / most useful modes.
MAX_MODES = 10

# Peak picking parameters.
MIN_PEAK_DISTANCE_HZ = 80.0
MIN_PROMINENCE_REL = 0.005

# If half-power bandwidth cannot be estimated, use this Q.
DEFAULT_Q = 35.0


def cents_error(f, f_ref):
    return 1200.0 * math.log2(f / f_ref)


def compute_yin(body, fingering, freqs):
    """
    Compute input admittance Yin(f) from current TMM.
    """
    Z = input_impedance_for_fingering(body, fingering, freqs)
    Y = 1.0 / Z
    return Y


def estimate_half_power_sigma(freqs, Yabs, peak_idx):
    """
    Estimate modal damping sigma from half-power bandwidth.

    For a resonant peak:
        Q ≈ f0 / bandwidth
        sigma ≈ omega0 / (2Q) = pi * bandwidth
    """
    peak = Yabs[peak_idx]
    target = peak / np.sqrt(2.0)

    # Search left
    left = peak_idx
    while left > 0 and Yabs[left] > target:
        left -= 1

    # Search right
    right = peak_idx
    while right < len(Yabs) - 1 and Yabs[right] > target:
        right += 1

    f0 = freqs[peak_idx]

    if left <= 0 or right >= len(Yabs) - 1:
        omega0 = 2 * np.pi * f0
        return omega0 / (2.0 * DEFAULT_Q)

    f_left = freqs[left]
    f_right = freqs[right]

    bandwidth = max(f_right - f_left, 1.0)

    sigma = np.pi * bandwidth
    return sigma


def pick_modal_peaks(freqs, Y):
    """
    Pick resonance peaks from |Yin|.
    """
    Yabs = np.abs(Y)

    df = freqs[1] - freqs[0]
    distance_bins = max(1, int(MIN_PEAK_DISTANCE_HZ / df))

    prominence = MIN_PROMINENCE_REL * np.max(Yabs)

    peaks, props = find_peaks(
        Yabs,
        distance=distance_bins,
        prominence=prominence,
    )

    if len(peaks) == 0:
        return []

    # Rank by peak strength, then keep low-to-high frequency order.
    ranked = sorted(peaks, key=lambda idx: Yabs[idx], reverse=True)
    selected = sorted(ranked[:MAX_MODES], key=lambda idx: freqs[idx])

    modes = []

    for idx in selected:
        f0 = freqs[idx]
        omega0 = 2.0 * np.pi * f0
        sigma = estimate_half_power_sigma(freqs, Yabs, idx)

        modes.append({
            "peak_idx": int(idx),
            "f_hz": float(f0),
            "omega_rad_s": float(omega0),
            "sigma_rad_s": float(sigma),
            "Q": float(omega0 / (2.0 * sigma)),
            "peak_abs_Y": float(Yabs[idx]),
        })

    return modes


def build_modal_design_matrix(freqs, modes, include_direct=True):
    """
    Fit model:

        Y(s) ≈ sum_n [
            r_n / (s - p_n) + conj(r_n) / (s - conj(p_n))
        ] + d0

    where:
        s = j omega
        p_n = -sigma_n + j omega_n
        r_n = a_n + j b_n

    Unknowns are real:
        a_1, b_1, a_2, b_2, ..., Re(d0), Im(d0)

    This keeps pole pairs physically real-valued in the time domain.
    """
    s = 1j * 2.0 * np.pi * freqs

    columns = []

    for m in modes:
        sigma = m["sigma_rad_s"]
        omega = m["omega_rad_s"]

        p_plus = -sigma + 1j * omega
        p_minus = -sigma - 1j * omega

        g_plus = 1.0 / (s - p_plus)
        g_minus = 1.0 / (s - p_minus)

        # r = a + j b, conj(r) = a - j b
        # term = a*(g+ + g-) + b*j*(g+ - g-)
        col_a = g_plus + g_minus
        col_b = 1j * (g_plus - g_minus)

        columns.append(col_a)
        columns.append(col_b)

    if include_direct:
        # complex constant d0 = c + j d
        columns.append(np.ones_like(s))
        columns.append(1j * np.ones_like(s))

    A_complex = np.column_stack(columns)

    return A_complex


def solve_real_least_squares(A_complex, Y):
    """
    Solve complex least squares with real coefficients by stacking
    real and imaginary parts.
    """
    A_real = np.vstack([
        A_complex.real,
        A_complex.imag,
    ])

    y_real = np.concatenate([
        Y.real,
        Y.imag,
    ])

    coeffs, *_ = np.linalg.lstsq(A_real, y_real, rcond=None)

    return coeffs


def reconstruct_from_fit(freqs, modes, coeffs, include_direct=True):
    A = build_modal_design_matrix(freqs, modes, include_direct=include_direct)
    Y_fit = A @ coeffs
    return Y_fit


def attach_residues_to_modes(modes, coeffs, include_direct=True):
    result_modes = []

    for i, m in enumerate(modes):
        a = coeffs[2 * i]
        b = coeffs[2 * i + 1]

        r = a + 1j * b

        mm = dict(m)
        mm["residue_re"] = float(r.real)
        mm["residue_im"] = float(r.imag)
        mm["pole_re"] = float(-m["sigma_rad_s"])
        mm["pole_im"] = float(m["omega_rad_s"])

        result_modes.append(mm)

    direct = {
        "d0_re": 0.0,
        "d0_im": 0.0,
    }

    if include_direct:
        n = 2 * len(modes)
        direct["d0_re"] = float(coeffs[n])
        direct["d0_im"] = float(coeffs[n + 1])

    return result_modes, direct


def fit_modes_for_fingering(body, note, target_note, target_f, fingering):
    freqs = np.linspace(F_MIN, F_MAX, N_FREQ)

    Y = compute_yin(body, fingering, freqs)
    modes = pick_modal_peaks(freqs, Y)

    if not modes:
        raise RuntimeError(f"No modal peaks found for {note}")

    A = build_modal_design_matrix(freqs, modes, include_direct=True)
    coeffs = solve_real_least_squares(A, Y)
    Y_fit = reconstruct_from_fit(freqs, modes, coeffs, include_direct=True)

    modes_with_residues, direct = attach_residues_to_modes(
        modes,
        coeffs,
        include_direct=True,
    )

    # Find nearest mode to target
    nearest = min(
        modes_with_residues,
        key=lambda m: abs(m["f_hz"] - target_f)
    )

    fit_info = {
        "json_note": note,
        "target_note": target_note,
        "target_f_hz": float(target_f),
        "nearest_mode_f_hz": float(nearest["f_hz"]),
        "nearest_mode_error_cents": float(cents_error(nearest["f_hz"], target_f)),
        "body_key": BODY_KEY,
        "f_min_hz": F_MIN,
        "f_max_hz": F_MAX,
        "n_freq": N_FREQ,
        "modes": modes_with_residues,
        "direct": direct,
    }

    return freqs, Y, Y_fit, fit_info


def save_fit(note, freqs, Y, Y_fit, fit_info):
    safe_note = note.replace("#", "sharp")

    npz_path = OUT_DIR / f"{safe_note}_modal_fit.npz"
    json_path = OUT_DIR / f"{safe_note}_modes.json"
    png_path = OUT_DIR / f"{safe_note}_modal_fit.png"

    np.savez(
        npz_path,
        freqs=freqs,
        Yin=Y,
        Yin_fit=Y_fit,
    )

    json_path.write_text(
        json.dumps(fit_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plt.figure(figsize=(12, 5))

    plt.plot(freqs, np.abs(Y), label="TMM |Yin|")
    plt.plot(freqs, np.abs(Y_fit), linestyle="--", label="modal fit |Yin|")

    for m in fit_info["modes"]:
        plt.axvline(m["f_hz"], linewidth=0.6, alpha=0.5)

    plt.axvline(
        fit_info["target_f_hz"],
        linestyle=":",
        linewidth=1.2,
        label=f"target {fit_info['target_note']}",
    )

    plt.title(
        f"{fit_info['json_note']} → {fit_info['target_note']}: "
        f"modal fit"
    )
    plt.xlabel("frequency / Hz")
    plt.ylabel("|Yin|")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    return npz_path, json_path, png_path


def print_summary_row(fit_info):
    modes = fit_info["modes"]

    nearest_f = fit_info["nearest_mode_f_hz"]
    err = fit_info["nearest_mode_error_cents"]

    print(
        f"{fit_info['json_note']:<8} "
        f"{fit_info['target_note']:<8} "
        f"{fit_info['target_f_hz']:10.2f} "
        f"{nearest_f:10.2f} "
        f"{err:10.1f} "
        f"{len(modes):8d}"
    )


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    body = data[BODY_KEY]

    # First register first. Later you can include D5/E5/... overblown notes.
    notes_to_fit = [
        "D4", "E4", "F#4", "G4",
        "A4", "B4", "C5", "C#5",
    ]

    summaries = []

    print(f"Using body: {BODY_KEY}")
    print(f"TMM parameters:")
    print(f"  TONEHOLE_ENDCORR_FACTOR = {tmm_impedance.TONEHOLE_ENDCORR_FACTOR}")
    print(f"  HEAD_ENDCORR_MM = {tmm_impedance.HEAD_ENDCORR_MM}")
    print(f"  CLOSED_TONEHOLE_ENDCORR_FACTOR = {tmm_impedance.CLOSED_TONEHOLE_ENDCORR_FACTOR}")
    print()
    print(
        f"{'json':<8} "
        f"{'target':<8} "
        f"{'target/Hz':>10} "
        f"{'mode/Hz':>10} "
        f"{'err/cent':>10} "
        f"{'n_modes':>8}"
    )
    print("-" * 68)

    for item in data["fingerings"]:
        note = item["note"]

        if note not in notes_to_fit:
            continue

        fingering = item["closed_by_demakein_index"]

        midi = note_to_midi(note) + TRANSPOSE_SEMITONES
        target_note = midi_to_note(midi)
        target_f = note_to_freq(note, TRANSPOSE_SEMITONES)

        freqs, Y, Y_fit, fit_info = fit_modes_for_fingering(
            body=body,
            note=note,
            target_note=target_note,
            target_f=target_f,
            fingering=fingering,
        )

        save_fit(note, freqs, Y, Y_fit, fit_info)

        summaries.append(fit_info)
        print_summary_row(fit_info)

    summary_path = OUT_DIR / "modal_fit_summary.json"
    summary_path.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print(f"Wrote output to: {OUT_DIR}")


if __name__ == "__main__":
    main()