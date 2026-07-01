import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# TONEHOLE_ENDCORR_FACTOR =3.75
# HEAD_ENDCORR_MM = 0.0
# CLOSED_TONEHOLE_ENDCORR_FACTOR = 0.6

HEAD_ENDCORR_MM = 0.0
TONEHOLE_ENDCORR_FACTOR = 2.75
CLOSED_TONEHOLE_ENDCORR_FACTOR = 0.3

JSON_PATH = Path("D_whistle_geometry.json")

BODY_KEY = "body_acoustic_patched"

RHO = 1.204
C = 343.0

F_MIN = 200.0
F_MAX = 2500.0
N_FREQ = 5000

TRANSPOSE_SEMITONES = 12


NOTE_TO_MIDI = {
    "C": 0,
    "C#": 1,
    "D": 2,
    "D#": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "G": 7,
    "G#": 8,
    "A": 9,
    "A#": 10,
    "B": 11,
}


def note_to_midi(note):
    if len(note) >= 2 and note[1] == "#":
        name = note[:2]
        octave = int(note[2:])
    else:
        name = note[:1]
        octave = int(note[1:])

    return 12 * (octave + 1) + NOTE_TO_MIDI[name]


def midi_to_note(midi):
    names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B"
    ]
    name = names[midi % 12]
    octave = midi // 12 - 1
    return f"{name}{octave}"


def note_to_freq(note, transpose=0):
    midi = note_to_midi(note) + transpose
    return 440.0 * 2 ** ((midi - 69) / 12)


def cents_error(f, f_ref):
    return 1200.0 * math.log2(f / f_ref)


def interp_radius_m(body, x_mm):
    """
    Linear interpolation of bore radius.
    x_mm is measured from labium toward foot.
    """
    pts = sorted(body["inner_profile_points"], key=lambda p: p["x_mm"])
    xs = np.array([p["x_mm"] for p in pts])
    rs = np.array([0.5 * p["diameter_mm"] for p in pts])

    r_mm = np.interp(x_mm, xs, rs)
    return r_mm / 1000.0


def segment_input_impedance(Z_load, f, length_m, radius_m):
    """
    Lossless cylindrical tube segment.
    Computes input impedance looking into a tube segment terminated by Z_load.
    """
    if length_m <= 0:
        return Z_load

    omega = 2 * np.pi * f
    k = omega / C
    S = np.pi * radius_m ** 2
    Z0 = RHO * C / S

    tan_kl = np.tan(k * length_m)

    return Z0 * (Z_load + 1j * Z0 * tan_kl) / (Z0 + 1j * Z_load * tan_kl)


def radiation_impedance_unflanged(f, radius_m):
    """
    Simple low-ka radiation impedance for an unflanged circular opening.
    This is only a first approximation.

    Z_rad = rho c / S * [R + jX]
    R ≈ (ka)^2 / 4
    X ≈ 0.6133 ka
    """
    omega = 2 * np.pi * f
    k = omega / C
    a = radius_m
    S = np.pi * a ** 2

    ka = k * a

    R = 0.25 * ka ** 2
    X = 0.6133 * ka

    return (RHO * C / S) * (R + 1j * X)


def open_tonehole_admittance(f, hole):
    omega = 2 * np.pi * f

    a = hole["radius_mm"] / 1000.0
    S = np.pi * a ** 2

    chimney = hole["chimney_height_mm"] / 1000.0

    l_eff = chimney + TONEHOLE_ENDCORR_FACTOR * a

    Z_inertance = 1j * omega * RHO * l_eff / S
    Z_rad = radiation_impedance_unflanged(f, a)

    Z_hole = Z_inertance + Z_rad

    return 1.0 / Z_hole

def closed_tonehole_admittance(f, hole):
    """
    Closed tonehole as a closed side branch.

    Z_closed = -j Zc cot(k Lc)
    Y_closed = 1 / Z_closed

    Low-frequency effect:
    mostly a small compliance, important for cross fingering.
    """
    a = hole["radius_mm"] / 1000.0
    S = np.pi * a ** 2

    chimney = hole["chimney_height_mm"] / 1000.0
    Lc = chimney + CLOSED_TONEHOLE_ENDCORR_FACTOR * a

    if Lc <= 0:
        return 0.0 + 0.0j

    omega = 2 * np.pi * f
    k = omega / C
    Zc = RHO * C / S

    Z_closed = -1j * Zc / np.tan(k * Lc)

    return 1.0 / Z_closed

def build_nodes(body):
    """
    Nodes include:
    - source end x = 0
    - bore profile points
    - tonehole positions
    - foot end x = length
    """
    xs = set()

    xs.add(0.0)
    xs.add(float(body["length_mm"]))

    for p in body["inner_profile_points"]:
        xs.add(float(p["x_mm"]))

    for h in body["toneholes"]:
        xs.add(float(h["x_inner_from_labium_mm"]))

    return sorted(xs)


def hole_at_node(body, x_mm, tol=1e-6):
    holes = []
    for h in body["toneholes"]:
        hx = float(h["x_inner_from_labium_mm"])
        if abs(hx - x_mm) < tol:
            holes.append(h)
    return holes


def fingering_closed_map(fingering):
    """
    Demakein fingering order:
    index 0 = foot-most hole
    index 5 = labium-most hole

    value:
    1 = closed
    0 = open
    """
    return {
        idx: int(closed)
        for idx, closed in enumerate(fingering)
    }

def input_impedance_for_fingering(body, fingering, freqs):
    """
    Compute input impedance at labium side.
    """
    nodes = build_nodes(body)
    closed_map = fingering_closed_map(fingering)

    Z_in = np.zeros_like(freqs, dtype=np.complex128)

    for i, f in enumerate(freqs):
        # Foot radiation load
        L_mm = body["length_mm"]
        r_foot = interp_radius_m(body, L_mm)
        Z = radiation_impedance_unflanged(f, r_foot)

        # March from foot to labium
        for right_idx in range(len(nodes) - 1, 0, -1):
            x_right = nodes[right_idx]
            x_left = nodes[right_idx - 1]

            length_m = (x_right - x_left) / 1000.0
            x_mid = 0.5 * (x_left + x_right)
            r_mid = interp_radius_m(body, x_mid)

            # Propagate through bore segment
            Z = segment_input_impedance(Z, f, length_m, r_mid)

            # Apply shunt tonehole at x_left, if any
            holes_here = hole_at_node(body, x_left)

            if holes_here:
                Y_total = 1.0 / Z

                for h in holes_here:
                    idx = h["demakein_index"]
                    closed = closed_map[idx]

                    if closed == 0:
                        Y_total += open_tonehole_admittance(f, h)
                    else:
                        Y_total += closed_tonehole_admittance(f, h)

                Z = 1.0 / Y_total

        # Empirical source/head-side acoustic length correction
        if HEAD_ENDCORR_MM > 0:
            r_head = interp_radius_m(body, 0.0)
            Z = segment_input_impedance(
                Z,
                f,
                HEAD_ENDCORR_MM / 1000.0,
                r_head
            )

        Z_in[i] = Z

    return Z_in


def find_local_peaks(x, y):
    """
    Simple local-maximum detector.
    """
    peaks = []

    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] > y[i + 1]:
            peaks.append(i)

    return np.array(peaks, dtype=int)


def nearest_peak_to_target(freqs, Yabs, target_f, search_ratio=0.45):
    """
    Find local admittance peak near target frequency.
    """
    peaks = find_local_peaks(freqs, Yabs)

    if len(peaks) == 0:
        return None

    low = target_f * (1.0 - search_ratio)
    high = target_f * (1.0 + search_ratio)

    candidates = [
        idx for idx in peaks
        if low <= freqs[idx] <= high
    ]

    if not candidates:
        return None

    best = min(candidates, key=lambda idx: abs(freqs[idx] - target_f))
    return best


def analyze_fingerings(data):
    body = data[BODY_KEY]
    freqs = np.linspace(F_MIN, F_MAX, N_FREQ)

    print(f"Using body: {BODY_KEY}")
    print(f"Frequency range: {F_MIN:.0f}–{F_MAX:.0f} Hz")
    print(f"Target transpose: +{TRANSPOSE_SEMITONES} semitones")
    print()
    print(
        f"{'json_note':<8} "
        f"{'target':<8} "
        f"{'target/Hz':>10} "
        f"{'peak/Hz':>10} "
        f"{'err/cent':>10} "
        f"{'peak|Y|':>12}"
    )
    print("-" * 72)

    results = []

    for item in data["fingerings"]:
        json_note = item["note"]
        fingering = item["closed_by_demakein_index"]

        midi = note_to_midi(json_note) + TRANSPOSE_SEMITONES
        target_note = midi_to_note(midi)
        target_f = note_to_freq(json_note, TRANSPOSE_SEMITONES)

        Z = input_impedance_for_fingering(body, fingering, freqs)
        Y = 1.0 / Z
        Yabs = np.abs(Y)

        peak_idx = nearest_peak_to_target(freqs, Yabs, target_f)

        if peak_idx is None:
            print(
                f"{json_note:<8} "
                f"{target_note:<8} "
                f"{target_f:10.2f} "
                f"{'none':>10} "
                f"{'none':>10} "
                f"{'none':>12}"
            )
            continue

        peak_f = freqs[peak_idx]
        err = cents_error(peak_f, target_f)

        print(
            f"{json_note:<8} "
            f"{target_note:<8} "
            f"{target_f:10.2f} "
            f"{peak_f:10.2f} "
            f"{err:10.1f} "
            f"{Yabs[peak_idx]:12.4e}"
        )

        results.append({
            "json_note": json_note,
            "target_note": target_note,
            "target_f": target_f,
            "peak_f": peak_f,
            "err_cents": err,
            "Yabs": Yabs,
            "fingering": fingering
        })

    return freqs, results


def plot_selected(data, freqs, results):
    """
    Plot admittance magnitude for first-register notes.
    """
    selected = [
        "D4", "E4", "F#4", "G4", "A4", "B4", "C5", "C#5"
    ]

    plt.figure(figsize=(12, 6))

    for r in results:
        if r["json_note"] not in selected:
            continue

        Yabs = r["Yabs"]
        Ynorm = Yabs / np.max(Yabs)

        plt.plot(
            freqs,
            Ynorm,
            label=f"{r['json_note']} → {r['target_note']}"
        )

        plt.axvline(
            r["target_f"],
            linestyle="--",
            linewidth=0.7
        )

    plt.title("Input admittance magnitude, simplified TMM")
    plt.xlabel("frequency / Hz")
    plt.ylabel("normalized |Yin|")
    plt.grid(True)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig("tmm_admittance_first_register.png", dpi=200)
    plt.show()


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    freqs, results = analyze_fingerings(data)

    plot_selected(data, freqs, results)


if __name__ == "__main__":
    main()