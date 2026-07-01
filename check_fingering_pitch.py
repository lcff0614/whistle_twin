import json
import math
from pathlib import Path


JSON_PATH = Path("D_whistle_geometry.json")

C = 343.0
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


def note_to_freq(note, transpose=0):
    if len(note) >= 2 and note[1] == "#":
        name = note[:2]
        octave = int(note[2:])
    else:
        name = note[:1]
        octave = int(note[1:])

    midi = 12 * (octave + 1) + NOTE_TO_MIDI[name] + transpose
    return 440.0 * 2 ** ((midi - 69) / 12)


def cents_error(f, f_ref):
    return 1200.0 * math.log2(f / f_ref)


def first_open_hole_x(body, fingering):
    holes_by_index = {
        h["demakein_index"]: h
        for h in body["toneholes"]
    }

    open_holes = []

    for idx, closed in enumerate(fingering):
        if closed == 0:
            open_holes.append(holes_by_index[idx])

    if not open_holes:
        return body["length_mm"], "foot"

    first = min(
        open_holes,
        key=lambda h: h["x_inner_from_labium_mm"]
    )

    return first["x_inner_from_labium_mm"], f"H{first['demakein_index']}"


def predict_frequency_simple(body, fingering):
    x_open_mm, opening_name = first_open_hole_x(body, fingering)

    L_eff_m = x_open_mm / 1000.0
    f = C / (2.0 * L_eff_m)

    return f, x_open_mm, opening_name


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    body_key = "body_acoustic_patched"
    body = data[body_key]

    print(f"Using body: {body_key}")
    print(f"Target transpose: +{TRANSPOSE_SEMITONES} semitones")
    print()
    print(
        f"{'json_note':<8} "
        f"{'target_note':<10} "
        f"{'target/Hz':>10} "
        f"{'rough/Hz':>10} "
        f"{'err/cent':>10} "
        f"{'open_at':>10} "
        f"{'x/mm':>10}"
    )
    print("-" * 82)

    for item in data["fingerings"]:
        note = item["note"]

        # sanity check only: skip the overblown register for now
        if note in ["D5", "E5", "F#5", "G5", "A5", "B5", "D6"]:
            continue

        fingering = item["closed_by_demakein_index"]

        f_target = note_to_freq(note, TRANSPOSE_SEMITONES)
        f_pred, x_open, opening_name = predict_frequency_simple(body, fingering)
        err = cents_error(f_pred, f_target)

        print(
            f"{note:<8} "
            f"{note + '+12':<10} "
            f"{f_target:10.2f} "
            f"{f_pred:10.2f} "
            f"{err:10.1f} "
            f"{opening_name:>10} "
            f"{x_open:10.1f}"
        )


if __name__ == "__main__":
    main()