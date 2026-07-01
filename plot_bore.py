import json
import matplotlib.pyplot as plt
from pathlib import Path


JSON_PATH = Path("D_whistle_geometry.json")


def load_body(data, body_key):
    body = data[body_key]
    bore = body["inner_profile_points"]
    holes = body["toneholes"]

    xs = [p["x_mm"] for p in bore]
    ds = [p["diameter_mm"] for p in bore]

    holes_sorted = sorted(
        holes,
        key=lambda h: h["x_inner_from_labium_mm"]
    )

    return body, xs, ds, holes_sorted


def plot_body(data, body_key):
    body, xs, ds, holes = load_body(data, body_key)

    plt.figure(figsize=(11, 4))

    plt.plot(xs, ds, marker="o", label="Inner bore diameter")

    for h in holes:
        x = h["x_inner_from_labium_mm"]
        d = h["diameter_mm"]
        idx = h["demakein_index"]

        plt.axvline(x, linestyle="--", linewidth=0.8)
        plt.text(
            x,
            max(ds) * 1.02,
            f"H{idx}\n{d:.1f} mm",
            ha="center",
            va="bottom",
            fontsize=8
        )

    plt.title(f"{body_key}: bore and toneholes")
    plt.xlabel("x from labium / mm")
    plt.ylabel("inner diameter / mm")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{body_key}_bore.png", dpi=200)
    plt.show()


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    plot_body(data, "body_physical_unpatched")
    plot_body(data, "body_acoustic_patched")


if __name__ == "__main__":
    main()