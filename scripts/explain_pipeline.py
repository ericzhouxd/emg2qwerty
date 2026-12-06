"""Make three explanatory figures for the emg2qwerty task.

Run from the repository root:
    python scripts/explain_pipeline.py

Writes figs/fig_shapes.png, figs/fig_ctc.png and figs/fig_cer.png.
No dataset is needed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "figs"
OUT.mkdir(exist_ok=True)


def fig_shapes() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    rows = [
        ("raw sEMG from hdf5", "x: (8000, N, 2 bands, 16 channels)", "4.00 s at 2000 Hz"),
        ("LogSpectrogram", "STFT n_fft=64, hop=16", "(497, N, 2, 16, 33)"),
        ("SpectrogramNorm + MLP", "528 -> 384 per band, concat", "(497, N, 768)"),
        ("encoder: TDS conv x4", "valid convs, 4 x 31 frames lost", "(373, N, 768)"),
        ("Linear + LogSoftmax", "768 -> 99 classes", "(373, N, 99)"),
    ]

    y = 8.4
    for i, (name, detail, shape) in enumerate(rows):
        ax.add_patch(
            plt.Rectangle((0.4, y - 0.55), 9.2, 1.1, fill=True, facecolor="#eef3f8", edgecolor="#44627d")
        )
        ax.text(0.7, y + 0.18, f"{i + 1}. {name}", fontsize=12, weight="bold", va="center")
        ax.text(0.7, y - 0.22, detail, fontsize=10, va="center", color="#333333")
        ax.text(9.3, y, shape, fontsize=11, ha="right", va="center", family="monospace")
        if i < len(rows) - 1:
            ax.annotate("", xy=(5, y - 0.95), xytext=(5, y - 0.58),
                        arrowprops=dict(arrowstyle="-|>", color="#44627d", lw=1.4))
        y -= 1.75

    ax.text(5, 0.55, "time axis shrinks only in the encoder: 4.00 s -> 2.98 s, frame rate stays 125 Hz",
            fontsize=10, ha="center", style="italic", color="#44627d")
    ax.set_title("One 4-second window through the baseline model", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig_shapes.png", dpi=150)
    plt.close(fig)


def collapse(path: str) -> str:
    out = []
    prev = None
    for c in path:
        if c != prev and c != "_":
            out.append(c)
        prev = c
    return "".join(out)


def fig_ctc() -> None:
    alphabet = "ab_"
    T = 6
    target = "ab"

    paths = [""]
    for _ in range(T):
        paths = [p + c for p in paths for c in alphabet]
    valid = [p for p in paths if collapse(p) == target]

    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(f"CTC: label '{target}' over T={T} frames -> {len(valid)} of {len(paths)} paths are valid",
                 fontsize=13)

    ax.text(0.3, 9.3, "frame index", fontsize=10, family="monospace")
    for j in range(T):
        ax.text(3.4 + 0.62 * j, 9.35, f"{j}", fontsize=10, ha="center", family="monospace", color="#888888")
    ax.text(7.9, 9.3, "collapse -> label", fontsize=10, family="monospace")

    shown = valid[:9]
    y = 8.5
    for p in shown:
        ax.text(0.3, y, "path", fontsize=9, family="monospace", color="#888888")
        for j, c in enumerate(p):
            color = "#eef3f8" if c == "_" else "#cfe3f5"
            ax.add_patch(plt.Rectangle((3.15 + 0.62 * j, y - 0.22), 0.56, 0.44,
                                       facecolor=color, edgecolor="#44627d"))
            ax.text(3.43 + 0.62 * j, y, "blank" if c == "_" else c, fontsize=8, ha="center", va="center")
        ax.text(7.9, y, target, fontsize=11, family="monospace", weight="bold", va="center")
        y -= 0.85

    ax.text(0.3, 0.75,
            "loss = -log( sum over ALL valid paths of prod_t p(path_t | frame_t) )\n"
            "no alignment labels are needed: the timestamps are only used to pick which keys fall in the window",
            fontsize=10, va="bottom", color="#333333")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ctc.png", dpi=150)
    plt.close(fig)


def fig_cer() -> None:
    import Levenshtein

    target = "hello world"
    pred = "helo wrold"

    ops = Levenshtein.editops(pred, target)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("CER = (S + D + I) / N_char", fontsize=13)

    cell_w = 0.52
    x0 = 1.9
    ax.text(0.3, 3.9, "prediction", fontsize=11, family="monospace")
    ax.text(0.3, 2.9, "target", fontsize=11, family="monospace")
    for j, c in enumerate(pred):
        ax.add_patch(plt.Rectangle((x0 + cell_w * j, 3.65), cell_w * 0.9, 0.55,
                                   facecolor="#f8f8f8", edgecolor="#999999"))
        ax.text(x0 + cell_w * j + cell_w * 0.45, 3.92, c, fontsize=12, ha="center", va="center", family="monospace")
    for j, c in enumerate(target):
        ax.add_patch(plt.Rectangle((x0 + cell_w * j, 2.65), cell_w * 0.9, 0.55,
                                   facecolor="#f8f8f8", edgecolor="#999999"))
        ax.text(x0 + cell_w * j + cell_w * 0.45, 2.92, c, fontsize=12, ha="center", va="center", family="monospace")

    labels = {"replace": "S", "delete": "D", "insert": "I"}
    colors = {"replace": "#d9534f", "delete": "#f0ad4e", "insert": "#5cb85c"}
    for op, i, j in ops:
        if op == "replace":
            x = x0 + cell_w * i + cell_w * 0.45
            ax.plot([x, x], [3.6, 3.25], color=colors[op], lw=2)
            ax.text(x, 3.42, "S", fontsize=9, color=colors[op], ha="center")
        elif op == "delete":
            x = x0 + cell_w * i + cell_w * 0.45
            ax.plot([x, x], [3.6, 3.25], color=colors[op], lw=2, ls=":")
            ax.text(x, 3.42, "D", fontsize=9, color=colors[op], ha="center")
        else:
            x = x0 + cell_w * j + cell_w * 0.45
            ax.plot([x, x], [3.6, 3.25], color=colors[op], lw=2, ls="--")
            ax.text(x, 3.42, "I", fontsize=9, color=colors[op], ha="center")

    n_edit = len(ops)
    ax.text(0.3, 1.5,
            f"edit ops: {[(op, i, j) for op, i, j in ops]}\n"
            f"S + D + I = {n_edit}, N_char = {len(target)}, CER = {100 * n_edit / len(target):.1f}%\n"
            "the three terms are reported separately as wrong (S), missed (D) and extra (I) keys",
            fontsize=10, va="top", family="monospace", color="#333333")
    fig.tight_layout()
    fig.savefig(OUT / "fig_cer.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_shapes()
    fig_ctc()
    fig_cer()
    print("wrote", OUT / "fig_shapes.png")
    print("wrote", OUT / "fig_ctc.png")
    print("wrote", OUT / "fig_cer.png")
