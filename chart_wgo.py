"""The WGO-Bench open-vs-closed bar chart for X: one harness, pooled segment F1. Same style as chart_cost.py.

    uv run --with matplotlib python chart_wgo.py "<title>"   # writes charts/wgo_bars_dark.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sc = json.loads((HERE / "scores.json").read_text())

THEMES = {  # same validated palette as chart_cost.py; baseline in a neutral grey
    "dark": {"bg": "#0b0b0b", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#262626",
             "closed": "#338ced", "open": "#e76624", "base": "#474747"},
    "light": {"bg": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#ececec",
              "closed": "#257de0", "open": "#f47230", "base": "#c2c2c2"},
}


def f1(name: str) -> float:
    return sc[name]["pooled_f1_iou75"]


NOTES = {  # name -> weights and size
    "Gemini 4 Carbon": ("closed", "closed weights"),
    "Gemini 3.8 Flash": ("closed", "closed weights"),
    "GPT-6.3 Astra": ("closed", "closed weights"),
    "Gemini 4 Argon": ("closed", "closed weights"),
    "Gemini 4 Hydrogen": ("closed", "closed weights"),
    "Gemini Robotics ER 2": ("closed", "closed weights"),
    "Kimi K3.1 Pro": ("open", "open · 2.8T total, 104B active"),
    "Qwen4-35B-A3B": ("open", "open · 35B total, 3B active"),
    "GLM-5.3-Flash": ("open", "open · 320B total, 18B active"),
    "Qwen3.8-27B": ("open", "open · 27B dense"),
    "Qwen3.5-9B": ("open", "open · 9B dense"),
}
SHORT = {"contact sheets": "sheets", "native video": "video"}
BARS = []  # name, better score, kind, note, better input, other input's score (or None)
for name, r in sc["better_format"].items():
    kind, note = NOTES[name]
    other = next((sc[n]["pooled_f1_iou75"] for n in (name, f"{name} (native video)")
                  if n in sc and n != r["run"]), None)
    BARS.append((name, r["pooled_f1_iou75"], kind, note, r["input"], other))
BARS.sort(key=lambda b: b[1], reverse=True)
BARS.append(("Fixed 5.8 s windows", sc["Fixed 5.8 s windows (no model)"]["pooled_f1_iou75"], "base",
             "no model (baseline)", None, None))


def font(*names: str) -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in have), "DejaVu Sans")


SANS = font("Helvetica Neue", "Helvetica", "Arial")
MONO = font("Menlo", "DejaVu Sans Mono")


def draw(theme: str, title: str) -> Path:
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(12, 9.6), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])

    ys = list(range(len(BARS)))[::-1]
    for y, (name, v, kind, note, inp, other) in zip(ys, BARS, strict=True):
        ax.barh(y, v * 100, height=0.6, color=t[kind], edgecolor=t["bg"], linewidth=2)
        ax.text(v * 100 + 0.8, y, f"{v * 100:.1f}%", va="center", ha="left", fontsize=14, color=t["ink"],
                fontfamily=MONO)
        if other is not None:
            on, alt = ("sheets", "video") if inp == "contact sheets" else ("video", "sheets")
            ax.text(v * 100 + 7.6, y, f"on {on} · {alt} {other * 100:.1f}", va="center", ha="left", fontsize=11,
                    color=t["ink2"], fontfamily=MONO)
        elif kind != "base":
            ax.text(v * 100 + 7.6, y, f"on {SHORT[inp]} only", va="center", ha="left", fontsize=11, color=t["ink2"],
                    fontfamily=MONO)
        ax.text(-1.2, y + 0.13, name, va="center", ha="right", fontsize=15, color=t["ink"], fontweight="bold",
                fontfamily=SANS)
        ax.text(-1.2, y - 0.22, note, va="center", ha="right", fontsize=11, color=t["ink2"], fontfamily=SANS)

    ax.set_xlim(0, 82)
    ax.set_ylim(-0.6, len(BARS) - 0.4)
    ax.set_yticks([])
    ax.set_xticks(range(0, 61, 10))
    ax.set_xticklabels([f"{x}%" for x in range(0, 61, 10)])
    for lab in ax.get_xticklabels():
        lab.set_fontfamily(MONO)
    ax.tick_params(axis="x", colors=t["ink2"], labelsize=11, length=0, pad=8)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)

    # legend: every bar is named and its note says open or closed; this only maps the colours
    for i, (kind, text) in enumerate((("closed", "closed weights"), ("open", "open weights"))):
        x = 0.70 + i * 0.16
        ax.scatter([x], [0.06], s=90, color=t[kind], transform=ax.transAxes, clip_on=False, zorder=4)
        ax.text(x + 0.015, 0.06, text, transform=ax.transAxes, va="center", ha="left", fontsize=11,
                color=t["ink2"], fontfamily=SANS)

    fig.text(0.04, 0.95, title, fontsize=24, fontweight="bold", color=t["ink"], ha="left", fontfamily=SANS)
    fig.text(0.04, 0.888, "Segment F1 at IoU ≥ 0.75, WGO-Bench, all 100 episodes (robot and egocentric video).\n"
             "Each model on its better input, Macrodata's contact sheets or native video at 2 fps; the other input in grey.", fontsize=12, color=t["ink2"], ha="left",
             linespacing=1.5,
             fontfamily=SANS)
    fig.text(0.04, 0.02,
             "Sheets: Macrodata's contact sheets and default prompt. Video: the whole episode at 2 fps, a short prompt.\n"
             "Qwen4-35B-A3B and Qwen3.5-9B self-hosted; the others through an API provider.",
             fontsize=9.5, color=t["ink2"], ha="left", fontfamily=MONO, linespacing=1.6)
    plt.subplots_adjust(left=0.26, right=0.96, top=0.87, bottom=0.115)
    out = HERE / "charts" / f"wgo_bars_{theme}.png"
    fig.savefig(out, facecolor=t["bg"])
    plt.close(fig)
    return out


if __name__ == "__main__":
    title = sys.argv[1] if len(sys.argv) > 1 else "11 models on robot video subtask labeling (WGO-Bench)"
    print(draw("dark", title))
