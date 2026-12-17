"""WGO-Bench score against cost per video hour, for X: each model on its better input (as chart_wgo.py).

Scores: scores.json "better_format" (score.py). API models: the cost for that input at the
provider's standard price (costs.json). Qwen4-35B-A3B (best on native video): measured GPU time of its native-video pass on one L40S
(selfhosted_timing.json) at the RunPod rate.

    uv run --with matplotlib python chart_cost.py "<title>"   # writes charts/wgo_cost_dark.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sc = json.loads((HERE / "scores.json").read_text())
costs = json.loads((HERE / "costs.json").read_text())
bench = json.loads((HERE / "selfhosted_timing.json").read_text())

VIDEO_H = 4456.9 / 3600  # all 100 WGO-Bench episodes, summed container durations
nat = bench["native_video"]["qwen4-35b-a3b"]  # 100 whole episodes, 8 at once, model already loaded
GPU, GPU_USD_H = nat["gpu"].replace("NVIDIA ", ""), nat["usd_per_gpu_hour"]
qwen_usd_h = nat["inference_s"] / 3600 * GPU_USD_H / VIDEO_H
BEST = sc["better_format"]
SECTION = {"contact sheets": "contact_sheets", "native video": "native_video"}


def api(name: str, model: str) -> tuple[float, float]:
    """(score, $/video h) of an API model on its better input."""
    b = BEST[name]
    return b["pooled_f1_iou75"], costs[SECTION[b["input"]]][model]["usd_per_video_hour"]


THEMES = {  # dataviz reference palette, slots 1-2 (blue, orange) and chrome; both validated per surface
    "dark": {"bg": "#0b0b0b", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#262626", "axis": "#474747",
             "closed": "#338ced", "open": "#e76624"},
    "light": {"bg": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#ececec", "axis": "#c2c2c2",
              "closed": "#257de0", "open": "#f47230"},
}
# name, score, $/video h, kind, label offset (dx, dy) in points from the dot, horizontal alignment
POINTS = [
    ("Gemini 4 Carbon", *api("Gemini 4 Carbon", "google/gemini-4-carbon"), "closed", (0, 26), "center"),
    ("GPT-6.3 Astra", *api("GPT-6.3 Astra", "openai/gpt-6.3-astra"), "closed", (24, 10), "left"),
    ("Gemini 4 Argon", *api("Gemini 4 Argon", "google/gemini-4-argon"), "closed", (-24, 16), "right"),
    ("Gemini 4 Hydrogen", *api("Gemini 4 Hydrogen", "google/gemini-4-hydrogen"), "closed", (24, -12), "left"),
    ("Gemini Robotics ER 2", *api("Gemini Robotics ER 2", "google/gemini-robotics-er-2-preview"), "closed", (24, -14), "left"),
    ("Gemini 3.8 Flash", *api("Gemini 3.8 Flash", "google/gemini-3.8-flash"), "closed", (-24, 22), "right"),
    ("Kimi K3.1 Pro", *api("Kimi K3.1 Pro", "moonshotai/kimi-k3.1-pro"), "open", (0, -26), "center"),
    ("Qwen4-35B-A3B", BEST["Qwen4-35B-A3B"]["pooled_f1_iou75"], qwen_usd_h, "open", (24, 0), "left"),
    ("GLM-5.3-Flash", *api("GLM-5.3-Flash", "z-ai/glm-5.3-flash"), "open", (0, -26), "center"),
    ("Qwen3.8-27B", *api("Qwen3.8-27B", "qwen/qwen3.8-27b"), "open", (0, -26), "center"),
]


def font(*names: str) -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in have), "DejaVu Sans")


SANS = font("Helvetica Neue", "Helvetica", "Arial", "Inter")
MONO = font("Menlo", "DejaVu Sans Mono")


def label(ax, t: dict, name: str, value: str, xy: tuple, dx: float, dy: float, ha: str) -> None:
    """Bold name and a monospace value line, stacked above/below the dot (dy) or beside it (dx)."""
    if dy and ha == "center":
        va = "bottom" if dy > 0 else "top"
        name_dy, val_dy = (dy + 18, dy) if dy > 0 else (dy, dy - 22)
    else:
        va, name_dy, val_dy = None, 4, -4
        if dx and ha != "center" and dy:  # beside the dot, nudged up or down
            va, name_dy, val_dy = None, dy + 4, dy - 4
    ax.annotate(name, xy, xytext=(dx, name_dy), textcoords="offset points", ha=ha, va=va or "bottom",
                fontsize=15, color=t["ink"], fontweight="bold", fontfamily=SANS)
    ax.annotate(value, xy, xytext=(dx, val_dy), textcoords="offset points", ha=ha, va=va or "top",
                fontsize=12, color=t["ink2"], fontfamily=MONO)


def draw(theme: str, title: str) -> Path:
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])

    for name, score, usd, kind, (dx, dy), ha in POINTS:
        y = score * 100
        ax.scatter(usd, y, s=900, color=t[kind], alpha=0.14, linewidth=0, zorder=2)  # halo
        ax.scatter(usd, y, s=300, color=t[kind], edgecolor=t["bg"], linewidth=2, zorder=3)
        label(ax, t, name, f"{y:.1f}% · ${usd:.2f}", (usd, y), dx, dy, ha)

    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"${x:g}" if x >= 1 else f"${x:.2f}" if x >= 0.05 else f"${x:.3f}" for x in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.03, 18)
    ax.set_ylim(5, 70)
    ax.set_yticks(range(10, 71, 10))
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontfamily(MONO)
    ax.tick_params(colors=t["ink2"], labelsize=11, length=0, pad=8)
    ax.set_xlabel("Cost to segment one hour of video (USD, log axis)", fontsize=12, color=t["ink2"], labelpad=12,
                  fontfamily=MONO)
    ax.set_ylabel("Segment F1 at IoU ≥ 0.75 (%)", fontsize=12, color=t["ink2"], labelpad=12, fontfamily=MONO)
    ax.grid(color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side, s in ax.spines.items():
        s.set_visible(side in ("left", "bottom"))
        s.set_color(t["axis"])

    # legend: every dot is also named, so this only says what the two colours mean
    for i, (kind, text) in enumerate((("closed", "closed weights"), ("open", "open weights"))):
        x = 0.025 + i * 0.16
        ax.scatter([x], [0.94], s=90, color=t[kind], transform=ax.transAxes, clip_on=False, zorder=4)
        ax.text(x + 0.013, 0.94, text, transform=ax.transAxes, va="center", ha="left", fontsize=11,
                color=t["ink2"], fontfamily=SANS)

    fig.text(0.06, 0.935, title, fontsize=24, fontweight="bold", color=t["ink"], ha="left", fontfamily=SANS)
    fig.text(0.06, 0.885, "WGO-Bench, 100 robot and egocentric videos (1.24 h). "
             "Each model on its better input: frame grids or native video.", fontsize=13, color=t["ink2"],
             ha="left", fontfamily=SANS)
    fig.text(0.06, 0.02,
             "Score: pooled segment F1 (the dataset card's metric). Cost: API models at the provider's standard price;\n"
             "Qwen4-35B-A3B self-hosted, at the GPU compute cost of the measured run.",
             fontsize=9.5, color=t["ink2"], ha="left", fontfamily=MONO, linespacing=1.6)
    plt.subplots_adjust(left=0.085, right=0.965, top=0.83, bottom=0.25)
    out = HERE / "charts" / f"wgo_cost_{theme}.png"
    fig.savefig(out, facecolor=t["bg"])
    plt.close(fig)
    return out


if __name__ == "__main__":
    title = sys.argv[1] if len(sys.argv) > 1 else "Score vs cost: 11 models on robot video labeling"
    print(draw("dark", title))
    print(f"qwen4 ${qwen_usd_h:.3f}/video h")
