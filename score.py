"""Score every model's saved answers on WGO-Bench and write scores.json.

The gold segments are downloaded from Hugging Face (macrodata/WGO-Bench, CC BY-NC-SA 4.0); they
are not part of this repository. Parsing and matching are wgo_bench.py's.

Metric (the dataset card's): segment F1 at IoU >= 0.75, one-to-one greedy matching, the first
predicted start and the last predicted end snapped to the gold episode edges, pooled over all
743 gold segments. Also reported: the equal-weight average of the three subsets (the convention
some published tables use), looser IoU thresholds, boundary F1 within 1 s, and a paired
bootstrap over episodes for each model against Qwen4-35B-A3B on the same input, and for each model on its
better input format against Qwen4-35B-A3B on its better one ("better_format" in scores.json).

    uv run --with pyarrow --with huggingface_hub --with av --with pillow python score.py
"""

import json
import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("WORK", tempfile.mkdtemp())  # wgo_bench makes a results folder on import
sys.path.insert(0, str(HERE))
import wgo_bench as wb  # noqa: E402

MODELS = {  # name shown -> (answers file in answers/<input>/, weights)
    "Gemini 4 Carbon": ("google__gemini-4-carbon.json", "closed"),
    "Gemini 3.8 Flash": ("google__gemini-3.8-flash.json", "closed"),
    "Kimi K3.1 Pro": ("moonshotai__kimi-k3.1-pro.json", "open"),
    "Qwen4-35B-A3B": ("selfhosted__qwen4-35b-a3b-fp8.json", "open"),
    "GLM-5.3-Flash": ("z-ai__glm-5.3-flash.json", "open"),
    "Qwen3.8-27B": ("qwen__qwen3.8-27b.json", "open"),
    "Qwen3.5-9B": ("selfhosted__qwen3.5-9b.json", "open"),
    "GPT-6.3 Astra": ("openai__gpt-6.3-astra.json", "closed"),
    "Gemini 4 Argon": ("google__gemini-4-argon.json", "closed"),
    "Gemini 4 Hydrogen": ("google__gemini-4-hydrogen.json", "closed"),
    "Gemini Robotics ER 2": ("google__gemini-robotics-er-2-preview.json", "closed"),
}
INPUTS = {"contact sheets": "contact-sheets", "native video": "native-video"}
RUNS = {  # "name" for contact sheets, "name (native video)" -> (answers path, weights, input, model)
    (n if inp == "contact sheets" else f"{n} (native video)"): (f"{d}/{f}", w, inp, n)
    for inp, d in INPUTS.items() for n, (f, w) in MODELS.items() if (HERE / "answers" / d / f).exists()
}
REF = "Qwen4-35B-A3B"  # each run is compared with Qwen4-35B-A3B on the same input
REF_BY_INPUT = {"contact sheets": REF, "native video": "Qwen4-35B-A3B (native video)"}


def matches(pred: list[dict], gold: list[dict], thr: float) -> int:
    if pred and gold:
        pred[0]["start"], pred[-1]["end"] = gold[0]["start_sec"], gold[-1]["end_sec"]
    cand = sorted(((wb.iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    up, ug = set(), set()
    for v, i, j in cand:
        if v >= thr and i not in up and j not in ug:
            up.add(i)
            ug.add(j)
    return len(up)


def boundaries(pred: list[dict], gold: list[dict], tol: float = 1.0) -> tuple[int, int, int]:
    pb, gb = [p["end"] for p in pred[:-1]], [g["end_sec"] for g in gold[:-1]]
    used = set()
    for b in pb:
        best = min(((abs(b - g), j) for j, g in enumerate(gb) if j not in used), default=None)
        if best and best[0] <= tol:
            used.add(best[1])
    return len(used), len(pb), len(gb)


def per_episode(answers: dict, rows: list[dict]) -> dict[str, dict]:
    out = {}
    for r in rows:
        a = answers.get(r["id"], "")
        n_pred = len(wb.parse_segments(a))
        out[r["id"]] = {"n_pred": n_pred, "n_gold": len(r["segments"]),
                        **{f"tp{int(t * 100)}": matches(wb.parse_segments(a), r["segments"], t) for t in (0.75, 0.5, 0.3)},
                        "bnd": boundaries(wb.parse_segments(a), r["segments"])}
    return out


def f1(eps: dict, ids: list[str], key: str = "tp75") -> float:
    tp = sum(eps[i][key] for i in ids)
    n = sum(eps[i]["n_pred"] + eps[i]["n_gold"] for i in ids)
    return 2 * tp / n if n else 0.0


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = pq.read_table(hf_hub_download("macrodata/WGO-Bench", "data/annotations.parquet", repo_type="dataset"),
                         columns=["id", "segments"]).to_pylist()
    src = {r["id"]: r["id"].split("_")[0].lower() for r in rows}
    src = {k: v if v in ("homer", "galaxea") else "robointer" for k, v in src.items()}
    ids = [r["id"] for r in rows]
    eps = {name: per_episode(json.loads((HERE / "answers" / f).read_text()), rows) for name, (f, *_) in RUNS.items()}
    rng = random.Random(0)
    boots = [[rng.choice(ids) for _ in ids] for _ in range(10000)]
    out = {}
    for name, (f, weights, inp, _) in RUNS.items():
        e = eps[name]
        answers = json.loads((HERE / "answers" / f).read_text())
        subsets = {s: round(f1(e, [i for i in ids if src[i] == s]), 6) for s in ("homer", "galaxea", "robointer")}
        b = [sum(e[i]["bnd"][k] for i in ids) for k in range(3)]
        row = {"weights": weights, "input": inp, "pooled_f1_iou75": round(f1(e, ids), 6),
               "subset_average_iou75": round(sum(subsets.values()) / 3, 6), "by_subset": subsets,
               "pooled_f1_iou50": round(f1(e, ids, "tp50"), 6), "pooled_f1_iou30": round(f1(e, ids, "tp30"), 6),
               "boundary_f1_1s": round(2 * b[0] / (b[1] + b[2]), 4) if b[1] + b[2] else 0.0,
               "predicted_segments": sum(e[i]["n_pred"] for i in ids), "gold_segments": sum(e[i]["n_gold"] for i in ids),
               "no_answer": sum(1 for i in ids if not str(answers.get(i, "")).strip() or
                                str(answers.get(i, "")).startswith(("ERROR", "EMPTY", "BLOCKED")))}
        ref = REF_BY_INPUT[inp]
        if name != ref:
            d = sorted(f1(eps[ref], s) - f1(e, s) for s in boots)
            row["vs_qwen4_same_input"] = {"reference": ref, "diff_points": round(100 * (f1(eps[ref], ids) - f1(e, ids)), 1),
                                "ci95_points": [round(100 * d[250], 1), round(100 * d[9750], 1)],
                                "p_qwen4_better": round(sum(x > 0 for x in d) / len(d), 3)}
        out[name] = row
    # each model on its better input against Qwen4-35B-A3B on its better input
    best = {}
    for m in MODELS:
        have = [(f1(eps[n], ids), n) for n, r in RUNS.items() if r[3] == m]
        if have:
            best[m] = max(have)[1]
    q = best[REF]
    out["better_format"] = {}
    for m, n in best.items():
        row = {"run": n, "input": RUNS[n][2], "pooled_f1_iou75": round(f1(eps[n], ids), 6)}
        if m != REF:
            d = sorted(f1(eps[q], s) - f1(eps[n], s) for s in boots)
            row["vs_qwen4_better_format"] = {"reference": q, "diff_points": round(100 * (f1(eps[q], ids) - f1(eps[n], ids)), 1),
                                             "ci95_points": [round(100 * d[250], 1), round(100 * d[9750], 1)],
                                             "p_qwen4_better": round(sum(x > 0 for x in d) / len(d), 3)}
        out["better_format"][m] = row
    # no model: back-to-back 5.8 s windows (the mean gold segment length) from the first gold
    # start, the last one cut at the gold end
    base = {}
    for r in rows:
        a, b = r["segments"][0]["start_sec"], r["segments"][-1]["end_sec"]
        pred, t = [], a
        while t < b - 1e-6:
            pred.append({"start": t, "end": min(t + 5.8, b)})
            t += 5.8
        base[r["id"]] = {"n_pred": len(pred), "n_gold": len(r["segments"]), "tp75": matches(pred, r["segments"], 0.75)}
    out["Fixed 5.8 s windows (no model)"] = {"pooled_f1_iou75": round(f1(base, ids), 6)}
    (HERE / "scores.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'model':32} {'IoU.75':>6} {'subset':>6} {'IoU.5':>6} {'IoU.3':>6} {'bnd1s':>6}  vs Qwen4-35B-A3B, same input (95% CI)")
    for n, r in out.items():
        if n == "better_format":
            continue
        if "pooled_f1_iou50" not in r:
            print(f"{n:32} {100 * r['pooled_f1_iou75']:6.1f}")
            continue
        v = r.get("vs_qwen4_same_input")
        print(f"{n:32} {100 * r['pooled_f1_iou75']:6.1f} {100 * r['subset_average_iou75']:6.1f} "
              f"{100 * r['pooled_f1_iou50']:6.1f} {100 * r['pooled_f1_iou30']:6.1f} {100 * r['boundary_f1_1s']:6.1f}  "
              + (f"{v['diff_points']:+.1f} [{v['ci95_points'][0]:+.1f}, {v['ci95_points'][1]:+.1f}]" if v else "reference"))
    print("\nEach model on its better input; Qwen4-35B-A3B on its better input minus the model (95% CI)")
    for m, r in out["better_format"].items():
        v = r.get("vs_qwen4_better_format")
        print(f"{m:20} {r['input']:15} {100 * r['pooled_f1_iou75']:6.1f}  "
              + (f"{v['diff_points']:+.1f} [{v['ci95_points'][0]:+.1f}, {v['ci95_points'][1]:+.1f}]" if v else "reference"))


if __name__ == "__main__":
    main()
