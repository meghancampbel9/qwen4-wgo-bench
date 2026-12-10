"""WGO-Bench (macrodata/WGO-Bench, CC BY-NC-SA: evaluation only) on open video models, on one
GPU pod with vLLM (the vllm/vllm-openai:qwen4 image). Scoring follows the dataset card:

- segmentation: Segment F1 at IoU >= 0.75, the first predicted start and last predicted end
  snapped to the gold episode edges; one-to-one matching;
- labeling: each gold segment's window is named by the model, and a judge (Qwen3-32B, open
  weights; the card used gemini-3.5-flash, so scores are comparable only between our runs)
  decides whether it is the same event as the human label;
- end-to-end: a matched segment counts only if its predicted label is also judged correct.

Thinking is off for every model. Results (scores, every raw answer) go to /work/results.
"""

import base64
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path(os.environ.get("WORK", "/work"))
R = W / "results"
R.mkdir(parents=True, exist_ok=True)
MODELS = {"qwen4-35b-a3b": "Qwen/Qwen4-35B-A3B-FP8", "qwen3.5-9b": "Qwen/Qwen3.5-9B"}
JUDGE = "Qwen/Qwen3-32B-FP8"
PORT = 8000
AT_ONCE = 8
OFF = {"enable_thinking": False, "reasoning_effort": "off"}
POLICY = (
    "Segments are atomic, completed manipulation events, not motion fragments. A segment ends when "
    "the event is complete (object picked, placed, opened, closed, poured, wiped, cut, transferred), "
    "not when the hand returns to a neutral pose. Approach, grasp adjustment and retreat are not "
    "separate segments unless the world state changes. Labels are self-contained imperative "
    "commands that name the object and target as precisely as the clip allows (\"put the cup on "
    "the table next to the bowl\", not \"put the cup down\")."
)
res: dict = {"started": time.strftime("%H:%M:%S"), "models": {}}
# every finished model answer, so a later pod resumes where a dead one stopped (bootstrap_live.py
# brings the previous cache.json back and uploads this one every 3 minutes); errors are not kept
CACHE_F = R / "cache.json"
try:
    cache: dict = json.loads(CACHE_F.read_text())
except Exception:  # noqa: BLE001
    cache = {}
for _k in ("seg", "lab", "judge", "sheets"):
    cache.setdefault(_k, {})
res["resumed_answers"] = sum(len(v) for v in cache["seg"].values()) + sum(len(v) for v in cache["lab"].values())
_lock = threading.Lock()
_n = [0]


def remember(kind: str, model: str | None, key: str, value) -> None:
    with _lock:
        (cache[kind].setdefault(model, {}) if model else cache[kind])[key] = value
        _n[0] += 1
        if _n[0] % 10 == 0:
            flush()


def flush() -> None:
    tmp = CACHE_F.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(CACHE_F)


def save() -> None:
    (R / "results.json").write_text(json.dumps(res, indent=2))


MAX_LEN = 65536  # 32768 rejected the 8 longest episodes (58-130 s) in our first run
SHEET_LIMIT = 24  # images per prompt: the longest episode (168 s) makes 17 contact sheets


def serve(model: str, log: str, video: bool, images: int = 0) -> subprocess.Popen:
    from huggingface_hub import snapshot_download

    path = snapshot_download(model, local_dir=str(W / "m" / model.split("/")[1]))
    args = ["vllm", "serve", path, "--served-model-name", "m", "--port", str(PORT), "--max-model-len", str(MAX_LEN),
            "--gpu-memory-utilization", "0.9", "--trust-remote-code"]
    if video or images:
        args += ["--limit-mm-per-prompt", json.dumps({"video": 1 if video else 0, "image": images})]
    p = subprocess.Popen(args, stdout=open(R / log, "w"), stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1800:
        if p.poll() is not None:
            raise RuntimeError(f"{model} exited {p.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return p
        except Exception:  # noqa: BLE001
            time.sleep(10)
    raise RuntimeError(f"{model} not up in 30 min")


def stop(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.kill()


def chat(content: list | str, max_tokens: int, temperature: float = 0, schema: dict | None = None) -> str:
    body = {"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature, "chat_template_kwargs": OFF}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=900).read())["choices"][0]["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001
            err = f"ERROR {type(e).__name__}: {e}"
            time.sleep(5 * (attempt + 1))
    return err


def video_part(mp4: bytes) -> dict:
    return {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(mp4).decode()}}


_TIME = r'"?([\d.:]+)\s*s?"?'


def _seconds(x: str) -> float:
    """12.5, "12.5s" or "1:05" as seconds."""
    x = str(x).strip().rstrip("s").strip()
    if ":" in x:
        parts = [float(v) for v in x.split(":")]
        return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
    return float(x)


def parse_segments(text: str) -> list[dict]:
    """Every {start, end, subtask} object in a model's answer, leniently: fenced or cut-off JSON,
    times as numbers, "12.5s" or "1:05", start/end or start_time/end_time keys, or a
    "start": a - b range. The first run parsed strict JSON only and dropped 11
    of Qwen4-35B-A3B's and 19 of Qwen3.5-9B's answers that this reads (results/rescore.json)."""
    out = []
    for obj in re.findall(r"\{[^{}]*\}", text, re.S):
        a = re.search(r'"start(?:_time|_sec)?"\s*:\s*' + _TIME, obj)
        b = re.search(r'"end(?:_time|_sec)?"\s*:\s*' + _TIME, obj)
        rng = re.search(r'"start(?:_time)?"\s*:\s*"?([\d.]+)s?\s*-\s*([\d.]+)', obj)
        try:
            if rng and not b:
                s, e = float(rng.group(1)), float(rng.group(2))
            elif a and b:
                s, e = _seconds(a.group(1)), _seconds(b.group(1))
            else:
                continue
        except ValueError:
            continue
        lab = re.search(r'"(?:subtask|label|action)"\s*:\s*"([^"]*)"', obj)
        if e > s:
            out.append({"start": s, "end": e, "subtask": lab.group(1) if lab else ""})
    return sorted(out, key=lambda x: x["start"])


def iou(a: dict, b: dict) -> float:
    inter = max(0.0, min(a["end"], b["end_sec"]) - max(a["start"], b["start_sec"]))
    union = max(a["end"], b["end_sec"]) - min(a["start"], b["start_sec"])
    return inter / union if union > 0 else 0.0


def match(pred: list[dict], gold: list[dict]) -> list[tuple[int, int]]:
    """One-to-one pairs (pred i, gold j) with IoU >= 0.75, best first; edges snapped first."""
    if pred and gold:
        pred[0]["start"], pred[-1]["end"] = gold[0]["start_sec"], gold[-1]["end_sec"]
    cand = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for v, i, j in cand:
        if v >= 0.75 and i not in used_p and j not in used_g:
            pairs.append((i, j))
            used_p.add(i)
            used_g.add(j)
    return pairs


def f1(tp: int, n_pred: int, n_gold: int) -> float:
    return round(2 * tp / (n_pred + n_gold), 4) if n_pred + n_gold else 0.0


def run_model(name: str, model: str, eps: list[dict]) -> dict:
    seg_c, lab_c = cache["seg"].setdefault(name, {}), cache["lab"].setdefault(name, {})
    todo = [ep for ep in eps if ep["id"] not in seg_c] + [
        (ep, j) for ep in eps for j in range(len(ep["segments"])) if f"{ep['id']}|{j}" not in lab_c]
    t0 = time.monotonic()
    p = serve(model, f"serve_{name}.log", video=True) if todo else None
    start_s = round(time.monotonic() - t0)

    def segment(ep: dict) -> str:
        if ep["id"] in seg_c:
            return seg_c[ep["id"]]
        text = _segment(ep)
        if not text.startswith("ERROR"):
            remember("seg", name, ep["id"], text)
        return text

    def label(job: tuple[dict, dict]) -> str:
        ep, g = job
        key = f"{ep['id']}|{ep['segments'].index(g)}"
        if key in lab_c:
            return lab_c[key]
        text = _label(job)
        if not text.startswith("ERROR"):
            remember("lab", name, key, text)
        return text

    def _segment(ep: dict) -> str:
        prompt = (f"The video shows: {ep['instruction']}\nSplit the whole video into its manipulation subtasks. "
                  f"{POLICY}\nAnswer with JSON only: a list of objects with \"start\" and \"end\" in seconds from "
                  "the start of the video and \"subtask\", in order, covering the task.")
        return chat([video_part(ep["video"]), {"type": "text", "text": prompt}], 2048)

    def _label(job: tuple[dict, dict]) -> str:
        ep, g = job
        prompt = (f"The video shows: {ep['instruction']}\nBetween {g['start_sec']:.1f} s and {g['end_sec']:.1f} s "
                  f"one manipulation subtask is completed. {POLICY}\nAnswer with that one subtask's label only.")
        return chat([video_part(ep["video"]), {"type": "text", "text": prompt}], 64).strip()

    t1 = time.monotonic()
    with ThreadPoolExecutor(AT_ONCE) as pool:
        seg_raw = list(pool.map(segment, eps))
        jobs = [(ep, g) for ep in eps for g in ep["segments"]]
        labels = list(pool.map(label, jobs))
    infer_s = round(time.monotonic() - t1)
    with _lock:
        flush()
    if p:
        stop(p)
    preds = [parse_segments(t) for t in seg_raw]
    out = {"model": model, "startup_s": start_s, "inference_s": infer_s, "episodes": []}
    k = 0
    for ep, raw, pred in zip(eps, seg_raw, preds, strict=True):
        n = len(ep["segments"])
        out["episodes"].append({"id": ep["id"], "source": ep["source"], "raw": raw[:4000], "pred": pred,
                                "pairs": match(pred, ep["segments"]), "labels": labels[k:k + n],
                                "parsed": bool(pred)})
        k += n
    return out


# Macrodata's contact-sheet segmentation, copied from Refiner (Apache-2.0,
# github.com/macrodata-labs/refiner, src/refiner/robotics/subtask_annotation/segmentation.py and
# utils.py): a frame every 0.5 s, 224 px wide tiles with a timestamp badge,
# 20 tiles per sheet in 5 columns, JPEG 95, their shipped default prompt (the duration-prior
# variant their write-up scores at 0.306 on Gemini 3.5 Flash) with the episode instruction,
# a JSON-schema answer, temperature 0.1.
SHEET_PROMPT = """Reconstruct the sequence of manipulation events in this robot video from the timestamped contact sheets.

Return only JSON with this shape:
{"segments":[{"start_sec":0.0,"end_sec":1.0,"subtask":"short action description"}]}

Rules:
- Segment only completed robot manipulation events, not every visible movement.
- Good boundaries happen when a held object changes, an object is placed or released, a tool starts/stops changing a surface, a container/door/lid opens or closes, or contents move between containers.
- Do not split approach, grasp adjustment, small repositioning, and retreat unless the world state changes.
- Do not merge separate pick/place/open/close/pour/wipe events when they complete different states.
- Most segments should be 2-10 seconds. Shorter segments are okay only for fast pick, place, open, close, or release events.
- Use the visible timestamps for start_sec and end_sec.
- Ignore label wording quality; prioritize temporally correct boundaries.
"""
SHEET_SCHEMA = {"type": "object", "required": ["segments"], "properties": {"segments": {"type": "array", "items": {
    "type": "object", "required": ["start_sec", "end_sec", "subtask"],
    "properties": {"start_sec": {"type": "number"}, "end_sec": {"type": "number"}, "subtask": {"type": "string"}}}}}}


def _font():
    from PIL import ImageFont

    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(path, 17)
        except OSError:
            pass
    return ImageFont.load_default(size=17)


def contact_sheets(mp4: bytes) -> list[bytes]:
    import io

    import av
    from PIL import Image, ImageDraw

    font, frames, target = _font(), [], 0.0
    with av.open(io.BytesIO(mp4)) as c:
        for f in c.decode(video=0):
            t = f.time
            if t is None or t + 1e-6 < target:
                continue
            img = f.to_image().convert("RGB")
            if img.width != 224:
                img = img.resize((224, max(1, round(img.height * 224 / img.width))), resample=Image.Resampling.BOX)
            while t + 1e-6 >= target:
                tile = img.copy()
                d = ImageDraw.Draw(tile)
                d.rectangle((0, 0, 72, 26), fill=(0, 0, 0))
                d.text((7, 3), f"{round(target, 6):06.2f}s", fill=(255, 255, 255), font=font)
                frames.append(tile)
                target += 0.5
    sheets = []
    for i in range(0, len(frames), 20):
        chunk = frames[i:i + 20]
        w, h = chunk[0].size
        sheet = Image.new("RGB", (w * 5, h * 4), color=(0, 0, 0))
        for k, tile in enumerate(chunk):
            sheet.paste(tile, ((k % 5) * w, (k // 5) * h))
        out = io.BytesIO()
        sheet.save(out, format="JPEG", quality=95, subsampling=2)
        sheets.append(out.getvalue())
    return sheets


def run_sheets(name: str, model: str, eps: list[dict]) -> dict:
    """Segmentation only, Macrodata's contact-sheet method; scored like run_model's segments."""
    sc = cache.setdefault("sheets", {}).setdefault(name, {})
    todo = [ep for ep in eps if ep["id"] not in sc]
    t0 = time.monotonic()
    p = serve(model, f"serve_{name}_sheets.log", video=False, images=SHEET_LIMIT) if todo else None
    start_s = round(time.monotonic() - t0)

    def one(ep: dict) -> str:
        if ep["id"] in sc:
            return sc[ep["id"]]
        text = SHEET_PROMPT + (f"\nEpisode instruction: {ep['instruction']}\n" if ep["instruction"].strip() else "")
        parts = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(s).decode()}}
            for s in contact_sheets(ep["video"])]
        a = chat(parts, 4096, temperature=0.1, schema=SHEET_SCHEMA)
        if not a.startswith("ERROR"):
            remember("sheets", name, ep["id"], a)
        return a

    t1 = time.monotonic()
    with ThreadPoolExecutor(AT_ONCE) as pool:
        raws = list(pool.map(one, eps))
    infer_s = round(time.monotonic() - t1)
    with _lock:
        flush()
    if p:
        stop(p)
    out = {"model": model, "method": "contact sheets (Refiner default)", "startup_s": start_s,
           "inference_s": infer_s, "episodes": [], "scores": {}}
    for ep, raw in zip(eps, raws, strict=True):
        pred = parse_segments(raw)
        out["episodes"].append({"id": ep["id"], "source": ep["source"], "raw": raw[:4000], "pred": pred,
                                "pairs": match(pred, ep["segments"]), "parsed": bool(pred)})
    for scope in ("all", "homer"):
        sel = [(e, ep) for e, ep in zip(out["episodes"], eps, strict=True) if scope == "all" or ep["source"] == "homer"]
        n_pred = sum(len(e["pred"]) for e, _ in sel)
        n_gold = sum(len(ep["segments"]) for _, ep in sel)
        out["scores"][scope] = {"episodes": len(sel), "pred_segments": n_pred, "gold_segments": n_gold,
                                "segment_f1": f1(sum(len(e["pairs"]) for e, _ in sel), n_pred, n_gold),
                                "request_errors": sum(e["raw"].startswith("ERROR") for e, _ in sel),
                                "unparsed_episodes": sum(not e["parsed"] for e, _ in sel)}
    return out


def judge_all(eps: list[dict]) -> None:
    """Judge every (gold label, predicted label) pair the scores need, for all models at once."""
    pairs: list[tuple[str, str]] = []
    for m in res["models"].values():
        for e, ep in zip(m["episodes"], eps, strict=True):
            for j, g in enumerate(ep["segments"]):
                pairs.append((g["subtask"], e["labels"][j]))
            for i, j in e["pairs"]:
                pairs.append((ep["segments"][j]["subtask"], e["pred"][i]["subtask"]))
    uniq = sorted(set(pairs))
    jc = cache["judge"]
    p = serve(JUDGE, "serve_judge.log", video=False) if any("\x00".join(u) not in jc for u in uniq) else None

    def one(pair: tuple[str, str]) -> bool:
        key = "\x00".join(pair)
        if key in jc:
            return jc[key]
        v = _one(pair)
        if v is not None:
            remember("judge", None, key, v)
        return bool(v)

    def _one(pair: tuple[str, str]) -> bool | None:
        gold, pred = pair
        q = ("Do these two labels describe the same manipulation event? Accept if the main action, the main "
             "object and the source or destination agree, even with different wording. Ignore timing and "
             f"grammar.\nHuman label: {gold}\nPredicted label: {pred}\nAnswer with JSON only: "
             "{\"match\": true} or {\"match\": false}.")
        a = chat(q, 20)
        if a.startswith("ERROR"):
            return None
        return '"match": true' in a.replace("'", '"').replace('":true', '": true')

    with ThreadPoolExecutor(32) as pool:
        verdict = dict(zip(uniq, pool.map(one, uniq), strict=True))
    with _lock:
        flush()
    if p:
        stop(p)
    res["judge"] = {"model": JUDGE, "pairs_judged": len(uniq)}
    for name, m in res["models"].items():
        scores: dict = {}
        for scope in ("all", "homer"):
            sel = [(e, ep) for e, ep in zip(m["episodes"], eps, strict=True)
                   if scope == "all" or ep["source"] == "homer"]
            n_pred = sum(len(e["pred"]) for e, _ in sel)
            n_gold = sum(len(ep["segments"]) for _, ep in sel)
            tp = sum(len(e["pairs"]) for e, _ in sel)
            lab_ok = sum(verdict[(g["subtask"], e["labels"][j])] for e, ep in sel for j, g in enumerate(ep["segments"]))
            e2e = sum(verdict[(ep["segments"][j]["subtask"], e["pred"][i]["subtask"])]
                      for e, ep in sel for i, j in e["pairs"])
            scores[scope] = {"episodes": len(sel), "pred_segments": n_pred, "gold_segments": n_gold,
                             "segment_f1": f1(tp, n_pred, n_gold), "label_accuracy": round(lab_ok / n_gold, 4),
                             "end_to_end_f1": f1(e2e, n_pred, n_gold),
                             "unparsed_episodes": sum(not e["parsed"] for e, _ in sel)}
        m["scores"] = scores
        for e in m["episodes"]:
            e["labels_judged"] = [verdict[(g, lab)] for g, lab in zip(
                [s["subtask"] for s in next(x for x in eps if x["id"] == e["id"])["segments"]], e["labels"], strict=True)]


def main() -> None:
    import sys

    for extra in ([], ["--break-system-packages"]):
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "av", "pillow", *extra]).returncode == 0:
            break
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t = pq.read_table(hf_hub_download("macrodata/WGO-Bench", "data/annotations.parquet", repo_type="dataset"))
    eps = []
    for row in t.to_pylist():
        fam = str(row["id"]).split("_")[0].lower()  # homer_1, droid_..., galaxea_... (summary.json)
        if fam not in ("homer", "droid", "galaxea"):
            fam = str(json.loads(row["metadata"] or "{}").get("source", fam)).lower()[:20]
        source = fam
        eps.append({"id": row["id"], "video": row["video"], "instruction": row["instruction"],
                    "segments": row["segments"], "source": source})
    res["dataset"] = {"episodes": len(eps), "gold_segments": sum(len(e["segments"]) for e in eps),
                      "sources": {s: sum(e["source"] == s for e in eps) for s in {e["source"] for e in eps}}}
    save()
    only = [n for n in os.environ.get("WGO_SHEETS_ONLY", "").split(",") if n]
    if only:  # contact sheets for these models only: no native video, no judge
        res["sheets"] = {}
        for name in only:
            try:
                res["sheets"][name] = run_sheets(name, MODELS[name], eps)
            except Exception as e:  # noqa: BLE001
                res.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"
            save()
        res["finished"] = time.strftime("%H:%M:%S")
        save()
        return
    # Macrodata's method first: it is the comparison the run is for
    try:
        res["sheets"] = {"qwen4-35b-a3b": run_sheets("qwen4-35b-a3b", MODELS["qwen4-35b-a3b"], eps)}
    except Exception as e:  # noqa: BLE001
        res.setdefault("errors", {})["sheets"] = f"{type(e).__name__}: {e}"
    save()
    for name, model in MODELS.items():
        try:
            res["models"][name] = run_model(name, model, eps)
        except Exception as e:  # noqa: BLE001
            res.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"
        save()
    good = {n: m for n, m in res["models"].items() if "episodes" in m}
    res["models"] = good
    if good:
        try:
            judge_all(eps)
        except Exception as e:  # noqa: BLE001
            res.setdefault("errors", {})["judge"] = f"{type(e).__name__}: {e}"
    res["finished"] = time.strftime("%H:%M:%S")
    save()


if __name__ == "__main__":
    main()
