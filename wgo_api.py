"""WGO-Bench segmentation for API models in the same harness as wgo_bench.py's contact-sheet run:
Macrodata's contact sheets (Refiner: 0.5 s, 224 px tiles, 20 per sheet), Refiner's default
prompt with the episode instruction, JSON-schema answer, temperature 0.1, provider-default
reasoning; scored with wgo_bench.py's parser and matcher (pooled, HomER, equal-weight average).

Runs on a laptop against any OpenAI-compatible endpoint (OpenRouter by default). Public data
only (WGO-Bench, CC BY-NC-SA, evaluation). Answers are cached per model, so a rerun resumes.

    OPENROUTER_API_KEY=... uv run --with av --with pillow --with pyarrow \
        python wgo_api.py google/gemini-4-carbon moonshotai/kimi-k3.1-pro

COST_PROBE=10 reruns every tenth episode without touching the cache and writes OpenRouter's billed
cost per video hour to costs.json. EPISODES=id,id runs only those episodes (a trial; their answers
are kept). SERVICE_TIER=flex asks OpenRouter for its half-price tier; costs.json then keeps the
standard-price cost next to the billed one, so models stay comparable. score.py computes every
reported number from answers/.
"""

import base64
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("WORK", tempfile.mkdtemp())  # wgo_bench makes its results dir on import
sys.path.insert(0, str(HERE))
import direct  # noqa: E402
import wgo_bench as wb  # noqa: E402

BASE = os.environ.get("API_BASE", "https://openrouter.ai/api/v1")
_KEY_FILE = Path.home() / ".config" / "openrouter" / "key"
KEY = (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("API_KEY")
       or (_KEY_FILE.read_text().strip() if _KEY_FILE.exists() else ""))
OUT = HERE / "answers" / "contact-sheets"  # one {episode id: answer} file per model; rerunning resumes from it
SECTION = "contact_sheets"  # costs.json section; native_video.py sets "native_video"
AT_ONCE = int(os.environ.get("AT_ONCE", 8))


USAGE: list[dict] = []  # one entry per answered request: model, episode, tokens, OpenRouter's billed cost


def ask(model: str, parts: list, schema: bool = True, ep: str = "", extra: dict | None = None) -> str:
    if direct.handles(model, parts):  # not on OpenRouter, or not with this input
        return direct.ask(model, parts, wb.SHEET_SCHEMA if schema else None, float(os.environ.get("TEMPERATURE", 0.1)),
                          int(os.environ.get("MAX_TOKENS", 8192)), ep, USAGE)
    body = {"model": model, "messages": [{"role": "user", "content": parts}],
            "temperature": float(os.environ.get("TEMPERATURE", 0.1)),
            "max_tokens": int(os.environ.get("MAX_TOKENS", 8192)), "usage": {"include": True}, **(extra or {})}
    if os.environ.get("SERVICE_TIER"):
        body["service_tier"] = os.environ["SERVICE_TIER"]
    if schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "result", "strict": True, "schema": wb.SHEET_SCHEMA}}
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                          "User-Agent": "wgo-bench-eval/1.0"})
    err = ""
    for attempt in range(4):
        try:
            d = json.loads(urllib.request.urlopen(req, timeout=600).read())
            if "error" in d:  # e.g. Gemini's PROHIBITED_CONTENT block, returned with HTTP 200
                code = (d["error"].get("metadata") or {}).get("provider_code") or d["error"].get("code")
                return f"BLOCKED {code}"
            u = d.get("usage") or {}
            flex = {"billed": u.get("cost"), "service_tier": "flex"} if d.get("service_tier") == "flex" else {}
            USAGE.append({"model": model, "id": ep, "cost": (u.get("cost") or 0) * 2 if flex else u.get("cost"),
                          **flex, "prompt_tokens": u.get("prompt_tokens"),
                          "completion_tokens": u.get("completion_tokens"),
                          "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")})
            ch = (d.get("choices") or [{}])[0]
            return (ch.get("message") or {}).get("content") or f"EMPTY {ch.get('finish_reason')}"
        except urllib.error.HTTPError as e:
            err = f"ERROR HTTP {e.code}: {e.read().decode()[:300]}"
            if e.code == 403 and "PROHIBITED_CONTENT" in err:  # the same block, returned as HTTP 403 since Dec 2026
                return "BLOCKED PROHIBITED_CONTENT"
            if e.code == 400 and schema:  # provider without JSON-schema support: plain prompt, same parser
                return ask(model, parts, schema=False, ep=ep)
            if e.code in (401, 402, 403, 404):
                return err
        except Exception as e:  # noqa: BLE001
            err = f"ERROR {type(e).__name__}: {e}"
        time.sleep(10 * (attempt + 1))
    return err


def requality(jpegs: list[bytes], quality: int) -> list[bytes]:
    """Refiner's fallback for a blocked prompt: the same sheets at a lower JPEG quality."""
    import io

    from PIL import Image

    out = []
    for j in jpegs:
        b = io.BytesIO()
        Image.open(io.BytesIO(j)).save(b, format="JPEG", quality=quality, subsampling=2)
        out.append(b.getvalue())
    return out


def log_usage(model: str, rows: list[dict]) -> None:
    """Billed cost per video hour over the episodes this call answered (costs.json)."""
    import io

    import av

    mine = [u for u in USAGE if u["model"] == model]
    f = HERE / "costs.json"
    allc = json.loads(f.read_text()) if f.exists() else {}
    costs = allc.setdefault(SECTION, {})
    if not os.environ.get("COST_PROBE") and model in costs:  # a retry adds to the full run's record
        mine = costs[model]["requests"] + mine  # every billed request counts, retries included
    ids = {u["id"] for u in mine}
    secs = sum(float(av.open(io.BytesIO(r["video"])).duration) / 1e6 for r in rows if r["id"] in ids)
    usd = sum(u["cost"] or 0 for u in mine)
    costs[model] = {"episodes": len(ids), "video_s": round(secs, 1), "usd": round(usd, 4),
                    "usd_per_video_hour": round(usd / secs * 3600, 3) if secs else None,
                    "max_tokens": int(os.environ.get("MAX_TOKENS", 8192)), "requests": mine}
    f.write_text(json.dumps(allc, indent=1) + "\n")
    print(model, "cost", costs[model]["usd"], "USD for", costs[model]["episodes"], "episodes,",
          costs[model]["usd_per_video_hour"], "USD per video hour", flush=True)


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if not KEY and any(not direct.handles(m, []) for m in sys.argv[1:]):
        raise SystemExit("set OPENROUTER_API_KEY (or API_BASE and API_KEY)")
    rows = pq.read_table(hf_hub_download("macrodata/WGO-Bench", "data/annotations.parquet", repo_type="dataset"),
                         columns=["id", "video", "instruction", "segments"]).to_pylist()
    src = {r["id"]: r["id"].split("_")[0].lower() for r in rows}
    for r in rows:
        if src[r["id"]] not in ("homer", "galaxea"):
            src[r["id"]] = "robointer"
    OUT.mkdir(parents=True, exist_ok=True)
    probe = int(os.environ.get("COST_PROBE", 0))  # >0: rerun every (100/N)th episode for cost only
    only = set(filter(None, os.environ.get("EPISODES", "").split(",")))  # a trial on a few episode ids
    sample = rows[:: max(1, len(rows) // probe)] if probe else [r for r in rows if not only or r["id"] in only]
    summary = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
    for model in sys.argv[1:]:
        f = OUT / (model.replace("/", "__") + ".json")
        cache = json.loads(f.read_text()) if f.exists() else {}

        def one(r: dict, model: str = model, cache: dict = cache) -> None:
            if not probe and r["id"] in cache and not cache[r["id"]].startswith(("ERROR", "EMPTY")):
                return  # answers and blocks are final; errors are retried
            text = wb.SHEET_PROMPT + (f"\nEpisode instruction: {r['instruction']}\n" if r["instruction"].strip() else "")
            sheets = wb.contact_sheets(r["video"])

            def parts_for(jpegs: list[bytes]) -> list:
                return [{"type": "text", "text": text}] + [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(j).decode()}}
                    for j in jpegs]

            a = ask(model, parts_for(sheets), ep=r["id"])
            if a.startswith("BLOCKED"):  # Refiner retries once at JPEG 70, then scores it as no segments
                a = ask(model, parts_for(requality(sheets, 70)), ep=r["id"])
            if probe:  # cost probe: answers are not scored or cached
                print(model, r["id"], "probe", a[:60].replace("\n", " "), flush=True)
                return
            cache[r["id"]] = a
            f.write_text(json.dumps(cache))
            print(model, r["id"], cache[r["id"]][:80].replace("\n", " "), flush=True)

        with ThreadPoolExecutor(AT_ONCE) as pool:
            list(pool.map(one, sample))
        if USAGE:
            log_usage(model, sample if probe else rows)
        if probe:
            continue
        scores = {}
        tot = [0, 0, 0]
        for s in ("homer", "galaxea", "robointer"):
            tp = n_pred = n_gold = 0
            for r in rows:
                if src[r["id"]] != s:
                    continue
                pred = wb.parse_segments(cache.get(r["id"], ""))
                tp += len(wb.match(pred, r["segments"]))
                n_pred += len(pred)
                n_gold += len(r["segments"])
            scores[s] = wb.f1(tp, n_pred, n_gold)
            tot = [tot[0] + tp, tot[1] + n_pred, tot[2] + n_gold]
        summary[model] = {"pooled_segment_f1": wb.f1(*tot), "subset_average": round(sum(scores.values()) / 3, 4),
                          "by_source": scores, "failed": sum(v.startswith(("ERROR", "EMPTY")) for v in cache.values()),
                          "blocked": sum(v.startswith("BLOCKED") for v in cache.values())}
        print(json.dumps({model: summary[model]}), flush=True)
    if probe:
        return
    done = {m: summary[m] for m in sys.argv[1:] if m in summary}  # re-read: another run may have written since
    latest = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
    (OUT / "summary.json").write_text(json.dumps({**latest, **done}, indent=2) + "\n")


if __name__ == "__main__":
    main()
