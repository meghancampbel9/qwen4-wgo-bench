"""WGO-Bench with native video input: each whole episode re-encoded at 2 fps and 448 px wide, sent as one
video with a short segmentation prompt, to any OpenAI-compatible endpoint.

- API models (OpenRouter, the default endpoint): temperature 0.1, provider-default reasoning, 32,768
  output tokens, as for the contact-sheet runs (wgo_api.py). Billed cost goes to costs.json.
- GPT-6.3 Astra takes no raw video: the same MP4 goes through OpenAI's video_read tool (direct.py).
- Self-hosted Qwen models (vLLM with `--limit-mm-per-prompt '{"video":1,"image":0}'
  --max-model-len 32768`): point API_BASE at the server; temperature 0 and thinking off.

Answers go to answers/native-video/<model>.json in WGO-Bench's {"segments": [...]} form; rerunning
resumes, retrying only errors and empty answers. score.py scores them.

    OPENROUTER_API_KEY=... MAX_TOKENS=32768 uv run --with av --with pillow --with pyarrow \\
        --with huggingface_hub python native_video.py google/gemini-3.8-flash
    API_BASE=http://127.0.0.1:8000/v1 TEMPERATURE=0 SELF_HOSTED=1 MAX_TOKENS=2048 \\
        python native_video.py <served model name> <answers file name>
"""

import base64
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wgo_api as api  # noqa: E402

FPS, WIDTH = 2, 448
PROMPT = ("Split this egocentric clip into consecutive manipulation actions. Reply with only a JSON array of "
          '{"start": s, "end": s, "action": text}, times in seconds from the start of the clip with one '
          "decimal, in order, covering the clip. Each action names the hand or hands, the verb and the objects.")
OUT = HERE / "answers" / "native-video"


def encode(mp4: bytes) -> bytes:
    """The episode at FPS frames per second, WIDTH px wide (height a multiple of 32), as H.264 MP4."""
    import av

    frames, nxt = [], 0.0
    with av.open(io.BytesIO(mp4)) as src:
        for fr in src.decode(src.streams.video[0]):
            if fr.time is not None and fr.time + 1e-6 >= nxt:
                h = round(WIDTH * fr.height / fr.width / 32) * 32
                frames.append(fr.to_image().resize((WIDTH, h)))
                nxt += 1.0 / FPS
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as dst:
        vs = dst.add_stream("libx264", rate=FPS)
        vs.width, vs.height, vs.pix_fmt = frames[0].width, frames[0].height, "yuv420p"
        for im in frames:
            for p in vs.encode(av.VideoFrame.from_image(im)):
                dst.mux(p)
        for p in vs.encode():
            dst.mux(p)
    return buf.getvalue()


def parse(text: str) -> list[dict]:
    t = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        v = json.loads(t[t.index("["):t.rindex("]") + 1])
        return [{"start": float(x["start"]), "end": float(x["end"]), "action": str(x.get("action", ""))} for x in v]
    except Exception:  # noqa: BLE001
        return []


def as_wgo(segs: list[dict]) -> str:
    return json.dumps({"segments": [{"start_sec": round(s["start"], 2), "end_sec": round(s["end"], 2),
                                     "subtask": s["action"]} for s in segs if s["end"] > s["start"]]})


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    model = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else model.replace("/", "__")
    self_hosted = bool(os.environ.get("SELF_HOSTED"))
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if self_hosted else None
    rows = pq.read_table(hf_hub_download("macrodata/WGO-Bench", "data/annotations.parquet", repo_type="dataset"),
                         columns=["id", "video"]).to_pylist()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.json"
    answers = json.loads(f.read_text()) if f.exists() else {}
    todo = [r for r in rows if str(answers.get(r["id"], "ERROR")).startswith(("ERROR", "EMPTY"))]
    only = set(filter(None, os.environ.get("EPISODES", "").split(",")))  # a trial on a few episode ids
    todo = [r for r in todo if not only or r["id"] in only]

    def one(r: dict) -> None:
        url = "data:video/mp4;base64," + base64.b64encode(encode(r["video"])).decode()
        parts = [{"type": "video_url", "video_url": {"url": url}}, {"type": "text", "text": PROMPT}]
        a = api.ask(model, parts, schema=False, ep=r["id"], extra=extra)
        answers[r["id"]] = a if a.startswith(("ERROR", "EMPTY", "BLOCKED")) else as_wgo(parse(a))

    with ThreadPoolExecutor(api.AT_ONCE) as ex:
        list(ex.map(one, todo))
    f.write_text(json.dumps(answers, indent=1) + "\n")
    if not self_hosted:
        api.SECTION = "native_video"
        api.log_usage(model, rows)
    bad = [r["id"] for r in rows if str(answers.get(r["id"], "ERROR")).startswith(("ERROR", "EMPTY", "BLOCKED"))]
    print(f"{model}: {len(rows) - len(bad)}/{len(rows)} answered")


if __name__ == "__main__":
    main()
