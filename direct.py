"""Direct provider calls for what OpenRouter cannot serve, behind wgo_api.ask's interface.

- Gemini Robotics ER 2 (not on OpenRouter): the Gemini API's generateContent, both inputs. Images and
  video go inline, as they do through OpenRouter. Needs GEMINI_API_KEY.
- GPT-6.3 Astra on native video only (it takes no raw video input): the same 2 fps MP4 is uploaded to
  OpenAI's Files API and read by the model through the hosted `video_read` tool of the Responses API,
  so the model picks the time ranges, frame rate and frame size itself. Each read is recorded with the
  request in costs.json. The upload is deleted afterwards. Needs OPENAI_API_KEY.

Neither API returns a billed cost, so cost is the response's token usage x the list price below.
"""

import base64
import json
import os
import time
import urllib.error
import urllib.request
import uuid

GEMINI = os.environ.get("GEMINI_BASE", "https://generativelanguage.googleapis.com/v1beta")
OPENAI = os.environ.get("OPENAI_BASE", "https://api.openai.com/v1")
ER2, ASTRA = "google/gemini-robotics-er-2-preview", "openai/gpt-6.3-astra"
# USD per million tokens, read 2026-12-17
ER2_PRICE = {"input": 1.00, "cached": 0.10, "output": 5.00}  # through 2026-12-31; doubles on 2027-01-01
ASTRA_PRICE = {"input": 8.00, "cached": 0.40, "write": 10.00, "output": 40.00}
ASTRA_LONG = {"input": 16.00, "cached": 0.80, "write": 20.00, "output": 60.00}  # above 272,000 input tokens


def handles(model: str, parts: list) -> bool:
    return model == ER2 or (model == ASTRA and any(p["type"] == "video_url" for p in parts))


def _post(url: str, headers: dict, data: bytes, timeout: int, method: str = "POST") -> dict:
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"User-Agent": "wgo-bench-eval/1.0", **headers})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def _split(url: str) -> tuple[str, str]:
    head, data = url.split(",", 1)
    return head.removeprefix("data:").removesuffix(";base64"), data


def gemini(model: str, parts: list, schema: dict | None, temperature: float, max_tokens: int) -> tuple[str, dict]:
    out = []
    for p in parts:
        if p["type"] == "text":
            out.append({"text": p["text"]})
        else:
            mime, data = _split(p[p["type"]]["url"])
            out.append({"inlineData": {"mimeType": mime, "data": data}})
    conf = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if schema:
        conf |= {"responseMimeType": "application/json", "responseJsonSchema": schema}
    d = _post(f"{GEMINI}/models/{model.split('/')[1]}:generateContent",
              {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
              json.dumps({"contents": [{"role": "user", "parts": out}], "generationConfig": conf}).encode(), 600)
    u = d.get("usageMetadata") or {}
    n_in, hit, think = (u.get(k) or 0 for k in ("promptTokenCount", "cachedContentTokenCount", "thoughtsTokenCount"))
    n_out = (u.get("candidatesTokenCount") or 0) + think
    usd = ((n_in - hit) * ER2_PRICE["input"] + hit * ER2_PRICE["cached"] + n_out * ER2_PRICE["output"]) / 1e6
    usage = {"cost": round(usd, 8), "prompt_tokens": n_in, "completion_tokens": n_out, "reasoning_tokens": think}
    block = (d.get("promptFeedback") or {}).get("blockReason")
    if block:
        return f"BLOCKED {block}", usage
    c = (d.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts") or [] if not p.get("thought"))
    if not text and c.get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"):
        return f"BLOCKED {c['finishReason']}", usage
    return text or f"EMPTY {c.get('finishReason')}", usage


def astra_video(model: str, parts: list, max_tokens: int) -> tuple[str, dict]:
    auth = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    mp4 = base64.b64decode(_split(next(p["video_url"]["url"] for p in parts if p["type"] == "video_url"))[1])
    b = uuid.uuid4().hex
    form = (f'--{b}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nuser_data\r\n'
            f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="episode.mp4"\r\n'
            "Content-Type: video/mp4\r\n\r\n").encode() + mp4 + f"\r\n--{b}--\r\n".encode()
    fid = _post(f"{OPENAI}/files", {**auth, "Content-Type": f"multipart/form-data; boundary={b}"}, form, 300)["id"]
    try:
        content = [{"type": "input_video_reference", "execution": "server", "file_id": fid} if p["type"] == "video_url"
                   else {"type": "input_text", "text": p["text"]} for p in parts]
        d = _post(f"{OPENAI}/responses", {**auth, "Content-Type": "application/json"}, json.dumps({
            "model": model.split("/")[1], "tools": [{"type": "video_read", "execution": "server"}],
            "max_output_tokens": max_tokens, "store": False,
            "input": [{"role": "user", "content": content}]}).encode(), 1800)
    finally:
        try:
            _post(f"{OPENAI}/files/{fid}", auth, None, 60, "DELETE")
        except Exception as e:  # noqa: BLE001
            print(f"could not delete upload {fid}: {type(e).__name__}", flush=True)
    u = d.get("usage") or {}
    det = u.get("input_tokens_details") or {}
    n_in, n_out = u.get("input_tokens") or 0, u.get("output_tokens") or 0
    hit, write = det.get("cached_tokens") or 0, det.get("cache_write_tokens") or 0
    p = ASTRA_LONG if n_in > 272_000 else ASTRA_PRICE
    usd = ((n_in - hit - write) * p["input"] + hit * p["cached"] + write * p["write"] + n_out * p["output"]) / 1e6
    items = d.get("output") or []
    usage = {"cost": round(usd, 8), "prompt_tokens": n_in, "completion_tokens": n_out,
             "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens"),
             "cached_tokens": hit, "cache_write_tokens": write,
             "video_reads": [{k: i.get(k) for k in ("start_seconds", "end_seconds", "modalities", "frames")}
                             for i in items if i.get("type") == "video_read_call"]}
    said = [c for i in items if i.get("type") == "message" for c in i.get("content") or []]
    text = "".join(c.get("text", "") for c in said if c.get("type") == "output_text")
    why = (d.get("incomplete_details") or {}).get("reason") or (d.get("error") or {}).get("code") or d.get("status")
    if not text and (why == "content_filter" or any(c.get("type") == "refusal" for c in said)):
        return f"BLOCKED {why}", usage
    return text or f"EMPTY {why}", usage


def ask(model: str, parts: list, schema: dict | None, temperature: float, max_tokens: int, ep: str,
        log: list[dict]) -> str:
    """wgo_api.ask's retry rules; every answered request's usage is appended to log."""
    err = ""
    for attempt in range(4):
        try:
            a, usage = (gemini(model, parts, schema, temperature, max_tokens) if model == ER2
                        else astra_video(model, parts, max_tokens))
            log.append({"model": model, "id": ep, **usage})
            return a
        except urllib.error.HTTPError as e:
            err = f"ERROR HTTP {e.code}: {e.read().decode()[:300]}"
            if e.code == 400 and schema:
                return ask(model, parts, None, temperature, max_tokens, ep, log)
            if e.code in (401, 402, 403, 404):
                return err
        except Exception as e:  # noqa: BLE001
            err = f"ERROR {type(e).__name__}: {e}"
        time.sleep(10 * (attempt + 1))
    return err
