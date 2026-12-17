# Qwen4-35B-A3B on WGO-Bench: video segmentation, accuracy and cost

We ran [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (open weights, 35B total and
about 3B active parameters) on [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench),
Macrodata's benchmark for splitting robot and egocentric manipulation video into subtasks, next
to six other models. Every model ran on two inputs through the same scorer:

- **Contact sheets:** Macrodata's own method, timestamped frame grids with their default prompt.
- **Native video:** the whole episode as one video at 2 fps, with a short segmentation prompt.

Which input works better depends on the model, so the headline compares each model on its better
input. All runs are untrained: no task fine-tuning.

![Score against cost](charts/wgo_cost_dark.png)

![Scores](charts/wgo_bars_dark.png)

## Results

All 100 episodes and all 743 gold segments. Segment F1 at IoU ≥ 0.75, in percent, pooled over
every segment (the dataset card's metric). Cost is per hour of video, on the better input.

| Model | Weights | Contact sheets | Native video | Better input | Cost / video hour |
|---|---|---|---|---|---|
| Gemini 4 Carbon | closed | **56.8** | 28.5 | 56.8 | $3.11 |
| **Qwen4-35B-A3B** (FP8, self-hosted) | open | 21.8 | **33.7** | **33.7** | **$0.06** |
| Gemini 3.8 Flash | closed | **33.7** | 21.0 | 33.7 | $1.19 |
| Qwen3.8-27B | open | 19.3 | **32.2** | 32.2 | $0.80 |
| Kimi K3.1 Pro | open | **29.9** | 18.0 | 29.9 | $7.19 |
| GLM-5.3-Flash | open | **21.1** | 15.8 | 21.1 | $0.38 |
| Qwen3.5-9B (self-hosted) | open | 12.4 | **13.0** | 13.0 | – |
| Fixed 5.8 s windows (no model) | – | 7.7 | | | – |

The Qwen models score higher on native video (Qwen3.5-9B only just); every other model scores
higher on contact sheets.
Qwen's video processor gives the model each frame's timestamp, while the contact sheets print it
on the frame, which suits the others better (**our reading, not tested further**).

Looser IoU thresholds, boundary F1 within 1 s, the subset scores (HomER, Galaxea,
RoboInter-DROID) and every confidence interval are in [`scores.json`](scores.json).

### How Qwen4-35B-A3B compares

Qwen4-35B-A3B (native video) against each model on its better input, paired bootstrap over the 100
episodes: level with Gemini 3.8 Flash (0.0, 95% CI −6.5 to +7.3), Qwen3.8-27B (+1.6, −5.1 to
+8.6) and Kimi K3.1 Pro (+3.8, −3.3 to +11.6); ahead of GLM-5.3-Flash (+12.6, +5.8 to +20.8)
and Qwen3.5-9B (+20.8, +14.3 to +28.2); behind Gemini 4 Carbon (−23.1, −31.2 to −14.9).
Same-input gaps are in [`scores.json`](scores.json).

**Caveats:** the two inputs use different prompts (Macrodata's for sheets; for video a short
prompt written before these runs and not tuned on WGO-Bench). The self-hosted Qwen models ran
with thinking off, the API models with their default reasoning. GLM-5.3-Flash ran out of output
tokens on 2 video episodes, which count as zero.

### Against Liu et al. (2026)

[Liu et al., arXiv 2612.15254](https://arxiv.org/abs/2612.15254) report WGO-Bench for six MLLMs
under the same convention (first predicted start and last predicted end snapped to the gold
edges, IoU ≥ 0.75), split as Human (HomER) and Robot (equal-weight mean of DROID and Galaxea).
Our runs on their split, from the subset scores in [`scores.json`](scores.json):

| Model | Source | Input | Human | Robot |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (3B active, Apache 2.0) | this repo | native video | **21.7** | **52.2** |
| Qwen-3.8-Max (~95B active, video via API only) | Liu et al. | video mode | 20.7 | 49.0 |
| Gemini 3.8 Flash | this repo | contact sheets | 24.1 | 49.2 |
| Gemini 3.8 Flash | Liu et al. | frame grids | 9.3 | 26.5 |

Prompts, frame grids and matching differ (we match greedily one-to-one, they use
maximum-cardinality matching, so ours can only be equal or lower). Read the Qwen rows as roughly
level, not a win. Our Gemini 3.8 Flash scores are about twice theirs, so the prompt and grid
setup move scores a lot. Both studies find Qwen scoring far higher on native video than on frame
grids.

## Method

**Contact sheets.** Macrodata's method, copied from their
[Refiner](https://github.com/macrodata-labs/refiner) (Apache-2.0):
- a frame every 0.5 s, as 224 px-wide tiles with a timestamp badge;
- 20 tiles per sheet in 5 columns, JPEG quality 95;
- Refiner's shipped default segmentation prompt plus the episode's instruction, a JSON-schema
  answer, temperature 0.1 for every model.

When a provider blocked a prompt, Refiner's fallback ran: one retry at JPEG 70, then the episode
counts as no answer. See `SHEET_PROMPT` in [`wgo_bench.py`](wgo_bench.py).

**Native video.** [`native_video.py`](native_video.py):
- the whole episode re-encoded at 2 fps, 448 px wide (H.264), sent as one video;
- `PROMPT` in that file, no episode instruction, a JSON array of `{start, end, action}`;
- API models: temperature 0.1; self-hosted Qwen models: temperature 0, thinking off.

How each provider samples the video internally (for example, how many frames per second
Gemini reads) is the provider's choice and is not controlled here.

**Models.**
- **Qwen4-35B-A3B:** the official FP8 build, served by vLLM (`vllm/vllm-openai:qwen4` image),
  8 requests at once, thinking off: contact sheets on one RTX PRO 6000 Blackwell (96 GB), native
  video on one L40S (48 GB).
- **Qwen3.5-9B:** BF16 in the same image, on one RTX PRO 6000 (sheets) and one RTX A6000 (video).
- **Every other model:** through [OpenRouter](https://openrouter.ai) with the provider's
  default reasoning setting and an output budget of 32,768 tokens. GLM-5.3-Flash's truncated
  answers were retried at 65,536.

Reasoning was on by default for the API models and off for the self-hosted Qwen models. That
favours the API models, if anything.

**Metric.** Segment F1 at IoU ≥ 0.75, the [dataset card](https://huggingface.co/datasets/macrodata/WGO-Bench)'s
definition:
- the first predicted start and the last predicted end are snapped to the gold episode edges;
- one-to-one greedy matching;
- pooled over all segments;
- labels are ignored.

Macrodata's own scorer is not public, so [`score.py`](score.py) is our implementation of that
definition. Scores from other harnesses can differ by a few points.

**Cost.**
- **API models:** OpenRouter's billed cost (`usage.cost` on each response), divided by the
  hours of video answered, on the model's better input.
  - Contact sheets: Gemini 4 Carbon and Gemini 3.8 Flash on a sample of 10 episodes, Kimi K3.1
    Pro on 6, GLM-5.3-Flash on all 100.
  - Native video: all 100 episodes, every billed request (retries included).
- **Qwen4-35B-A3B:** measured GPU time on native video (230 s for all 100 episodes, model load excluded)
  × $1.09/h (RunPod's price for the L40S) ÷ 1.24 h of video. That server also had an unused
  LoRA adapter loaded, so the figure is if anything high. On contact sheets the same model costs
  $0.05 per video hour on an RTX PRO 6000.

All the figures are in [`costs.json`](costs.json) and [`selfhosted_timing.json`](selfhosted_timing.json).
Self-hosted GPU time and API prices are different kinds of cost. OpenRouter also sells Qwen4-35B-A3B,
and at its listed price our token counts would come to under 1 cent per video hour.

**Baseline.** "Fixed 5.8 s windows" uses no model. It cuts each episode into back-to-back
5.8 s windows (the mean gold segment length), from the first gold start, with the last window
cut at the gold end. It shows how much of the score the metric gives away for free.

## Reproduce

Everything in the tables comes from the saved answers in [`answers/`](answers):

```bash
uv run --with pyarrow --with huggingface_hub --with av --with pillow python score.py
uv run --with matplotlib python chart_wgo.py  "<title>"
uv run --with matplotlib python chart_cost.py "<title>"
```

To rerun the models:

```bash
# API models, contact sheets (resumes from answers/; COST_PROBE=10 measures cost on every tenth episode)
OPENROUTER_API_KEY=... MAX_TOKENS=32768 uv run --with av --with pillow --with pyarrow \
    python wgo_api.py google/gemini-3.8-flash qwen/qwen3.8-27b
# API models, native video
OPENROUTER_API_KEY=... MAX_TOKENS=32768 uv run --with av --with pillow --with pyarrow --with huggingface_hub \
    python native_video.py google/gemini-3.8-flash

# Qwen4-35B-A3B self-hosted: on a GPU machine with vLLM's qwen4 image; writes $WORK/results
WORK=./work python wgo_bench.py
# Qwen3.5-9B on contact sheets only
WORK=./work WGO_SHEETS_ONLY=qwen3.5-9b python wgo_bench.py
# A self-hosted model on native video: serve it with vLLM, then
API_BASE=http://127.0.0.1:8000/v1 SELF_HOSTED=1 TEMPERATURE=0 MAX_TOKENS=2048 \
    python native_video.py <served model name> selfhosted__qwen4-35b-a3b-fp8
```

## Licences

- **Code:** Apache-2.0 ([`LICENSE`](LICENSE)). The contact-sheet settings and the sheet prompt are
  copied from Macrodata's Refiner (Apache-2.0); see [`NOTICE`](NOTICE).
- **Results, answers and charts:** CC BY 4.0.
- **WGO-Bench itself** (videos, instructions, gold segments) is CC BY-NC-SA 4.0 and is **not**
  in this repository. The scripts download it from Hugging Face when they run.
