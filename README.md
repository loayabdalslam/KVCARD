# KVCARD

[![Format](https://img.shields.io/badge/format-surgy--kvcart--v1-111827?style=flat-square)](surgy_minimal.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776ab?style=flat-square)](surgy_minimal.py)
[![Dependencies](https://img.shields.io/badge/deps-numpy-013243?style=flat-square)](surgy_minimal.py)

Zero-training, read-only (`.kvcart`) knowledge cartridges for any LLM — supporting both **full-cartridge injection (`--full`)** and **SVD slot routing (`top-k`)** in a single dependency-light Python file.

Includes a precompiled reference cartridge: **`World News Through December 25, 2026`** (`75.00 KB`, `59` slots, `rank=48`, `88.47%` explained variance).

---

## Why KVCARD

Fine-tuning bakes ephemeral knowledge into model weights. Always-on vector databases add infrastructure overhead when you only want to attach a portable snapshot of facts and cleanly remove it afterward.

**KVCARD** packages a document into a single gzipped `.kvcart` artifact containing quantized `int8` truncated SVD factors (`U_r`, `S_r`, `V_r`) alongside self-contained text slots. At inference time you can:

- **Mount** a cartridge into memory without touching base weights (`ΔW = 0.0000`).
- **Inject everything (`--full`)** directly into the model context when you want zero retrieval filtering.
- **Route (`top-k`)** only the highest-resonance slots using SVD similarity (`65%`) blended with lexical overlap (`35%`) to cut prompt tokens by ~92–96%.
- **Eject** the cartridge cleanly with `0.0%` residual state.

Works out of the box with **Ollama**, **LM Studio**, **OpenAI**, **OpenRouter**, or any OpenAI-compatible chat endpoint.

```mermaid
flowchart LR
    Doc["Source Text (.txt / .md)"] --> Emb["blake2b Signed TF-IDF\naligned to d_model"]
    Emb --> SVD["Truncated SVD\nU_r, S_r, V_r (int8)"]
    SVD --> Cart[".kvcart (gzip JSON)"]
    Cart --> Mount["mount()"]
    Mount --> Full["--full\nAll 59/59 slots"]
    Mount --> Route["route(query, top_k)\n65% SVD + 35% lexical"]
    Full --> LLM["Any LLM\n(ΔW = 0.0000)"]
    Route --> LLM
    LLM --> Eject["eject()\n0.0% residual leak"]
```

---

## Quickstart

### Install

```bash
git clone https://github.com/loayabdalslam/KVCARD.git
cd KVCARD
pip install numpy
```

### Inspect the included cartridge (no LLM required)

```bash
python surgy_minimal.py
```

### Inject the FULL cartridge into a local Ollama model (all 59/59 slots)

```bash
python surgy_minimal.py \
  --ask --full --num-ctx 12288 \
  --model gemma3:1b \
  --query "What were Grand Theft Auto VI day-one sales and release date?"
```

### Use routed `top-k` mode (92–96% fewer prompt tokens)

```bash
python surgy_minimal.py \
  --ask --top-k 3 \
  --model gemma3:1b \
  --query "Who won the 2026 FIFA World Cup and the Golden Boot?"
```

### Use with OpenAI / OpenRouter / LM Studio

```bash
export OPENAI_API_KEY="sk-..."
python surgy_minimal.py \
  --ask --full \
  --api-base "https://api.openai.com/v1/chat/completions" \
  --model "gpt-4o-mini" \
  --query "Summarize the December 23-25, 2026 Strait of Hormuz developments."
```

For LM Studio, pass `--api-base "http://127.0.0.1:1234/v1/chat/completions" --model "local-model"`.

### Compile your own `.kvcart`

```bash
python surgy_minimal.py \
  --compile path/to/notes.md \
  --name "My Notes" \
  --out cartridges/my_notes.kvcart \
  --d-model 1536 \
  --rank 48
```

---

## Python API

```python
from surgy_minimal import SurgyCartridge

cart = SurgyCartridge().mount("cartridges/world_news_2026_12_25.kvcart")

# Option A: send every slot directly (no top-k filtering)
reply, slots, prompt_tokens, out_tokens = cart.ask(
    "What were Grand Theft Auto VI day-one sales and release date?",
    model="gemma3:1b",
    full=True,
    num_ctx=12288,
)

# Option B: route only the top-3 matching slots
reply, slots, prompt_tokens, out_tokens = cart.ask(
    "Who won the 2026 FIFA World Cup and the Golden Boot?",
    model="gemma3:1b",
    top_k=3,
)

# Eject cleanly (0.0% residual leak)
cart.eject()
assert cart.all_slots() == []
```

---

## Local Benchmark (`gemma3:1b` via Ollama)

Measured directly on `cartridges/world_news_2026_12_25.kvcart` (`59` slots, `75.00 KB`) with `temperature=0.1` and `num_ctx=12288`:

| Mode | Prompt Tokens | Latency | Example Observation |
|---|---:|---:|---|
| **Base** (no cartridge) | `44` | `20.8s` *(cold)* | Hallucinated generic Strait of Hormuz/Ukraine summary; reported a Nov 2023 cutoff. |
| **Full** (`59/59` slots, `--full`) | `4,998–5,009` | `30.6s` *(cold)*, `0.9–1.9s` *(cached)* | Exact on GTA VI (`Nov 19, 2026`, `$3.79B` day-one). On a 1B model, flat 5k-token context caused cross-slot blending (e.g., conflated Rodri with Golden Boot; mixed Physics and Medicine Nobel winners). |
| **Routed** (`top-3` slots) | `182–411` | `1.7–3.1s` | **92–96% fewer prompt tokens.** Exact on World Cup (`Spain`, `Kylian Mbappé`) and Strait of Hormuz tankers (`4` mines, `3` Basra, `$700M`). Small-model error: read Economics (`[51]`) instead of Physics (`[46]`) for Q3 despite `[46]` ranking #1. |
| **Ejected** (`0/59` slots) | `35` | `0.9s` | Immediately reverted to `"Argentina won the 2026 FIFA World Cup and Lionel Messi won the Golden Boot"` — confirming `0.0%` residual leak (`ΔW = 0.0000`). |

**Takeaway:** `--full` guarantees every slot reaches the model and works best on larger models (4B+/frontier). `top-k` routing dramatically reduces prompt tokens and cross-slot interference on small local models (0.5B–1B).

> **Note on Ollama VRAM:** `surgy_minimal.py` automatically falls back to CPU (`num_gpu: 0`) if Ollama returns an HTTP `500` error on large `num_ctx` allocations.

---

## Included Cartridge

| Field | Value |
|---|---|
| File | [`cartridges/world_news_2026_12_25.kvcart`](cartridges/world_news_2026_12_25.kvcart) |
| Source | [`data/world_news_2026_12_25.md`](data/world_news_2026_12_25.md) |
| Name | `World News Through December 25, 2026` |
| Format | `surgy-kvcart-v1` |
| Size | `75.00 KB` (gzipped) |
| Slots | `59` |
| `d_model` | `1536` |
| SVD Rank | `48` |
| Explained Variance | `88.47%` |
| Weight Mutation | `0.0000` (read-only) |

Coverage through **2026-12-25**:

- **December 2026 Daily Log:** Ukraine Christmas ceasefire, Strait of Hormuz mine/tanker incidents, Basra Oil Terminal attacks, Cuba & Taliban reports, Cold Supermoon, China MERS-CoV alert, UNIFIL withdrawal plan, Gaza winter storm, Kulti mine disaster.
- **Middle East & Arab World:** U.S.–Israel–Iran war, Israel's transition from Netanyahu to Gadi Eisenkot, Saudi–UAE strategic divergences, Sudan conflict & polio campaign, Egypt GDP growth (`4.9%–5.1%`), Suez Canal recovery, and the Grand Egyptian Museum.
- **Global Politics & Elections:** Capture of Nicolás Maduro, 76-day U.S. shutdown & 2026 midterms, Andy Burnham succeeding Keir Starmer, Péter Magyar ending Viktor Orbán's tenure in Hungary, Bangladesh election, Japan's record FY2027 budget, Bulgaria joining the euro, UN High Seas Treaty.
- **Economy & Energy:** `$120` oil spike, `400M`-barrel IEA emergency release, `4.7%` global inflation, Federal Reserve hike to `4.00%–4.25%`, FTSE 100 crossing `10,000`.
- **AI & Technology:** OpenAI (`GPT-6 Astra/Sol/Luna`, `GPT-Live 1.2`), Anthropic (`Claude Opus/Sonnet 5.6`, `Haiku 5.5`), Google (`Gemini 4`, `Gemini Helium`), Meta (`Muse`, `Llama 4`), chip export controls, energy grid strain.
- **Science, Space & Nobel Prizes:** NASA `Artemis II` (April 1–10, 2026) and all six 2026 Nobel Prizes (Physics, Medicine, Chemistry, Literature, Peace, Economic Sciences).
- **Climate, Sports & Culture:** `COP31` Antalya deadlock, 2026 heatwaves/wildfires/floods, 48-team FIFA World Cup 2026 (Spain), Milano Cortina 2026 Winter Olympics, `Grand Theft Auto VI` (`$3.79B` day-one), notable deaths.

---

## `.kvcart` Format (`surgy-kvcart-v1`)

A `.kvcart` file is a `gzip`-compressed UTF-8 JSON document containing:

| Key | Type | Description |
|---|---|---|
| `format` | `string` | Format identifier (`"surgy-kvcart-v1"`) |
| `id`, `name`, `domain`, `tenant` | `string` | Cartridge metadata |
| `hash` | `string` | Short SHA-256 integrity tag |
| `read_only`, `weight_mutation` | `bool`, `float` | Read-only marker (`true`, `0.0`) |
| `d_model`, `rank`, `num_chunks` | `int` | Projection dimension, SVD rank, and slot count |
| `explained_variance_pct` | `float` | Energy retained by the top-`r` singular values |
| `singular_values` | `float[]` | Top-`r` singular values (`S_r`) |
| `u_q8`, `u_scale`, `u_shape` | `str`, `float`, `int[2]` | Base64 `int8`-quantized `U_r` matrix |
| `v_q8`, `v_scale`, `v_shape` | `str`, `float`, `int[2]` | Base64 `int8`-quantized `V_r` matrix |
| `anchors` | `string[]` | Self-contained text slots injected into prompts |

---

## Design Notes & Tradeoffs

- **What it is:** A minimal, zero-training, portable knowledge cartridge using signed `blake2b` TF-IDF projections aligned to `d_model`, `int8`-quantized truncated SVD factors for fast slot routing, and direct text-slot injection. Because it operates purely through the model's context interface, one `.kvcart` file works across any model architecture and API.
- **What it is not:** Despite the `.kvcart` extension, this format does **not** store trained LoRA weights or model-specific `past_key_values` tensors extracted from transformer layers. True latent prefix or KV-cache injection requires binding directly to a specific base model's weights and attention layers.

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--cartridge PATH` | `cartridges/world_news_2026_12_25.kvcart` | Path to `.kvcart` file |
| `--query TEXT` | *(sample queries)* | Question to route or send |
| `--full` | `false` | Inject every slot in the cartridge directly (ignores `--top-k`) |
| `--top-k N` | `5` | Number of slots to route when `--full` is not set |
| `--ask` | `false` | Call an LLM endpoint with the constructed prompt |
| `--model ID` | `gemma3:1b` | Model name for Ollama or remote API |
| `--api-base URL` | `http://127.0.0.1:11434/api/chat` | Ollama `/api/chat` or OpenAI-compatible `/v1/chat/completions` |
| `--api-key KEY` | `$OPENAI_API_KEY` | Bearer token for remote APIs |
| `--num-ctx N` | `12288` | Ollama context window size |
| `--compile FILE` | — | Compile a `.txt` or `.md` file into a `.kvcart` artifact |
| `--name NAME` | `Custom Cartridge` | Display name for `--compile` |
| `--out PATH` | `custom.kvcart` | Output path for `--compile` |
| `--d-model N` | `1536` | Projection dimension for `--compile` |
| `--rank N` | `48` | Truncated SVD rank for `--compile` |

---

## Repository Structure

```text
KVCARD/
├── surgy_minimal.py                     # Single-file compiler, router, and LLM client
├── cartridges/
│   └── world_news_2026_12_25.kvcart     # Compiled World News cartridge (75 KB, 59 slots)
├── data/
│   └── world_news_2026_12_25.md         # Curated English source archive
├── LICENSE                              # MIT License
└── README.md
```

---

## License

[MIT](LICENSE)
