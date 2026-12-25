# Surgy Latent Cartridge — Full Idea in One Minimal Script (.kvcart)
# Zero-Training | Zero-Weight-Edit (ΔW = 0.0000) | Plug & Eject (0% residual leak)
# Pipeline: Text -> Hash TF-IDF (d_model) -> Truncated SVD (int8) -> Route top-k -> Inject -> Eject

import argparse, base64, gzip, hashlib, json, math, os, pathlib, re, struct, urllib.request
from collections import Counter
import numpy as np

_AR_DIAC = re.compile(r"[\u064B-\u065F\u0670]")
_TOK_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_STOP = {
    "the","and","for","with","that","this","from","are","was","were","has","have","had","not","but","can","will","all",
    "any","into","more","than","then","also","use","using","per","its","their","who","what","when","where","which","how",
    "is","in","on","at","of","to","by","or","as","an","be","it",
    "في","من","على","الي","عن","مع","هو","هي","ان","او","لا","ما","كل","هذا","هذه","ذلك","التي","الذي","عند","خلال","حتي",
    "قد","تم","كان","يكون","بعد","قبل","بين","كما","لكن","غير",
}

def tokenize(text):
    out, fb = [], []
    for tok in _TOK_RE.findall(text or ""):
        t = _AR_DIAC.sub("", tok.lower()).translate(str.maketrans("أإآةى", "اااهي"))
        if len(t) > 4 and t.startswith("ال") and re.match(r"[\u0600-\u06FF]", t[2]):
            t = t[2:]
        if len(t) >= 2:
            fb.append(t)
            if t not in _STOP: out.append(t)
    return out or fb

def _hash_feat(term, d_model):
    val = struct.unpack("<Q", hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest())[0]
    return val % d_model, (1.0 if ((val >> 63) & 1) == 0 else -1.0)

def embed(texts, d_model=896):
    """Signed blake2b TF-IDF projection aligned to d_model (compatible with Surgy .kvcart)."""
    docs = [tokenize(t) for t in texts]
    n = len(docs)
    df = Counter(t for d in docs for t in set(d))
    mat = np.zeros((n, d_model), dtype=np.float32)
    for i, toks in enumerate(docs):
        if not toks: continue
        tf, total = Counter(toks), float(len(toks))
        for term, cnt in tf.items():
            w = ((cnt / total) ** 0.7) * (math.log((1.0 + n) / (1.0 + df[term])) + 1.0)
            idx, s = _hash_feat(term, d_model)
            mat[i, idx] += s * w
            if len(term) >= 4:
                for k in range(min(len(term) - 2, 6)):
                    gi, gs = _hash_feat("g:" + term[k:k+3], d_model)
                    mat[i, gi] += gs * w * 0.25
        norm = np.linalg.norm(mat[i])
        if norm > 1e-8: mat[i] /= norm
    return mat

def chunk_text(text, max_chars=460):
    """Split text into clean line/paragraph chunks without cutting words or facts."""
    chunks = []
    for raw in re.split(r"\r?\n+", (text or "").strip()):
        ln = raw.strip()
        if not ln or ln.startswith(("---", "#")):
            continue
        if len(ln) <= max_chars:
            chunks.append(ln)
        else:
            cur = ""
            for sent in re.split(r"(?<=[.!?؟])\s+", ln):
                if cur and len(cur) + len(sent) + 1 > max_chars:
                    chunks.append(cur.strip()); cur = sent
                else:
                    cur = f"{cur} {sent}".strip()
            if cur: chunks.append(cur.strip())
    return chunks

def _q8(arr):
    scale = (float(np.max(np.abs(arr))) / 127.0) if arr.size else 1.0
    scale = scale if scale > 1e-9 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode("ascii"), round(scale, 8)

def _dq8(b64, scale, shape):
    return np.frombuffer(base64.b64decode(b64), dtype=np.int8).astype(np.float32).reshape(shape) * float(scale)

# 1) COMPILE: Document -> .kvcart (int8 SVD factors + compact text anchors)
def compile_kvcart(name, text, out_path, d_model=1536, rank=32, tenant="default", domain="general", max_chars=460):
    chunks = chunk_text(text, max_chars=max_chars)
    if not chunks:
        raise ValueError("Input text produced zero chunks.")
    E = embed(chunks, d_model)
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    r = max(1, min(int(rank), len(S), 128))
    u_q8, u_scale = _q8(U[:, :r])
    v_q8, v_scale = _q8(Vt[:r, :])
    total_e = float(np.sum(S ** 2)) + 1e-12
    explained_pct = round(float(np.sum(S[:r] ** 2) / total_e * 100.0), 2)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "surgy-kvcart-v1", "id": out.stem, "name": name,
        "tenant": tenant, "domain": domain, "read_only": True, "weight_mutation": 0.0,
        "hash": "kv:" + hashlib.sha256((text + str(d_model) + str(r)).encode("utf-8")).hexdigest()[:12],
        "d_model": int(d_model), "rank": r, "num_chunks": len(chunks),
        "raw_bytes": len(text.encode("utf-8")), "raw_tokens": max(1, math.ceil(len(text) / 3.6)),
        "explained_variance_pct": explained_pct,
        "singular_values": [round(float(x), 5) for x in S[:r]],
        "top_terms": [t for t, _ in Counter(tokenize(text)).most_common(32)],
        "u_shape": [len(chunks), r], "v_shape": [r, int(d_model)],
        "u_q8": u_q8, "u_scale": u_scale, "v_q8": v_q8, "v_scale": v_scale,
        "anchors": chunks,
    }
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(payload, f, ensure_ascii=False)
    return payload, out.stat().st_size

# 2) RUNTIME: Plug / Route / Ask (ΔW = 0.0000) / Eject (0% residual leak)
class SurgyCartridge:
    def __init__(self):
        self.meta = self.U_r = self.S_r = self.V_r = None

    def mount(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            p = json.load(f)
        self.meta = p
        self.U_r = _dq8(p["u_q8"], p["u_scale"], tuple(p["u_shape"]))
        self.V_r = _dq8(p["v_q8"], p["v_scale"], tuple(p["v_shape"]))
        self.S_r = np.array(p["singular_values"], dtype=np.float32)
        return self

    def eject(self):
        self.meta = self.U_r = self.S_r = self.V_r = None  # 0.0% residual leak

    def route(self, query, top_k=5):
        """SVD resonance (65%) + lexical overlap (35%) -> only top-k compact slots."""
        if not self.meta: return []
        q_vec = embed([query], self.meta["d_model"])[0]
        scores = (self.U_r * self.S_r) @ (self.V_r @ q_vec)
        q_toks = set(tokenize(query))
        ranked = []
        for i, anchor in enumerate(self.meta["anchors"]):
            ov = len(q_toks & set(tokenize(anchor))) / max(1, len(q_toks))
            ranked.append((float(scores[i]) * 0.65 + ov * 0.35, i, anchor))
        ranked.sort(reverse=True)
        return [{"slot": i, "score": round(sc, 4), "text": txt} for sc, i, txt in ranked[:top_k]]

    def build_system_prompt(self, query, top_k=5):
        if not self.meta:
            return "Answer concisely and accurately.", []
        hits = self.route(query, top_k=top_k)
        ctx = "\n".join(f"[Slot {x['slot']}] {x['text']}" for x in hits)
        return (
            f"Cartridge [{self.meta['name']}]:\n{ctx}\n\n"
            "Answer accurately using ONLY the relevant cartridge slots above. "
            "Respond in the same language as the user's question.",
            hits,
        )

    def ask(self, query, model="qwen2.5-coder:0.5b", top_k=5,
            api_base="http://127.0.0.1:11434/api/chat", api_key=None, timeout=90):
        """Works with Ollama (/api/chat) OR any OpenAI-compatible endpoint (/v1/chat/completions)."""
        system, hits = self.build_system_prompt(query, top_k=top_k)
        headers = {"Content-Type": "application/json"}
        if api_key: headers["Authorization"] = f"Bearer {api_key}"
        is_ollama = "/api/chat" in api_base
        payload = {
            "model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": query}],
        }
        payload["options" if is_ollama else "temperature"] = {"temperature": 0.1} if is_ollama else 0.1
        req = urllib.request.Request(api_base, json.dumps(payload).encode("utf-8"), headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        reply = data["message"]["content"] if is_ollama else data["choices"][0]["message"]["content"]
        return reply.strip(), hits

    # Convenience alias
    def ask_ollama(self, query, model="qwen2.5-coder:0.5b", top_k=5):
        reply, _ = self.ask(query, model=model, top_k=top_k)
        return reply

# 3) CLI: python surgy_minimal.py [--cartridge ...] [--query ...] [--ask] [--compile ...]
def _main():
    default_cart = pathlib.Path(__file__).parent / "cartridges" / "world_news_2026_12_25.kvcart"
    ap = argparse.ArgumentParser(description="Surgy Latent Cartridge (.kvcart) — Minimal CLI")
    ap.add_argument("--cartridge", default=str(default_cart), help="Path to .kvcart file")
    ap.add_argument("--query", help="Query to route against the mounted cartridge")
    ap.add_argument("--top-k", type=int, default=5, help="Number of latent slots to inject")
    ap.add_argument("--ask", action="store_true", help="Send routed context to an LLM")
    ap.add_argument("--model", default="qwen2.5-coder:0.5b", help="Model name (Ollama / OpenAI-compat)")
    ap.add_argument("--api-base", default="http://127.0.0.1:11434/api/chat", help="Chat endpoint URL")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional API key")
    ap.add_argument("--compile", dest="compile_src", help="Compile a .txt/.md file into a .kvcart")
    ap.add_argument("--name", default="Custom Cartridge", help="Cartridge display name (for --compile)")
    ap.add_argument("--out", default="custom.kvcart", help="Output .kvcart path (for --compile)")
    ap.add_argument("--d-model", type=int, default=1536, help="Embedding dimension (for --compile)")
    ap.add_argument("--rank", type=int, default=32, help="SVD rank (for --compile)")
    ap.add_argument("--domain", default="general", help="Domain tag (for --compile)")
    args = ap.parse_args()

    if args.compile_src:
        text = pathlib.Path(args.compile_src).read_text(encoding="utf-8")
        meta, sz = compile_kvcart(args.name, text, args.out, d_model=args.d_model, rank=args.rank, domain=args.domain)
        print(f"Compiled: {meta['name']} -> {args.out} ({sz/1024:.2f} KB | {meta['num_chunks']} slots | rank={meta['rank']} | explained={meta['explained_variance_pct']}%)")
        return

    cart_path = pathlib.Path(args.cartridge)
    if not cart_path.exists():
        raise SystemExit(f"Cartridge not found: {cart_path}")

    cart = SurgyCartridge().mount(str(cart_path))
    m = cart.meta
    print(f"Mounted: {m['name']} | d_model={m['d_model']} | rank={m['rank']} | slots={m['num_chunks']} | ΔW=0.0000")
    print(f"Size: {cart_path.stat().st_size/1024:.2f} KB | Raw tokens: ~{m.get('raw_tokens', '?')} | Explained variance: {m.get('explained_variance_pct', '?')}%")

    if args.query:
        if args.ask:
            reply, hits = cart.ask(args.query, model=args.model, top_k=args.top_k, api_base=args.api_base, api_key=args.api_key)
            print("\n--- Routed Slots ---")
            for h in hits: print(f"  [Slot {h['slot']}] ({h['score']}) {h['text']}")
            print(f"\n--- Reply ({args.model}) ---\n{reply}")
        else:
            for h in cart.route(args.query, top_k=args.top_k):
                print(f"  [Slot {h['slot']}] ({h['score']}) {h['text']}")
    else:
        for q in ["من فاز بكأس العالم 2026؟", "أخبار ديسمبر 23 و 25 2026 مضيق هرمز", "من فاز بجائزة نوبل في الفيزياء 2026؟"]:
            print(f"\nQ: {q}")
            for h in cart.route(q, top_k=3):
                print(f"  [Slot {h['slot']}] ({h['score']}) {h['text']}")

    cart.eject()
    print("\nEjected -> residual slots:", cart.route("test"))

if __name__ == "__main__":
    _main()
