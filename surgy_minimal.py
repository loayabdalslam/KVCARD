"""
Surgy Latent Cartridge (.kvcart) — Single-File Reference Implementation

Zero-training, zero-weight-edit (delta W = 0.0000), plug-and-eject knowledge
cartridges compatible with any LLM (Ollama, OpenAI-compatible APIs, LM Studio).

Pipeline:
  1. compile : text -> chunk -> signed blake2b TF-IDF (d_model) -> SVD (int8) -> .kvcart
  2. mount   : load .kvcart factors & anchors into memory (base weights untouched)
  3. inject  : either full cartridge context (--full) or top-k SVD + lexical routing
  4. eject   : clear cartridge state completely (0.0% residual leak)
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_TOK_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_AR_DIAC = re.compile(r"[\u064B-\u065F\u0670]")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "has", "have", "had", "not", "but", "can", "will", "all", "any", "into",
    "more", "than", "then", "also", "use", "using", "per", "its", "their",
    "who", "what", "when", "where", "which", "how", "is", "in", "on", "at",
    "of", "to", "by", "or", "as", "an", "be", "it",
}


def tokenize(text: str) -> List[str]:
    """Lightweight lowercase tokenizer (supports Latin & Unicode scripts)."""
    out, fallback = [], []
    for tok in _TOK_RE.findall(text or ""):
        t = _AR_DIAC.sub("", tok.lower())
        if len(t) >= 2:
            fallback.append(t)
            if t not in _STOPWORDS:
                out.append(t)
    return out or fallback


def _hash_feature(term: str, d_model: int) -> Tuple[int, float]:
    val = struct.unpack("<Q", hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest())[0]
    return val % d_model, (1.0 if ((val >> 63) & 1) == 0 else -1.0)


def embed(texts: List[str], d_model: int = 1536) -> np.ndarray:
    """Zero-training signed blake2b TF-IDF projection aligned to d_model."""
    docs = [tokenize(t) for t in texts]
    n = len(docs)
    df: Counter = Counter(t for d in docs for t in set(d))
    mat = np.zeros((n, d_model), dtype=np.float32)
    for i, toks in enumerate(docs):
        if not toks:
            continue
        tf = Counter(toks)
        total = float(len(toks))
        for term, cnt in tf.items():
            w = ((cnt / total) ** 0.7) * (math.log((1.0 + n) / (1.0 + df[term])) + 1.0)
            idx, sign = _hash_feature(term, d_model)
            mat[i, idx] += sign * w
            if len(term) >= 4:
                for k in range(min(len(term) - 2, 6)):
                    gi, gs = _hash_feature("g:" + term[k : k + 3], d_model)
                    mat[i, gi] += gs * w * 0.25
        norm = float(np.linalg.norm(mat[i]))
        if norm > 1e-8:
            mat[i] /= norm
    return mat


def chunk_text(text: str, max_chars: int = 480) -> List[str]:
    """Split text into self-contained line/sentence slots without breaking words."""
    chunks: List[str] = []
    for raw in re.split(r"\r?\n+", (text or "").strip()):
        ln = raw.strip()
        if not ln or ln.startswith(("---", "#")):
            continue
        if len(ln) <= max_chars:
            chunks.append(ln)
            continue
        cur = ""
        for sent in re.split(r"(?<=[.!?])\s+", ln):
            if cur and len(cur) + len(sent) + 1 > max_chars:
                chunks.append(cur.strip())
                cur = sent
            else:
                cur = f"{cur} {sent}".strip()
        if cur:
            chunks.append(cur.strip())
    return chunks


def _quantize_i8(arr: np.ndarray) -> Tuple[str, float]:
    max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0
    scale = max_abs / 127.0 if max_abs > 1e-9 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode("ascii"), round(scale, 8)


def _dequantize_i8(b64: str, scale: float, shape: Tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(b64)
    return np.frombuffer(raw, dtype=np.int8).astype(np.float32).reshape(shape) * float(scale)


def compile_kvcart(
    name: str,
    text: str,
    out_path: str | pathlib.Path,
    d_model: int = 1536,
    rank: int = 48,
    tenant: str = "default",
    domain: str = "general",
    max_chars: int = 480,
) -> Tuple[Dict[str, Any], int]:
    """Compile a plain-text or Markdown document into a gzipped .kvcart file."""
    chunks = chunk_text(text, max_chars=max_chars)
    if not chunks:
        raise ValueError("Input text produced zero chunks.")

    matrix = embed(chunks, d_model=d_model)
    U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
    r = max(1, min(int(rank), len(S), 128))
    u_q8, u_scale = _quantize_i8(U[:, :r])
    v_q8, v_scale = _quantize_i8(Vt[:r, :])

    total_energy = float(np.sum(S ** 2)) + 1e-12
    explained_pct = round(float(np.sum(S[:r] ** 2) / total_energy * 100.0), 2)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "surgy-kvcart-v1",
        "id": out.stem,
        "name": name,
        "tenant": tenant,
        "domain": domain,
        "read_only": True,
        "weight_mutation": 0.0,
        "hash": "kv:" + hashlib.sha256((text + str(d_model) + str(r)).encode("utf-8")).hexdigest()[:12],
        "d_model": int(d_model),
        "rank": r,
        "num_chunks": len(chunks),
        "raw_bytes": len(text.encode("utf-8")),
        "raw_tokens": max(1, math.ceil(len(text) / 4.0)),
        "explained_variance_pct": explained_pct,
        "singular_values": [round(float(x), 5) for x in S[:r]],
        "top_terms": [t for t, _ in Counter(tokenize(text)).most_common(32)],
        "u_shape": [len(chunks), r],
        "v_shape": [r, int(d_model)],
        "u_q8": u_q8,
        "u_scale": u_scale,
        "v_q8": v_q8,
        "v_scale": v_scale,
        "anchors": chunks,
    }
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(payload, f, ensure_ascii=False)
    return payload, out.stat().st_size


class SurgyCartridge:
    """Mountable, read-only knowledge cartridge (delta W = 0.0000)."""

    def __init__(self) -> None:
        self.meta: Optional[Dict[str, Any]] = None
        self.U_r: Optional[np.ndarray] = None
        self.S_r: Optional[np.ndarray] = None
        self.V_r: Optional[np.ndarray] = None
        self._force_cpu: bool = False

    def mount(self, path: str | pathlib.Path) -> "SurgyCartridge":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            p = json.load(f)
        self.meta = p
        self.U_r = _dequantize_i8(p["u_q8"], p["u_scale"], tuple(p["u_shape"]))
        self.V_r = _dequantize_i8(p["v_q8"], p["v_scale"], tuple(p["v_shape"]))
        self.S_r = np.array(p["singular_values"], dtype=np.float32)
        return self

    def eject(self) -> None:
        """Unload all cartridge state from memory (0.0% residual leak)."""
        self.meta = self.U_r = self.S_r = self.V_r = None

    def all_slots(self) -> List[Dict[str, Any]]:
        """Return every slot inside the mounted cartridge without filtering."""
        if not self.meta:
            return []
        return [{"slot": i, "score": 1.0, "text": t} for i, t in enumerate(self.meta["anchors"])]

    def route(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Select top-k slots via SVD resonance (65%) + lexical overlap (35%)."""
        if not self.meta or self.U_r is None or self.S_r is None or self.V_r is None:
            return []
        q_vec = embed([query], self.meta["d_model"])[0]
        scores = (self.U_r * self.S_r) @ (self.V_r @ q_vec)
        q_toks = set(tokenize(query))
        ranked = []
        for i, anchor in enumerate(self.meta["anchors"]):
            overlap = len(q_toks & set(tokenize(anchor))) / max(1, len(q_toks))
            ranked.append((float(scores[i]) * 0.65 + overlap * 0.35, i, anchor))
        ranked.sort(reverse=True)
        return [{"slot": i, "score": round(sc, 4), "text": txt} for sc, i, txt in ranked[:top_k]]

    def build_system_prompt(self, query: str, top_k: int = 5, full: bool = False) -> Tuple[str, List[Dict[str, Any]]]:
        if not self.meta:
            return "Answer concisely and accurately.", []
        hits = self.all_slots() if full else self.route(query, top_k=top_k)
        mode = f"FULL {len(hits)}/{self.meta['num_chunks']}" if full else f"TOP-{len(hits)}/{self.meta['num_chunks']}"
        context = "\n".join(f"[{x['slot']}] {x['text']}" for x in hits)
        system = (
            f"Cartridge: {self.meta['name']} ({mode} slots)\n"
            f"{context}\n\n"
            "Answer concisely and accurately using only the facts in the cartridge above."
        )
        return system, hits

    def ask(
        self,
        query: str,
        model: str = "gemma3:1b",
        top_k: int = 5,
        full: bool = False,
        num_ctx: int = 12288,
        api_base: str = "http://127.0.0.1:11434/api/chat",
        api_key: Optional[str] = None,
        timeout: int = 240,
    ) -> Tuple[str, List[Dict[str, Any]], Optional[int], Optional[int]]:
        """Query Ollama (/api/chat) or any OpenAI-compatible endpoint (/v1/chat/completions)."""
        system, hits = self.build_system_prompt(query, top_k=top_k, full=full)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        is_ollama = "/api/chat" in api_base

        def _post(force_cpu: bool) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": query},
                ],
            }
            if is_ollama:
                opts: Dict[str, Any] = {"temperature": 0.1, "num_ctx": int(num_ctx), "num_predict": 256}
                if force_cpu:
                    opts["num_gpu"] = 0
                payload["options"] = opts
            else:
                payload["temperature"] = 0.1
            req = urllib.request.Request(api_base, json.dumps(payload).encode("utf-8"), headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = _post(self._force_cpu)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore").strip()
            if is_ollama and not self._force_cpu and exc.code == 500:
                self._force_cpu = True
                data = _post(True)
            else:
                raise RuntimeError(f"HTTP {exc.code} from {api_base}: {detail or exc.reason}") from exc

        if is_ollama:
            return (
                data["message"]["content"].strip(),
                hits,
                data.get("prompt_eval_count"),
                data.get("eval_count"),
            )
        usage = data.get("usage") or {}
        return (
            data["choices"][0]["message"]["content"].strip(),
            hits,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )


def _main() -> None:
    default_cart = pathlib.Path(__file__).parent / "cartridges" / "world_news_2026_12_25.kvcart"
    ap = argparse.ArgumentParser(description="Surgy Latent Cartridge (.kvcart) CLI")
    ap.add_argument("--cartridge", default=str(default_cart), help="Path to .kvcart file")
    ap.add_argument("--query", help="Question to run against the mounted cartridge")
    ap.add_argument("--top-k", type=int, default=5, help="Slots to route (ignored when --full is set)")
    ap.add_argument("--full", action="store_true", help="Inject every slot in the cartridge directly")
    ap.add_argument("--num-ctx", type=int, default=12288, help="Context window for Ollama")
    ap.add_argument("--ask", action="store_true", help="Send the cartridge context to an LLM endpoint")
    ap.add_argument("--model", default="gemma3:1b", help="Model ID for Ollama or OpenAI-compatible API")
    ap.add_argument("--api-base", default="http://127.0.0.1:11434/api/chat", help="Chat completion endpoint")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Bearer token for remote APIs")
    ap.add_argument("--compile", dest="compile_src", help="Compile a .txt/.md file into a .kvcart artifact")
    ap.add_argument("--name", default="Custom Cartridge", help="Display name stored in the .kvcart header")
    ap.add_argument("--out", default="custom.kvcart", help="Output path for --compile")
    ap.add_argument("--d-model", type=int, default=1536, help="Projection dimension for --compile")
    ap.add_argument("--rank", type=int, default=48, help="Truncated SVD rank for --compile")
    ap.add_argument("--domain", default="general", help="Domain label for --compile")
    args = ap.parse_args()

    if args.compile_src:
        text = pathlib.Path(args.compile_src).read_text(encoding="utf-8")
        meta, sz = compile_kvcart(
            args.name, text, args.out, d_model=args.d_model, rank=args.rank, domain=args.domain
        )
        print(
            f"Compiled: {meta['name']} -> {args.out} "
            f"({sz / 1024:.2f} KB | {meta['num_chunks']} slots | "
            f"rank={meta['rank']} | explained={meta['explained_variance_pct']}%)"
        )
        return

    cart_path = pathlib.Path(args.cartridge)
    if not cart_path.exists():
        raise SystemExit(f"Cartridge not found: {cart_path}")

    cart = SurgyCartridge().mount(cart_path)
    m = cart.meta or {}
    print(
        f"Mounted: {m['name']} | d_model={m['d_model']} | rank={m['rank']} | "
        f"slots={m['num_chunks']} | size={cart_path.stat().st_size / 1024:.2f} KB | "
        f"explained={m.get('explained_variance_pct', '?')}% | delta_W=0.0000"
    )

    if args.query:
        if args.ask:
            reply, hits, pt, ct = cart.ask(
                args.query,
                model=args.model,
                top_k=args.top_k,
                full=args.full,
                num_ctx=args.num_ctx,
                api_base=args.api_base,
                api_key=args.api_key,
            )
            mode = f"FULL ({len(hits)}/{m['num_chunks']})" if args.full else f"TOP-{len(hits)}/{m['num_chunks']}"
            print(f"\n[mode={mode} | model={args.model} | prompt_tokens={pt} | output_tokens={ct}]\n")
            print(reply)
        else:
            hits = cart.all_slots() if args.full else cart.route(args.query, top_k=args.top_k)
            for h in hits:
                print(f"  [{h['slot']}] ({h['score']}) {h['text']}")
    else:
        samples = [
            "What happened on December 23-25, 2026 in the Strait of Hormuz and Ukraine?",
            "Who won the 2026 FIFA World Cup and the Golden Boot?",
            "Who won the 2026 Nobel Prize in Physics?",
        ]
        for q in samples:
            print(f"\nQ: {q}")
            for h in cart.route(q, top_k=2):
                print(f"  [{h['slot']}] ({h['score']}) {h['text']}")

    cart.eject()
    print(f"\nEjected -> residual_slots={len(cart.all_slots())}")


if __name__ == "__main__":
    _main()
