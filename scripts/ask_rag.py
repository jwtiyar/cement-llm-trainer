#!/usr/bin/env python3
"""Local Book-RAG chat CLI over data/cpt_corpus.jsonl + data/kb_sft.jsonl using Ollama."""

from __future__ import annotations

import argparse
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "what", "when", "where", "which", "why", "with", "you",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class BM25Index:
    """Lightweight, zero-dependency BM25 retriever over textbook chunks and KB Q&As."""

    def __init__(self, docs: list[dict[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(d["search_text"]) for d in docs]
        self.doc_tfs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0

        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            df.update(tf.keys())
        n_docs = len(docs)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.docs:
            return []
        q_counts = Counter(q_tokens)
        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term, q_mult in q_counts.items():
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += q_mult * idf * ((f * (self.k1 + 1.0)) / denom)
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, idx in scored[:top_k]:
            doc = dict(self.docs[idx])
            doc["score"] = round(score, 3)
            results.append(doc)
        return results


def load_kb_index(
    cpt_path: Path = Path("data/cpt_corpus.jsonl"),
    kb_sft_path: Path = Path("data/kb_sft.jsonl"),
) -> BM25Index:
    docs: list[dict[str, str]] = []
    if kb_sft_path.exists():
        for line in kb_sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = r["messages"][1]["content"]
            a = r["messages"][2]["content"]
            docs.append({
                "source": r.get("source", "kb_sft"),
                "kind": "kb_qa",
                "search_text": f"{q} {a}",
                "snippet": f"Q: {q}\nA: {a}",
            })
    if cpt_path.exists():
        for line in cpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            text = r["text"]
            docs.append({
                "source": r.get("source", "cpt_corpus"),
                "kind": "book_excerpt",
                "search_text": text,
                "snippet": text[:1600],
            })
    return BM25Index(docs)


def ask_ollama_rag(
    index: BM25Index,
    question: str,
    model: str = "cement-expert",
    base_url: str = "http://127.0.0.1:11434",
    top_k: int = 5,
    timeout: int = 180,
) -> tuple[str, list[dict[str, Any]]]:
    hits = index.search(question, top_k=top_k)
    context_blocks = []
    for i, h in enumerate(hits, 1):
        context_blocks.append(f"[{i}] Source: {h['source']} ({h['kind']})\n{h['snippet']}")
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No matching excerpts found.)"

    system_msg = (
        "You are a senior cement plant chemist and process engineer. "
        "Answer the user's question accurately using ONLY the provided textbook/manual excerpts below. "
        "Cite the source filename(s) in brackets like [1]. If the excerpts do not contain the answer, say so clearly."
    )
    user_msg = (
        f"Reference excerpts from the plant knowledge base:\n\n{context_text}\n\n"
        f"---\nUser question: {question}"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.2,
            "repeat_penalty": 1.15,
            "num_predict": 1024,
            "num_ctx": 8192,
        },
    }
    url = f"{base_url.rstrip('/')}/api/chat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to query Ollama at {url}: {exc}") from exc

    return str(data.get("message", {}).get("content", "")).strip(), hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded Book-RAG chat over the 38 cement books.")
    parser.add_argument("-q", "--question", type=str, default=None, help="Single question (omit for interactive chat).")
    parser.add_argument("--model", type=str, default="cement-expert")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--cpt", type=Path, default=Path("data/cpt_corpus.jsonl"))
    parser.add_argument("--kb-sft", type=Path, default=Path("data/kb_sft.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    index = load_kb_index(args.cpt, args.kb_sft)
    print(f"Loaded {len(index.docs)} knowledge-base entries.")

    if args.question:
        ans, hits = ask_ollama_rag(
            index, args.question, model=args.model, base_url=args.base_url, top_k=args.top_k, timeout=args.timeout
        )
        print("\n" + ans)
        print("\nSources:")
        for i, h in enumerate(hits, 1):
            print(f"  [{i}] {h['source']} ({h['kind']}, score={h['score']})")
        return

    print("Interactive Cement Book-RAG (type 'exit' to quit):")
    while True:
        try:
            q = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        ans, hits = ask_ollama_rag(
            index, q, model=args.model, base_url=args.base_url, top_k=args.top_k, timeout=args.timeout
        )
        print("\n" + ans)
        sources = ", ".join(dict.fromkeys(h["source"] for h in hits))
        print(f"\n[Sources: {sources}]")


if __name__ == "__main__":
    main()
