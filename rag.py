"""rag.py — a minimal RAG pipeline on SQuAD 2.0: corpus, hybrid retrieval, prompt, generation, scoring."""
import hashlib
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from bm25 import BM25                                   # Chapter 5, §5.4: keep bm25.py next to this file

CACHE = Path("cache")
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
LLM = "Qwen/Qwen2.5-0.5B-Instruct"
ENCODERS = {}


def load_squad(n_answerable=200, n_unanswerable=100, seed=0):
    """All 1,204 paragraphs of the SQuAD 2.0 dev set as the corpus, plus a fixed sample of its questions."""
    rows = load_dataset("rajpurkar/squad_v2", split="validation")
    corpus = list(dict.fromkeys(rows["context"]))                     # unique paragraphs, in order
    title_of = dict(zip(rows["context"], rows["title"]))
    titles = [title_of[p].replace("_", " ") for p in corpus]
    doc_of = {p: i for i, p in enumerate(corpus)}
    has_answer = np.array([bool(a["text"]) for a in rows["answers"]])
    rng = np.random.default_rng(seed)
    picked = (sorted(rng.choice(np.flatnonzero(has_answer), n_answerable, replace=False))
              + sorted(rng.choice(np.flatnonzero(~has_answer), n_unanswerable, replace=False)))
    questions = [{"question": r["question"], "doc": doc_of[r["context"]],   # doc: the paragraph it was
                  "answers": list(dict.fromkeys(r["answers"]["text"]))}    # written for; [] = unanswerable
                 for r in (rows[int(i)] for i in picked)]
    return corpus, titles, questions


def embed(texts, prompt=None, model=BGE):
    """Unit-length embeddings; corpus-sized batches are cached on disk, keyed by model, prompt and texts."""
    path = CACHE / f"{hashlib.sha256(repr((model, prompt, texts)).encode()).hexdigest()[:16]}.npy"
    if len(texts) > 100 and path.exists():
        return np.load(path)
    if model not in ENCODERS:                                   # load each model once per process
        ENCODERS[model] = SentenceTransformer(model, device="cpu")
    vectors = ENCODERS[model].encode(texts, prompt=prompt, normalize_embeddings=True, batch_size=32)
    if len(texts) > 100:
        CACHE.mkdir(exist_ok=True)
        np.save(path, vectors)
    return vectors


def rrf(*runs, k=60, depth=100):
    """Reciprocal rank fusion of score arrays over the same passages (§5.5)."""
    fused = np.zeros(len(runs[0]))
    for scores in runs:
        top = np.argsort(-scores, kind="stable")[:depth]
        fused[top] += 1 / (k + np.arange(1, len(top) + 1))
    return fused


class Retriever:
    """BM25 and bge-small over the same passages; 'hybrid' fuses the two rankings with RRF."""

    def __init__(self, passages):
        self.bm25, self.vectors = BM25(passages), embed(passages)

    def scores(self, query, query_vector, mode="hybrid"):
        lexical, dense = self.bm25.scores(query), self.vectors @ query_vector
        return {"bm25": lexical, "dense": dense}[mode] if mode != "hybrid" else rrf(lexical, dense)

    def search(self, queries, k=5, mode="hybrid", exclude=()):
        """The ids of the top-k passages for each query, best first, skipping any id in `exclude`."""
        vectors, results = embed(queries, prompt=BGE_PROMPT), []
        for query, vector in zip(queries, vectors):
            ranked = np.argsort(-self.scores(query, vector, mode), kind="stable")[:k + len(exclude)]
            results.append([int(i) for i in ranked if i not in exclude][:k])
        return results


class Generator:
    """A small local chat model with greedy decoding, so that runs are repeatable and comparable."""

    def __init__(self, name=LLM):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()   # fast on CPU

    def __call__(self, messages, max_new_tokens=48):
        inputs = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                              return_dict=True)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.0)       # override the model's sampling defaults
        self.prompt_tokens = inputs["input_ids"].shape[1]
        return self.tok.decode(out[0, self.prompt_tokens:], skip_special_tokens=True).strip()


ANSWER_ONLY = ("Answer the question using only the numbered passages. "
               "Reply with a short answer of a few words.")
ABSTAIN = ANSWER_ONLY + " If the passages do not contain the answer, reply exactly: I don't know."


def rag_prompt(question, passages, system=ANSWER_ONLY):
    """Numbered passages first, the question last, as chat messages."""
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]


def normalize_answer(text):
    """SQuAD's official normalization: lowercase, drop punctuation and articles, collapse whitespace."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def f1(prediction, answers):
    """Token-overlap F1 against the best-matching gold answer, the standard SQuAD metric."""
    pred, best = normalize_answer(prediction).split(), 0.0
    for answer in answers:
        gold = normalize_answer(answer).split()
        common = sum((Counter(pred) & Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def is_correct(prediction, answers):
    """Lenient accuracy: some gold answer appears, as whole words, in the normalized prediction."""
    pred = f" {normalize_answer(prediction)} "
    return any(f" {normalize_answer(a)} " in pred for a in answers)


def abstained(prediction):
    """Did the model decline to answer?"""
    return bool(re.search(r"i don.?t know|not (?:mentioned|provided|stated|given)|no information|"
                          r"(?:cannot|can't) (?:be )?(?:answer|determine)", prediction.lower()))