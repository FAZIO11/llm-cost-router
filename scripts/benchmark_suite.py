#!/usr/bin/env python3
"""Public-benchmark evaluation of the complexity router.

Runs every prompt through both gpt-4o-mini and gpt-4o once, scores the
answers, and stores per-item results. Routing policies (threshold sweep,
baselines) are then evaluated offline by `scripts/analyze_suite.py`, so the
sweep never needs extra API calls.

Benchmarks:
  * MMLU (500 random test questions)     - exact match on the letter
  * GSM8K (400 random test problems)     - exact match on the final number
  * HumanEval (all 164 problems)         - pass@1 with the official tests
  * MT-Bench (all 80 two-turn questions) - gpt-4o judge, 1-10 per turn

Usage:
    python scripts/benchmark_suite.py build      # writes data/suite/prompts.jsonl
    python scripts/benchmark_suite.py run        # API calls (cached)
    python scripts/benchmark_suite.py run --dry-run
    python scripts/benchmark_suite.py run --sample-seed 1 \
        --output results/suite/raw_results_seed1.jsonl.gz   # repeat run, temperature 0.7

Every API response is cached on disk (keyed by a hash of the request), so a
re-run is free. A spend ledger stops the run before --budget-usd.
OPENAI_API_KEY is read from the environment and never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CHEAP = "gpt-4o-mini"
STRONG = "gpt-4o"
JUDGE = "gpt-4o"
PRICES = {  # USD per 1M tokens (input, output)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
MAX_TOKENS = {"mmlu": 1024, "gsm8k": 1024, "humaneval": 1024, "mtbench": 1024}
FASTCHAT = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data"


def cost_of(model: str, usage: Dict[str, int]) -> float:
    pin, pout = PRICES[model]
    return (usage["prompt_tokens"] * pin + usage["completion_tokens"] * pout) / 1e6


# ---------------------------------------------------------------------------
# Building the prompt set
# ---------------------------------------------------------------------------

def _fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        import urllib.request

        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def build(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    rng = random.Random(args.seed)
    items: List[Dict[str, Any]] = []

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    for i in sorted(rng.sample(range(len(mmlu)), args.n_mmlu)):
        r = mmlu[i]
        opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
        items.append({
            "id": f"mmlu-{i}", "bench": "mmlu", "subject": r["subject"],
            "question": f"{r['question']}\n\n{opts}",
            "answer": "ABCD"[r["answer"]],
        })

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for i in sorted(rng.sample(range(len(gsm)), args.n_gsm8k)):
        r = gsm[i]
        items.append({
            "id": f"gsm8k-{i}", "bench": "gsm8k", "question": r["question"],
            "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
        })

    he = load_dataset("openai/openai_humaneval", split="test")
    for r in he:
        items.append({
            "id": r["task_id"].replace("/", "-").lower(), "bench": "humaneval",
            "question": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
        })

    raw = ROOT / "data" / "suite" / "raw"
    qpath = _fetch(f"{FASTCHAT}/mt_bench/question.jsonl", raw / "mt_bench_question.jsonl")
    rpath = _fetch(f"{FASTCHAT}/mt_bench/reference_answer/gpt-4.jsonl", raw / "mt_bench_reference.jsonl")
    _fetch("https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/judge_prompts.jsonl",
           raw / "judge_prompts.jsonl")
    refs = {}
    for line in rpath.read_text().splitlines():
        d = json.loads(line)
        refs[d["question_id"]] = d["choices"][0]["turns"]
    for line in qpath.read_text().splitlines():
        d = json.loads(line)
        items.append({
            "id": f"mtbench-{d['question_id']}", "bench": "mtbench", "category": d["category"],
            "question": d["turns"][0], "turns": d["turns"], "reference": refs.get(d["question_id"]),
        })

    from llm_cost_router.classifier import ComplexityClassifier

    clf = ComplexityClassifier()
    if not clf.load(ROOT / "models" / "complexity_classifier.joblib"):
        raise SystemExit("Train the classifier first: python scripts/train_classifier.py")
    for it in items:
        pred = clf.predict(it["question"])
        it["complexity_score"] = round(pred.score, 6)
        it["complexity_tier"] = str(pred.tier)

    out = ROOT / "data" / "suite" / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} prompts to {out}")


# ---------------------------------------------------------------------------
# Cached, budgeted API client
# ---------------------------------------------------------------------------

class BudgetExceeded(RuntimeError):
    pass


class Client:
    def __init__(self, cache_dir: Path, budget: float, concurrency: int,
                 temperature: float = 0.0, sample_seed: Optional[int] = None) -> None:
        from openai import AsyncOpenAI

        self.api = AsyncOpenAI(max_retries=6, timeout=120)
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = cache_dir / "ledger.json"
        self.spent = json.loads(self.ledger.read_text())["spent_usd"] if self.ledger.exists() else 0.0
        self.budget = budget
        self.sem = asyncio.Semaphore(concurrency)
        self.calls = 0
        self.hits = 0
        self.temperature = temperature
        self.sample_seed = sample_seed

    def _path(self, payload: Dict[str, Any]) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.json"

    async def chat(self, model: str, messages: List[Dict[str, str]], max_tokens: int,
                   judge: bool = False) -> Dict[str, Any]:
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        if not judge and self.sample_seed is not None:
            # repeated runs: sampled generations, one cache entry per seed
            payload["temperature"] = self.temperature
            payload["seed"] = self.sample_seed
        p = self._path(payload)
        if p.exists():
            self.hits += 1
            return json.loads(p.read_text())
        async with self.sem:
            if self.spent >= self.budget:
                raise BudgetExceeded(f"spend ${self.spent:.2f} reached budget ${self.budget:.2f}")
            r = await self.api.chat.completions.create(**payload)
        usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
        out = {
            "text": r.choices[0].message.content or "",
            "model_version": r.model,
            "finish_reason": r.choices[0].finish_reason,
            "usage": usage,
            "cost_usd": cost_of(model, usage),
        }
        self.spent += out["cost_usd"]
        self.calls += 1
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out))
        self.ledger.write_text(json.dumps({"spent_usd": self.spent}))
        return out


# ---------------------------------------------------------------------------
# Prompting and scoring
# ---------------------------------------------------------------------------

MMLU_TMPL = ("Answer the following multiple choice question. Think step by step briefly, "
             "then finish with a line of the form 'Answer: X' where X is A, B, C or D.\n\n{q}")
GSM_TMPL = ("Solve the following math problem step by step. Finish with a line of the form "
            "'Final answer: N' where N is just the number.\n\n{q}")
HE_TMPL = ("Complete the following Python function. Reply with the complete function "
           "(including the signature and any imports it needs) in a single ```python code block.\n\n{q}")


def score_mmlu(text: str, answer: str) -> float:
    m = re.findall(r"Answer:\s*\**\(?([ABCD])\b", text)
    return float(bool(m) and m[-1] == answer)


def _num(s: str) -> Optional[float]:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def score_gsm8k(text: str, answer: str) -> float:
    m = re.findall(r"Final answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", text)
    if not m:
        return 0.0
    got, want = _num(m[-1]), _num(answer)
    return float(got is not None and want is not None and abs(got - want) < 1e-6)


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def score_humaneval(text: str, item: Dict[str, Any], timeout: float = 10.0) -> float:
    code = extract_code(text)
    header = "\n".join(l for l in item["question"].splitlines()
                       if l.startswith("import ") or l.startswith("from "))
    program = f"{header}\n{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "prog.py"
        f.write_text(program)
        try:
            r = subprocess.run([sys.executable, str(f)], cwd=d, capture_output=True, timeout=timeout)
            return float(r.returncode == 0)
        except subprocess.TimeoutExpired:
            return 0.0


_JUDGE_PROMPTS: Dict[str, Dict[str, Any]] = {}


def judge_prompt(name: str) -> Dict[str, Any]:
    if not _JUDGE_PROMPTS:
        for line in (ROOT / "data" / "suite" / "raw" / "judge_prompts.jsonl").read_text().splitlines():
            d = json.loads(line)
            _JUDGE_PROMPTS[d["name"]] = d
    return _JUDGE_PROMPTS[name]


NEED_REF = {"math", "reasoning", "coding"}


def parse_rating(text: str) -> Optional[float]:
    m = re.findall(r"\[\[(\d+\.?\d*)\]\]", text) or re.findall(r"\[(\d+\.?\d*)\]", text)
    return float(m[-1]) if m else None


async def judge_mtbench(client: Client, item: Dict[str, Any], answers: List[str]) -> List[Dict[str, Any]]:
    q, ref = item["turns"], item.get("reference")
    use_ref = item["category"] in NEED_REF and ref
    out = []
    for turn in (1, 2):
        if turn == 1:
            jp = judge_prompt("single-math-v1" if use_ref else "single-v1")
            kw = {"question": q[0], "answer": answers[0]}
            if use_ref:
                kw["ref_answer_1"] = ref[0]
        else:
            jp = judge_prompt("single-math-v1-multi-turn" if use_ref else "single-v1-multi-turn")
            kw = {"question_1": q[0], "question_2": q[1], "answer_1": answers[0], "answer_2": answers[1]}
            if use_ref:
                kw["ref_answer_1"], kw["ref_answer_2"] = ref[0], ref[1]
        user = jp["prompt_template"].format(**kw)
        msgs = [{"role": "system", "content": jp["system_prompt"]}, {"role": "user", "content": user}]
        r = await client.chat(JUDGE, msgs, 1024, judge=True)
        out.append({"rating": parse_rating(r["text"]), "explanation": r["text"], "cost_usd": r["cost_usd"]})
    return out


async def run_item(client: Client, item: Dict[str, Any], model: str) -> Dict[str, Any]:
    b = item["bench"]
    mt = MAX_TOKENS[b]
    if b == "mtbench":
        msgs = [{"role": "user", "content": item["turns"][0]}]
        r1 = await client.chat(model, msgs, mt)
        msgs += [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": item["turns"][1]}]
        r2 = await client.chat(model, msgs, mt)
        judged = await judge_mtbench(client, item, [r1["text"], r2["text"]])
        ratings = [j["rating"] for j in judged]
        valid = [x for x in ratings if x is not None]
        return {
            "texts": [r1["text"], r2["text"]],
            "ratings": ratings,
            "judge_explanations": [j["explanation"] for j in judged],
            "quality": (sum(valid) / len(valid) / 10.0) if valid else None,
            "gen_cost_usd": r1["cost_usd"] + r2["cost_usd"],
            "judge_cost_usd": sum(j["cost_usd"] for j in judged),
            "model_version": r1["model_version"],
        }
    tmpl = {"mmlu": MMLU_TMPL, "gsm8k": GSM_TMPL, "humaneval": HE_TMPL}[b]
    r = await client.chat(model, [{"role": "user", "content": tmpl.format(q=item["question"])}], mt)
    if b == "mmlu":
        q = score_mmlu(r["text"], item["answer"])
    elif b == "gsm8k":
        q = score_gsm8k(r["text"], item["answer"])
    else:
        q = await asyncio.to_thread(score_humaneval, r["text"], item)
    return {
        "texts": [r["text"]], "quality": q, "gen_cost_usd": r["cost_usd"], "judge_cost_usd": 0.0,
        "finish_reason": r["finish_reason"], "model_version": r["model_version"],
    }


async def run(args: argparse.Namespace) -> None:
    items = [json.loads(l) for l in (ROOT / "data" / "suite" / "prompts.jsonl").read_text().splitlines()]
    if args.bench:
        items = [it for it in items if it["bench"] in args.bench]
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} prompts x 2 models", flush=True)
    if args.dry_run:
        return
    client = Client(args.cache_dir, args.budget_usd, args.concurrency, args.temperature, args.sample_seed)
    print(f"spend so far (ledger): ${client.spent:.4f}")
    results: Dict[str, Dict[str, Any]] = {}
    done = 0

    async def one(it):
        nonlocal done
        rec = {"id": it["id"], "bench": it["bench"], "complexity_score": it["complexity_score"],
               "complexity_tier": it["complexity_tier"]}
        for key, model in (("cheap", CHEAP), ("strong", STRONG)):
            rec[key] = await run_item(client, it, model)
        results[it["id"]] = rec
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{len(items)}  spent ${client.spent:.3f}  new calls {client.calls}  cache hits {client.hits}",
                  flush=True)

    try:
        await asyncio.gather(*(one(it) for it in items))
    except BudgetExceeded as e:
        print(f"STOPPED: {e}")
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    order = {it["id"]: i for i, it in enumerate(items)}
    import gzip

    opener = gzip.open if out.suffix == ".gz" else open
    with opener(out, "wt") as f:
        for rid in sorted(results, key=order.get):
            f.write(json.dumps(results[rid]) + "\n")
    print(f"wrote {len(results)} results to {out}; total spend ${client.spent:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--n-mmlu", type=int, default=500)
    b.add_argument("--n-gsm8k", type=int, default=400)
    r = sub.add_parser("run")
    r.add_argument("--cache-dir", type=Path, default=ROOT / "bench_cache")
    r.add_argument("--output", type=Path, default=ROOT / "results" / "suite" / "raw_results.jsonl.gz")
    r.add_argument("--budget-usd", type=float, default=22.0)
    r.add_argument("--concurrency", type=int, default=12)
    r.add_argument("--bench", nargs="*")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--sample-seed", type=int, default=None,
                   help="repeat run: sample at --temperature with this seed (default run is greedy)")
    r.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
