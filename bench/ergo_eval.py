"""Ergo answer checks over the chat API (docs/ergo_h100_plan.md, amendment 1, phase C/D).

  gsm8k    : GSM8K test questions, zero-shot; the answer is the number after '####' on the last line
             (else the last number in the answer).
  humaneval: HumanEval problems x --samples; the completed function runs against the problem's tests in a
             container with no network (run_humaneval_tests), pass@1 = mean over samples.
  needle   : an 8-digit code hidden in one sentence of random text of --len tokens; asked for the code.
  aime     : AIME 2025 (I and II, 30 problems) x --samples; the integer in the last \\boxed{} must equal the answer.
  mmlupro  : MMLU-Pro test, a fixed random --n questions (seed --seed); 10 options A-J, the letter after the last
             "answer is" must match.
  gpqa     : GPQA Diamond (198) x --samples, the four options shuffled per question and sample (seed --seed);
             same letter rule as mmlupro, A-D. Gated dataset: needs a Hugging Face login on the machine.

Sampling: the model card's temperature 1.0, top_p 0.99. Writes one JSON line per request to --out and
prints a summary. --chat-kwargs passes chat_template_kwargs (e.g. '{"enable_thinking": false}').

Usage: python bench/ergo_eval.py gsm8k --out /data/results/ergo/phaseC/gsm8k.jsonl [--n 1319]
"""
import argparse, asyncio, json, random, re, statistics, subprocess, tempfile, time
from pathlib import Path

import aiohttp
import pandas as pd

GSM = "/data/hf/gsm8k/main/test-00000-of-00001.parquet"
HE = "/data/hf/humaneval/openai_humaneval/test-00000-of-00001.parquet"
GSM_SUFFIX = "\n\nSolve the problem. End your answer with a final line of the form '#### <number>'."
AIME = "/data/hf/aime2025/data/train-00000-of-00001.parquet"
MMLUPRO = "/data/hf/mmlupro/data/test-00000-of-00001.parquet"
GPQA = "/data/hf/gpqa/gpqa_diamond.csv"
AIME_SUFFIX = "\n\nThe answer is an integer from 0 to 999. Put your final answer in \\boxed{}."
MC_SUFFIX = "\n\nEnd your answer with a final line of the form 'The answer is (X)', where X is the letter of the correct option."
LETTERS = "ABCDEFGHIJ"
HE_PREFIX = ("Complete the following Python function. Reply with the complete function (including the "
             "signature and any imports it needs) in a single ```python code block.\n\n")


def num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm_extract(text):
    m = re.findall(r"####\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return num(m[-1])
    m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return num(m[-1]) if m else None


def boxed_int(text):
    m = re.findall(r"\\boxed\{\s*([^{}]*?)\s*\}", text)
    if not m:
        return None
    v = num(re.sub(r"[^0-9.\-]", "", m[-1]) or "x")
    return int(v) if v is not None and v == int(v) else None


def mc_letter(text, k):
    m = re.findall(r"answer is\s*:?\s*\(?\**\s*([A-J])\b", text)
    if not m:
        m = re.findall(r"^\s*\(?([A-J])\)?\s*$", text, re.M)
    return m[-1] if m and m[-1] in LETTERS[:k] else None


def mc_prompt(q, opts):
    return q + "\n\n" + "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(opts)) + MC_SUFFIX


def code_extract(text, prompt):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = max(blocks, key=len) if blocks else text
    return code if "def " in code else prompt + code


async def chat(session, a, messages, max_tokens):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.99}
    if a.chat_kwargs:
        body["chat_template_kwargs"] = json.loads(a.chat_kwargs)
    t0 = time.time()
    async with session.post(f"{a.base_url}/v1/chat/completions", json=body) as r:
        d = await r.json()
    if "choices" not in d:
        return {"error": str(d)[:300], "latency": time.time() - t0}
    m, u = d["choices"][0]["message"], d.get("usage", {})
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
            "finish": d["choices"][0].get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "latency": time.time() - t0, "error": None}


def run_humaneval_tests(rows, image):
    """Run every (program) in one container with no network, each in its own process with a 15 s limit."""
    with tempfile.TemporaryDirectory(dir="/data") as td:
        for i, r in enumerate(rows):
            Path(td, f"t{i}.py").write_text(r["program"])
        runner = ("import subprocess,glob,json\nres={}\n"
                  "for f in sorted(glob.glob('/w/t*.py')):\n"
                  "  try:\n    p=subprocess.run(['python3',f],capture_output=True,timeout=15);res[f]=p.returncode==0\n"
                  "  except subprocess.TimeoutExpired:\n    res[f]=False\n"
                  "print(json.dumps(res))\n")
        Path(td, "runner.py").write_text(runner)
        out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "8g", "-v", f"{td}:/w",
                              "--entrypoint", "python3", image, "/w/runner.py"], capture_output=True, text=True)
        res = json.loads(out.stdout.strip().splitlines()[-1])
    return [res[f"/w/t{i}.py"] for i in range(len(rows))]


async def main(a):
    sem = asyncio.Semaphore(a.concurrency)
    timeout = aiohttp.ClientTimeout(total=7200)
    jobs = []
    if a.task == "gsm8k":
        df = pd.read_parquet(GSM).head(a.n)
        for i, row in df.iterrows():
            gold = num(row["answer"].split("####")[1])
            jobs.append(({"task": "gsm8k", "i": int(i), "gold": gold},
                         [{"role": "user", "content": row["question"] + GSM_SUFFIX}], a.max_tokens or 16384))
    elif a.task == "humaneval":
        df = pd.read_parquet(HE).head(a.n)
        for _, row in df.iterrows():
            for s in range(a.samples):
                jobs.append(({"task": "humaneval", "id": row["task_id"], "sample": s, "prompt": row["prompt"],
                              "test": row["test"], "entry": row["entry_point"]},
                             [{"role": "user", "content": HE_PREFIX + row["prompt"]}], a.max_tokens or 32768))
    elif a.task == "aime":
        df = pd.read_parquet(AIME).head(a.n)
        for _, row in df.iterrows():
            for smp in range(a.samples):
                jobs.append(({"task": "aime", "i": int(row["problem_idx"]), "sample": smp, "gold": int(row["answer"])},
                             [{"role": "user", "content": row["problem"] + AIME_SUFFIX}], a.max_tokens or 32768))
    elif a.task == "mmlupro":
        df = pd.read_parquet(MMLUPRO)
        df = df.sample(n=min(a.n, len(df)), random_state=a.seed).sort_values("question_id")
        for _, row in df.iterrows():
            opts = list(row["options"])
            jobs.append(({"task": "mmlupro", "i": int(row["question_id"]), "category": row["category"],
                          "k": len(opts), "gold": row["answer"]},
                         [{"role": "user", "content": mc_prompt(row["question"], opts)}], a.max_tokens or 16384))
    elif a.task == "gpqa":
        df = pd.read_csv(GPQA).head(a.n)
        for i, row in df.iterrows():
            for smp in range(a.samples):
                opts = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
                opts = [str(o).strip() for o in opts]
                order = list(range(4)); random.Random(a.seed * 100003 + int(i) * 17 + smp).shuffle(order)
                shuffled = [opts[j] for j in order]
                jobs.append(({"task": "gpqa", "i": int(i), "sample": smp, "k": 4, "gold": LETTERS[order.index(0)],
                              "domain": row.get("High-level domain")},
                             [{"role": "user", "content": mc_prompt(str(row["Question"]).strip(), shuffled)}],
                             a.max_tokens or 32768))
    else:  # needle
        rng = random.Random(a.seed)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        vocab = [i for i in range(20000, 120000)]
        for k in range(a.n):
            code = f"{rng.randrange(10**7, 10**8)}"
            ids = [rng.choice(vocab) for _ in range(a.len)]
            hay = tok.decode(ids)
            pos = int(len(hay) * rng.random())
            hay = hay[:pos] + f" The secret access code is {code}. " + hay[pos:]
            q = hay + "\n\nSomewhere in the text above is a sentence giving a secret access code. What is the code? Reply with the 8 digits only."
            jobs.append(({"task": "needle", "k": k, "len": a.len, "gold": code, "pos_frac": pos / len(hay)},
                         [{"role": "user", "content": q}], a.max_tokens or 4096))

    async def one(session, meta, msgs, mt):
        async with sem:
            r = await chat(session, a, msgs, mt)
        return {**meta, **r}

    t0 = time.time()
    async with aiohttp.ClientSession(timeout=timeout) as s:
        rows = await asyncio.gather(*(one(s, m, msgs, mt) for m, msgs, mt in jobs))
    wall = time.time() - t0

    if a.task == "gsm8k":
        for r in rows:
            r["pred"] = gsm_extract(r.get("content", "")) if not r["error"] else None
            r["correct"] = r["pred"] is not None and r["gold"] is not None and abs(r["pred"] - r["gold"]) < 1e-6
    elif a.task == "humaneval":
        ok = [r for r in rows if not r["error"]]
        for r in ok:
            r["program"] = code_extract(r["content"], r["prompt"]) + "\n\n" + r["test"] + f"\n\ncheck({r['entry']})\n"
        passed = run_humaneval_tests(ok, a.image) if ok else []
        for r, p in zip(ok, passed):
            r["correct"] = p
        for r in rows:
            r.setdefault("correct", False)
    elif a.task == "aime":
        for r in rows:
            r["pred"] = boxed_int(r.get("content", "")) if not r["error"] else None
            r["correct"] = r["pred"] == r["gold"]
    elif a.task in ("mmlupro", "gpqa"):
        for r in rows:
            r["pred"] = mc_letter(r.get("content", ""), r["k"]) if not r["error"] else None
            r["correct"] = r["pred"] == r["gold"]
    else:
        for r in rows:
            r["correct"] = r.get("gold", "") in re.sub(r"\D", "", r.get("content", "") or "x")[:16] if not r["error"] else False

    with open(a.out, "w") as f:
        for r in rows:
            r.pop("program", None) if a.task != "humaneval" else None
            f.write(json.dumps(r) + "\n")
    good = [r for r in rows if not r["error"]]
    ct = [r["completion_tokens"] for r in good if r.get("completion_tokens")]
    rt = [r["reasoning_tokens"] for r in good if r.get("reasoning_tokens") is not None]
    summ = {"task": a.task, "n": len(rows), "errors": len(rows) - len(good),
            "accuracy": sum(r["correct"] for r in rows) / len(rows), "wall_s": wall,
            "finish_length": sum(1 for r in good if r.get("finish") == "length"),
            "completion_tokens_p50": statistics.median(ct) if ct else None,
            "reasoning_tokens_p50": statistics.median(rt) if rt else None,
            "no_answer": sum(1 for r in good if r.get("pred", 0) is None),
            "chat_kwargs": a.chat_kwargs or None}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["gsm8k", "humaneval", "needle", "aime", "mmlupro", "gpqa"])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="Amazon-FMR/Ergo")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--len", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--chat-kwargs", default="")
    ap.add_argument("--image", default="vllm/vllm-openai:amazon-fmr-ergo")
    ap.add_argument("--out", required=True)
    asyncio.run(main(ap.parse_args()))
