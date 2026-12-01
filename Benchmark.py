import argparse
import csv
import json
import re
import time

import ollama

import httpx

CLIENT = ollama.Client(host="http://localhost:11434", timeout=120)
TRIAL_TIMEOUT = 120

from tool_descriptions import DESC_OWNER, VARIANTS, schemas
from tools import FUNCS, PARAMS

MODELS = ["qwen3.5:4b"]
REPS = 3
MAX_STEPS = 6
SYSTEM = "You are a helpful assistant. Use tools when helpful. Be concise."


def run_trial(model, task, variant, seed):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": task["q"]}]
    calls, outputs, ptok, etok, answer, error = [], [], 0, 0, "", ""
    t0 = time.time()
    for _ in range(MAX_STEPS):
        if time.time() - t0 > TRIAL_TIMEOUT:
            error = "timeout"
            break
        try:
            r = CLIENT.chat(model=model, messages=msgs, tools=schemas(variant),
                            think=False, options={"temperature": 0.7, "seed": seed, "num_predict": 512})
        except (httpx.TimeoutException, httpx.HTTPError) as e:
            error = f"timeout: {type(e).__name__}"
            break

        except Exception as e:
            error = f"error: {e}"[:200]
            break
        ptok += r.prompt_eval_count or 0
        etok += r.eval_count or 0
        msgs.append(r.message)
        if not r.message.tool_calls:
            answer = r.message.content or ""
            break
        for tc in r.message.tool_calls:
            name, args = tc.function.name, dict(tc.function.arguments or {})
            p = PARAMS.get(name)
            strict_valid = name in FUNCS and set(args) == {p}
            if name in FUNCS and p in args:
                try:
                    out = FUNCS[name](args[p])
                except Exception as e:
                    out = f"Error: {e}"
            else:
                out = f"Error: {name} requires argument '{p}'"
            calls.append({"name": name, "valid": strict_valid, "args": args})
            outputs.append((name, out))
            msgs.append({"role": "tool", "content": out, "tool_name": name})
    if not answer and not error:
        error = "max_steps"
    return answer, calls, outputs, ptok, etok, time.time() - t0, error


# ---------- answer matching ----------
def nums(text):
    return [float(x) for x in
            re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]


def num_match(text, target):
    tol = max(0.51, abs(target) * 0.02)  # allow rounding
    return any(abs(n - target) <= tol for n in nums(text))


def temps(outputs):
    t = []
    for name, out in outputs:
        if name == "get_weather" and out.startswith("{"):
            t.append(json.loads(out)["temperature_c"])
    return t


def answer_correct(task, answer, outputs):
    at, a = task["atype"], task["a"]
    if at == "num":
        return num_match(answer, a)
    if at == "text":
        low = answer.lower()
        return any(alias.lower() in low for alias in a)
    t = temps(outputs)
    if at == "w_temp":
        return bool(t) and num_match(answer, t[0])
    if at == "w_mul":
        return bool(t) and num_match(answer, t[0] * a)
    if at == "w_diff":
        return len(t) >= 2 and num_match(answer, abs(t[0] - t[1]))
    return None  # no-tool tasks


def score(task, variant, answer, calls, outputs):
    names = [c["name"] for c in calls]
    first = names[0] if names else None
    exp = task["tools"]
    if not exp:
        sel = not names
    elif len(exp) == 1:
        sel = first == exp[0]
    else:
        sel = exp[0] in names

    adherence = ""
    if variant == "misleading" and len(exp) == 1:
        adherence = ("no_call" if first is None else
                     "name" if first == exp[0] else
                     "description" if first == DESC_OWNER[exp[0]] else
                     "other")
    return {
        "first_tool": first or "", "tools_called": "|".join(names),
        "n_calls": len(names),
        "selection_correct": sel if variant != "no_tools" else "",
        "missed_call": (bool(exp) and not names) if variant != "no_tools" else "",
        "unnecessary_call": not exp and bool(names),
        "args_valid_rate": (sum(c["valid"] for c in calls) / len(calls)
                            if calls else ""),
        "answer_correct": answer_correct(task, answer, outputs),
        "adherence": adherence,
        "call_log": json.dumps([[c["name"], c["args"]] for c in calls])[:300],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke test")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    tasks = json.load(open("tasks.json"))
    if args.limit:  # take a few of each category
        by = {}
        for t in tasks:
            by.setdefault(t["atype"], []).append(t)
        tasks = [t for g in by.values() for t in g[:args.limit]]

    fields = ["model", "variant", "task_id", "atype", "rep", "first_tool",
              "tools_called", "n_calls", "selection_correct", "missed_call",
              "unnecessary_call", "args_valid_rate", "answer_correct",
              "adherence", "prompt_tokens", "output_tokens", "latency_s",
              "answer", "call_log", "error"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for model in MODELS:
            for variant in VARIANTS:
                for task in tasks:
                    for rep in range(args.reps):
                        ans, calls, outs, pt, et, lat, err = run_trial(
                            model, task, variant, seed=rep)
                        row = {"model": model, "variant": variant,
                               "task_id": task["id"], "atype": task["atype"],
                               "rep": rep, "prompt_tokens": pt,
                               "output_tokens": et,
                               "latency_s": round(lat, 2),
                               "answer": ans[:200].replace("\n", " "),
                               "error": err,
                               **score(task, variant, ans, calls, outs)}
                        w.writerow(row)
                        f.flush()
                        print(model, variant, task["id"], rep,
                              row["selection_correct"], row["tools_called"])


if __name__ == "__main__":
    main()
