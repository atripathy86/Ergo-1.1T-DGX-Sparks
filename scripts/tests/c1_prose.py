#!/usr/bin/env python3
"""Run on an idle rank 0 with TF_ERGO_C1_AB=1. Toggles pricing for the entire server."""
import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8888"
MODEL = "Ergo-1.1T"
CONTROL = "/tmp/ergo-c1-control"

PROSE_PROMPTS = [
    (
        "roman",
        "Write a detailed, thoughtful essay exploring how Roman civil engineering—aqueducts, concrete harbor piers, "
        "and road drainage—shaped urban daily life across the Mediterranean provinces, and compare two lasting lessons "
        "for modern climate-resilient cities.",
    ),
    (
        "clock",
        "Explain the evolution of mechanical timekeeping from medieval cathedral verge-and-foliot tower clocks to "
        "John Harrison's marine chronometer H4. Focus on the physical obstacles of friction, temperature drift, and "
        "ship motion, and how each breakthrough changed navigation and commerce.",
    ),
    (
        "deep",
        "Describe the ecology and physiology of deep-sea hydrothermal vent communities in clear, vivid prose. "
        "Cover chemosynthesis, symbioses in giant tube worms, thermal gradients, and why astrobiologists study these "
        "ecosystems as analogs for ocean worlds like Europa and Enceladus.",
    ),
    (
        "typo",
        "Trace the transition from punch-cut metal movable type to phototypesetting and digital Bezier outlines. "
        "Discuss how each medium constrained letterform proportions, optical sizing, and reading ergonomics, with "
        "concrete historical examples.",
    ),
]

FULL_PROSE_PROMPTS = [
    (
        "sky",
        "In two concise paragraphs, explain why the sky looks blue during the day and orange at sunset.",
    ),
    (
        "bridge",
        "In two concise paragraphs, explain why the Tacoma Narrows Bridge (1940) collapsed from aeroelastic flutter and how modern box-girder bridges avoid it.",
    ),
]


def metrics():
    with urllib.request.urlopen(BASE_URL + "/metrics", timeout=10) as response:
        text = response.read().decode()
    names = ("generation_tokens_total", "mtp_accepted_total", "mtp_drafted_total",
             "requests_running", "requests_waiting", "restore_fallbacks_total")
    return [int(float(re.search(rf"^tensorfold:{name} (\S+)", text, re.M)[1]))
            for name in names]


def measure(name, prompt, arm, seed, budget):
    n0, a0, d0, running, waiting, fb = metrics()
    if running or waiting:
        raise RuntimeError("The benchmark needs an idle server")
    config = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                  temperature=1.0, top_p=0.99, top_k=0, max_tokens=budget,
                  stream=True, stream_options=dict(include_usage=True),
                  chat_template_kwargs=dict(enable_thinking=True))
    if seed is not None:
        config["seed"] = seed
    request = urllib.request.Request(BASE_URL + "/v1/chat/completions",
                                     data=json.dumps(config).encode(),
                                     headers={"Content-Type": "application/json"})
    reasoning, answer = [], []
    first = usage = finish = None
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            usage = obj.get("usage") or usage
            for choice in obj.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content = delta.get("content") or ""
                if first is None and (thought or content):
                    first = time.perf_counter()
                reasoning.append(thought)
                answer.append(content)
    elapsed = time.perf_counter() - first
    n, a, d, running, waiting, fb1 = metrics()
    n, a, d = n - n0, a - a0, d - d0
    if n != usage["completion_tokens"] or running or waiting or fb1 != fb:
        raise RuntimeError("Concurrent traffic or fallback during measurement")
    reasoning, answer = "".join(reasoning), "".join(answer)
    if not reasoning or ",,,,," in reasoning + answer:
        raise RuntimeError("Missing thinking or repeated commas")
    digest = hashlib.sha256((reasoning + "\n---\n" + answer).encode()).hexdigest()
    return dict(prompt=name, seed=seed, arm=arm, tokens=n, seconds=elapsed,
                tps=(n-1)/elapsed, accepted=a, drafted=d, rounds=n-1-a,
                thinking_chars=len(reasoning), answer_chars=len(answer),
                finish=finish, sha=digest[:12])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--unseeded", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--container", default="ergo-spark")
    args = parser.parse_args()
    cmd = ["docker", "exec", args.container]
    subprocess.run(cmd + ["sh", "-c",
                          'test "$TF_ERGO_C1_AB" = 1 && test "${TF_ERGO_C1_REACH:-1}" = 1 && test ! -e "$1"',
                          "sh", CONTROL], check=True)
    prompts = FULL_PROSE_PROMPTS if args.full else PROSE_PROMPTS
    try:
        for p in range(args.passes):
            for i, (name, prompt) in enumerate(prompts):
                seed = None if args.unseeded else (9001 if args.full else 1001) + 10*p + i
                arms = ("control", "reach") if (p+i)%2 == 0 else ("reach", "control")
                for arm in arms:
                    subprocess.run(cmd + (["touch"] if arm == "control" else ["rm", "-f"]) + [CONTROL], check=True)
                    result = measure(name, prompt, arm, seed, 2048 if args.full else 768)
                    print(json.dumps(result), flush=True)
    finally:
        subprocess.run(cmd + ["rm", "-f", CONTROL], check=True)


if __name__ == "__main__":
    main()
