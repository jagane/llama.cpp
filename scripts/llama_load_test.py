#!/usr/bin/env python3
"""Concurrent long-context load test for llama-server (stdlib only).

Sends N simultaneous /completion requests, each with its own ~P-token prompt
(distinct from the first token, so no prompt cache is shared), and forces
exactly G generated tokens per request. Prints per-request and aggregate speed.

Example:
  python3 llama_load_test.py --url http://hpworkstation:8080 -n 8 -p 38000 -g 2048
"""

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
import urllib.request

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
         "river mountain forest desert ocean valley canyon meadow glacier harbor island prairie").split()


def post(url, path, body, api_key, timeout):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_prompt(url, api_key, seed, n_tokens):
    """Random word text, calibrated to ~n_tokens with the server's tokenizer."""
    rng = random.Random(seed)
    chunk = " ".join(rng.choice(WORDS) for _ in range(2000)) + "\n"
    tpc = len(post(url, "/tokenize", {"content": chunk}, api_key, 120)["tokens"])
    n_chunks = max(1, round(n_tokens / tpc))
    parts = [f"Document {seed}: {rng.random()}\n"]  # unique start: no shared prefix between requests
    for _ in range(n_chunks):
        parts.append(" ".join(rng.choice(WORDS) for _ in range(2000)) + "\n")
    parts.append("\nSummarize the document above in detail.\n")
    return "".join(parts)


def run_one(i, url, api_key, prompt, n_gen, t0):
    start = time.time() - t0
    res = post(url, "/completion", {
        "prompt": prompt,
        "n_predict": n_gen,
        "ignore_eos": True,
        "cache_prompt": False,
        "temperature": 1.0,
    }, api_key, timeout=24 * 3600)
    end = time.time() - t0
    return i, start, end, res.get("timings", {})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="server base URL, e.g. http://hpworkstation:8080")
    ap.add_argument("-n", "--concurrency", type=int, default=8, help="simultaneous requests (default 8)")
    ap.add_argument("-p", "--prompt-tokens", type=int, default=38000, help="approx prompt tokens per request")
    ap.add_argument("-g", "--gen-tokens", type=int, default=2048, help="generated tokens per request")
    ap.add_argument("--api-key", default=None, help="value of the server's --api-key, if set")
    a = ap.parse_args()

    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/health", timeout=10) as r:
            print("health:", r.read().decode().strip())
    except Exception as e:
        sys.exit(f"cannot reach {a.url}/health: {e}")

    print(f"building {a.concurrency} prompts of ~{a.prompt_tokens} tokens ...")
    prompts = [make_prompt(a.url, a.api_key, s, a.prompt_tokens) for s in range(a.concurrency)]

    print(f"sending {a.concurrency} concurrent requests, {a.gen_tokens} generated tokens each ...")
    t0 = time.time()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(run_one, i, a.url, a.api_key, prompts[i], a.gen_tokens, t0) for i in range(a.concurrency)]
        for f in cf.as_completed(futs):
            i, s, e, t = f.result()
            results.append((i, s, e, t))
            print(f"  req {i}: done at {e:7.1f}s | prompt {t.get('prompt_n', '?')} tok @ "
                  f"{t.get('prompt_per_second', 0):7.1f} t/s | gen {t.get('predicted_n', '?')} tok @ "
                  f"{t.get('predicted_per_second', 0):5.2f} t/s")
    wall = time.time() - t0

    n_prompt = sum(t.get("prompt_n", 0) for *_, t in results)
    n_gen = sum(t.get("predicted_n", 0) for *_, t in results)
    gen_tps = [t.get("predicted_per_second", 0) for *_, t in results]
    print("\nsummary")
    print(f"  wall time              : {wall:.1f} s")
    print(f"  prompt tokens (total)  : {n_prompt}")
    print(f"  generated tokens       : {n_gen}")
    print(f"  per-request gen speed  : min {min(gen_tps):.2f} / avg {sum(gen_tps)/len(gen_tps):.2f} / max {max(gen_tps):.2f} t/s")
    print(f"  aggregate gen speed    : {sum(gen_tps):.2f} t/s (sum of per-request rates while generating)")
    print(f"  overall throughput     : {(n_prompt + n_gen) / wall:.1f} tokens/s (prompt + gen over wall time)")


if __name__ == "__main__":
    main()
