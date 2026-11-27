#!/usr/bin/env python3
"""Compile the kernels the first real request would otherwise pay for.

Sends an Authorization header when VLLM_API_KEY is set. A failed request is
logged and does not stop the rest of the warm-up.
"""
import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--tokens", type=int, default=34000)
parser.add_argument("--streams", type=int, default=8)
args = parser.parse_args()

URL = f"http://127.0.0.1:{args.port}/v1/completions"
MODEL = os.environ.get("INKLING_MODEL", "inkling-2-mini")
KEY = os.environ.get("VLLM_API_KEY", "")


def req(prompt, n, temperature=0):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": n, "temperature": temperature}
    if temperature:
        body["top_p"] = 0.95
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = f"Bearer {KEY}"
    started = time.time()
    urllib.request.urlopen(urllib.request.Request(URL, data, headers), timeout=900).read()
    return time.time() - started


def safe(label, fn):
    try:
        elapsed = fn()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"WARMUP {label} failed: {exc}", flush=True)
        return
    print(f"WARMUP {label} {elapsed:.1f}s", flush=True)


rng = random.Random(1234)
ids = [rng.randrange(1000, 100000) for _ in range(args.tokens)]
started = time.time()
safe("long-prefill", lambda: req(ids, 1))
safe("extend", lambda: req(ids + [rng.randrange(1000, 100000) for _ in range(min(2500, args.tokens))], 1))
safe("decode", lambda: req("Write a Python function that merges two sorted lists, with tests.", 64))


def burst(n, temperature):
    threads = [
        threading.Thread(
            target=safe,
            args=(f"batch-{n}-t{temperature}-{i}", lambda i=i: req(f"Explain topic number {i} of computer networking in detail.", 32, temperature)),
        )
        for i in range(n)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


sizes = [n for n in (2, 4, 8) if n <= args.streams]
for n in sizes:
    burst(n, 0)
print(f"WARMUP done in {time.time() - started:.1f}s", flush=True)
