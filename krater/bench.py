"""Measure a running server the way docs/krater/benchmarks.md describes: timed at the client, over the streamed reply.

    .venv\\Scripts\\python.exe krater\\bench.py qwen4-128k [--url http://127.0.0.1:8085] [--what write,read] [--tokens 400]

Works with any OpenAI-compatible server (llama-server too), so engines can be compared with the same requests.
write: six tasks, each `--tokens` long; the average is all tokens over all writing time. read: one long prompt with a number
hidden in the middle; prompt tokens over the time to the first token, and whether the model found the number.
Close other programs that use the card, and run it twice: the first run after a start also warms the caches up.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODE = (REPO / "include/basalt/models/qwen4exp/decode/dflash2_vocab_map.hpp").read_text(encoding="utf-8")[:4500]
TASKS = [   # name, prompt, thinking
    ("reasoning 1", "Our REST API sometimes returns duplicate orders when a client retries a POST. Explain the likely causes and "
     "design a fix with idempotency keys, including the database schema.", True),
    ("reasoning 2", "A Python asyncio worker pool hangs on shutdown about once in 50 runs. List the probable reasons in order of "
     "likelihood and show a corrected implementation.", True),
    ("new code", "Write a complete C++20 thread pool with futures, work stealing and graceful shutdown. Code only.", False),
    ("edit a file", "Rename the main class in this file to DraftVocabMap and return the complete file, nothing else.\n```cpp\n"
     + CODE + "\n```", False),
    ("json", "Generate 25 fictional customers as a JSON array with id, name, address (street, zip, city) and orders (item, "
     "quantity, price). JSON only.", False),
    ("prose", "Write a factual essay about the history of the printing press.", False),
]


def ask(a, text: str, tokens: int, thinking: bool) -> dict:
    name = a.model.lower()
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    if "glimmer-official" in name:
        body.update(temperature=1.0, top_p=0.95, top_k=64)
    elif "glimmer" in name:
        body.update(temperature=0.6, top_p=0.95, top_k=40)
    elif "mistral" in name:   # always thinks; its template has no switch
        body.update(temperature=1.0, top_p=0.95)
    else:
        body.update(temperature=1.0, top_p=0.95, top_k=20)
    if "mistral" not in name:
        body["reasoning_effort"] = "high" if thinking else "none"
        if not thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, last, usage, text_out = time.perf_counter(), None, None, {}, ""
    with urllib.request.urlopen(request, timeout=900) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                d = choice.get("delta") or {}
                piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    text_out += piece
    if first is None:
        sys.exit("The server sent no text. Look at its window for the reason.")
    return {"prompt": usage.get("prompt_tokens", 0), "tokens": usage.get("completion_tokens", 0), "ttft": first - start,
            "seconds": last - first, "text": text_out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--url", default="http://127.0.0.1:8085")
    ap.add_argument("--what", default="write,read")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--read", type=int, default=25000, help="about how many tokens the long prompt has")
    a = ap.parse_args()
    print("loading and warming up ...", flush=True)
    ask(a, "Say hello.", 16, True)
    ask(a, "Count from 1 to 60.", 150, True)
    if "write" in a.what:
        tokens = seconds = 0
        for name, prompt, thinking in TASKS:
            r = ask(a, prompt if name == "edit a file" else f"{prompt}\n(run {random.random()})", a.tokens, thinking)
            tokens += r["tokens"] - 1
            seconds += r["seconds"]
            print(f"write  {name:12s} {r['tokens']:5d} tokens  {(r['tokens'] - 1) / max(r['seconds'], 1e-3):7.1f} tok/s", flush=True)
        print(f"write  {'AVERAGE':12s} {tokens:5d} tokens  {tokens / max(seconds, 1e-3):7.1f} tok/s", flush=True)
    if "read" in a.what:
        source = "".join((REPO / "src/program/serve" / f).read_text(encoding="utf-8")
                         for f in ("session_engine.cpp", "batch_round.cpp", "protocol.cpp")) * 6
        half, code = int(a.read * 1.9), random.randint(10000, 99999)
        prompt = (f"Run {random.random()}.\n{source[:half]}\n// The storage code of Hamburg is {code}.\n{source[half:2 * half]}"
                  "\n\nWhat is the storage code of Hamburg? Answer with the number only.")
        r = ask(a, prompt, 500, False)
        print(f"read   {r['prompt']:6d} tokens  {r['prompt'] / r['ttft']:7.0f} tok/s  first token after {r['ttft']:.2f} s  "
              f"number {'found' if str(code) in r['text'] else 'NOT FOUND'}")


if __name__ == "__main__":
    main()
