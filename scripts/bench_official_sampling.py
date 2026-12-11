#!/usr/bin/env python3
"""Official Qwen4-35B-A3B Thinking & Non-Thinking sampling benchmark & stability verifier.

Uses the exact official Qwen4 sampling defaults from Strata's serve/qwen4_dialect.py:
  - Thinking (high):    temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
  - Non-Thinking (off): temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0

Measures decode tok/s (median, mean, min, max), MTP draft acceptance rate, expert cache hit %,
thinking stability (reasoning completion, no repetition loops, coherent Chinese & English answers).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

STRATA_ROOT = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata"
CONTROL_ROOT = sorted((STRATA_ROOT / "components" / "control").glob("*"))[-1]
CONTROL_PY = CONTROL_ROOT / "python" / "python.exe"
BASE_CONFIG = sorted(p for p in (STRATA_ROOT / "install").glob("strata-qwen4-35b-a3b-*.json") if not p.name.endswith(".bak"))[0]
LEDGER_PATH = Path(__file__).resolve().parent / "ledger_official.jsonl"

SAMPLING_THINKING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

SAMPLING_NON_THINKING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}

WARMUP_PROMPT = (
    "请简明解释 RTX 4090 Ada Lovelace 架构中 SM、72MB L2 缓存和 GDDR6X 显存带宽如何影响 MoE 大模型解码速度。"
)

THINK_PROMPTS = [
    ("zh_math", "证明存在无穷多个形如 4k+3 的素数，并给出一段简洁的 Python 代码输出前 30 个这样的素数。"),
    ("zh_code", "用 Python 实现一个支持 O(1) get/put 和 TTL 过期淘汰的线程安全 LRU 缓存，简述并发锁设计权衡。"),
    ("en_algo", "Given an array of integers and target k, explain the O(n) algorithm to count subarrays whose sum equals k, prove its correctness for negative numbers, and write clean Python code."),
    ("en_cuda", "Explain why overlapping a 16-block PCIe zero-copy fetch kernel with a VRAM-bound grouped GEMV kernel inside a CUDA Graph beats a 384-block fetch kernel on an RTX 4090."),
]

NON_THINK_PROMPTS = [
    ("zh_sys", "请详细解释 Windows 11 下 PCIe Gen4 x16 固定内存（Pinned Memory）传输与 GPU 显存带宽之间的平衡策略，并给出 4 条工程优化建议。"),
    ("zh_code", "请用 C++20 编写一个无锁单生产者单消费者（SPSC）环形缓冲区，使用 std::atomic 的 acquire-release 内存序，并逐条说明原因。"),
    ("en_moe", "Compare Mixture-of-Experts (MoE) top-k routing with dense transformer FFNs across GDDR6X memory bandwidth, L2 cache reuse, and speculative decoding acceptance rate."),
    ("en_algo", "Implement Dijkstra's shortest path and A* search in Python for a weighted 2D grid with obstacles, including type annotations and heuristic admissibility notes."),
]


def check_no_strata_running() -> None:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process strata,strata-q4-lite -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
        capture_output=True, text=True,
    )
    pids = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    if pids:
        raise RuntimeError(f"Another strata engine process is active (PIDs: {pids})")


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok" or data.get("ready") is True:
                        return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server not ready within {timeout}s")


def post_chat(port: int, prompt: str, max_tokens: int, think: bool, seed: int) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    samp = SAMPLING_THINKING if think else SAMPLING_NON_THINKING
    payload = {
        "model": "qwen4-35b-a3b-ud-q8_k_xl",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        **samp,
        "chat_template_kwargs": {"reasoning_effort": "high"} if think else {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    elapsed = time.perf_counter() - t0
    data = json.loads(raw)
    data["_client_wall_s"] = elapsed
    return data


def has_degenerate_loop(text: str) -> bool:
    if len(text) < 250:
        return False
    tail = text[-600:]
    for step in (20, 32, 48):
        for i in range(0, max(0, len(tail) - step * 5), step):
            pat = tail[i : i + step]
            non_ws = "".join(ch for ch in pat if not ch.isspace())
            if len(non_ws) >= 12 and len(set(non_ws)) >= 6 and tail.count(pat) >= 6:
                return True
    return False


def parse_log_tail(log_text: str) -> dict:
    info: dict = {}
    m = re.search(r"expert cache\s+(\d+)\s+slots,\s+([\d.]+)\s+GiB", log_text)
    if m:
        info["cache_slots"] = int(m.group(1))
    hits = [float(x) for x in re.findall(r"hit rate:\s+([\d.]+)%", log_text)]
    if hits:
        info["hit_pct_mean"] = round(statistics.mean(hits), 2)
    pairs = re.findall(r"drafts accepted\s+(\d+)\s+of\s+(\d+)", log_text)
    if pairs:
        acc = sum(int(a) for a, _ in pairs)
        prop = sum(int(b) for _, b in pairs)
        if prop > 0:
            info["mtp_accept_mean"] = round(100.0 * acc / prop, 2)
            info["drafts_accepted"] = acc
            info["drafts_proposed"] = prop
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--replace-arg", action="append", default=[])
    ap.add_argument("--use-live-config", action="store_true")
    args = ap.parse_args()

    check_no_strata_running()
    cfg_src = BASE_CONFIG
    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    if args.exe:
        cfg["exe"] = args.exe
    cfg["port"] = args.port
    cfg["vision"] = None
    cfg["ui_vision_enabled"] = False

    arg_list = [a for a in cfg.get("args", []) if a != "--vision"]
    for rep in args.replace_arg:
        k, v = rep.split("=", 1)
        if k in arg_list:
            idx = arg_list.index(k)
            if idx + 1 < len(arg_list):
                arg_list[idx + 1] = v
        else:
            arg_list.extend([k, v])
    if args.extra_args:
        for tok in args.extra_args.split(";"):
            tok = tok.strip()
            if tok:
                arg_list.append(tok)
    cfg["args"] = arg_list
    cfg["args_written"] = list(arg_list)

    tmpdir = Path(tempfile.mkdtemp(prefix="strata_off_"))
    cfg_path = tmpdir / "bench_cfg.json"
    log_path = tmpdir / "engine.log"
    srv_log_path = tmpdir / "server.log"
    cfg["log"] = str(log_path)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(CONTROL_ROOT)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = [
        str(CONTROL_PY), "-u",
        str(CONTROL_ROOT / "serve" / "server.py"),
        "--engine", "strata",
        "--config", str(cfg_path),
        "--port", str(args.port),
    ]
    srv_log = open(srv_log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(CONTROL_ROOT), env=env, stdout=srv_log, stderr=subprocess.STDOUT)

    try:
        ready_s = wait_ready(args.port, proc, timeout=180.0)
        print(f"[{args.label}] Server ready in {ready_s:.2f}s", flush=True)

        # Warmup (non-thinking official)
        w = post_chat(args.port, WARMUP_PROMPT, max_tokens=160, think=False, seed=42)
        wt = w.get("timings") or {}
        print(f"  warmup: dec={wt.get('predicted_per_second', 0):.1f} t/s", flush=True)

        # 1. Official Non-Thinking (T=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
        nt_results = []
        nt_log_pos = log_path.stat().st_size if log_path.exists() else 0
        for i, (tag, p) in enumerate(NON_THINK_PROMPTS):
            r = post_chat(args.port, p, max_tokens=512, think=False, seed=201 + i)
            t = r.get("timings") or {}
            msg = r["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            dec_tps = float(t.get("predicted_per_second") or 0.0)
            n_out = int(t.get("predicted_n") or r.get("usage", {}).get("completion_tokens") or 0)
            loop_flag = has_degenerate_loop(content)
            think_leak = ("<think>" in content) or bool(reasoning.strip())
            nt_results.append({
                "tag": tag, "dec_tps": round(dec_tps, 2), "n_out": n_out,
                "finish": r["choices"][0].get("finish_reason"),
                "loop": loop_flag, "think_leak": think_leak,
                "preview": content[:90].replace("\n", " "),
            })
            print(f"  non-think [{tag}]: {dec_tps:.1f} t/s ({n_out} tok, finish={nt_results[-1]['finish']}, loop={loop_flag}, leak={think_leak})", flush=True)
        nt_log_end = log_path.stat().st_size if log_path.exists() else 0
        nt_log = log_path.read_text(encoding="utf-8", errors="replace")[nt_log_pos:nt_log_end] if log_path.exists() else ""
        nt_meta = parse_log_tail(nt_log)

        # 2. Official Thinking (T=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, effort=high)
        th_results = []
        th_log_pos = nt_log_end
        for i, (tag, p) in enumerate(THINK_PROMPTS):
            r = post_chat(args.port, p, max_tokens=1024, think=True, seed=101 + i)
            t = r.get("timings") or {}
            msg = r["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            dec_tps = float(t.get("predicted_per_second") or 0.0)
            n_out = int(t.get("predicted_n") or r.get("usage", {}).get("completion_tokens") or 0)
            loop_flag = has_degenerate_loop(reasoning) or has_degenerate_loop(content)
            has_answer = len(content.strip()) > 20
            th_results.append({
                "tag": tag, "dec_tps": round(dec_tps, 2), "n_out": n_out,
                "finish": r["choices"][0].get("finish_reason"),
                "reasoning_chars": len(reasoning), "answer_chars": len(content),
                "has_answer": has_answer, "loop": loop_flag,
                "answer_preview": content[:90].replace("\n", " "),
            })
            print(f"  thinking  [{tag}]: {dec_tps:.1f} t/s ({n_out} tok, finish={th_results[-1]['finish']}, think={len(reasoning)}ch, ans={len(content)}ch, loop={loop_flag})", flush=True)
        th_log_end = log_path.stat().st_size if log_path.exists() else 0
        th_log = log_path.read_text(encoding="utf-8", errors="replace")[th_log_pos:th_log_end] if log_path.exists() else ""
        th_meta = parse_log_tail(th_log)

        full_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        full_meta = parse_log_tail(full_log)

        nt_speeds = [x["dec_tps"] for x in nt_results]
        th_speeds = [x["dec_tps"] for x in th_results]
        rec = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "label": args.label,
            "exe": cfg["exe"],
            "env": args.env,
            "ready_s": round(ready_s, 2),
            "cache_slots": full_meta.get("cache_slots"),
            "non_thinking": {
                "sampling": SAMPLING_NON_THINKING,
                "median": round(statistics.median(nt_speeds), 2),
                "mean": round(statistics.mean(nt_speeds), 2),
                "min": round(min(nt_speeds), 2),
                "max": round(max(nt_speeds), 2),
                "loops": sum(1 for x in nt_results if x["loop"]),
                "leaks": sum(1 for x in nt_results if x["think_leak"]),
                "mtp_accept_mean": nt_meta.get("mtp_accept_mean"),
                "hit_pct_mean": nt_meta.get("hit_pct_mean"),
                "runs": nt_results,
            },
            "thinking": {
                "sampling": SAMPLING_THINKING,
                "median": round(statistics.median(th_speeds), 2),
                "mean": round(statistics.mean(th_speeds), 2),
                "min": round(min(th_speeds), 2),
                "max": round(max(th_speeds), 2),
                "loops": sum(1 for x in th_results if x["loop"]),
                "answered": sum(1 for x in th_results if x["has_answer"]),
                "mtp_accept_mean": th_meta.get("mtp_accept_mean"),
                "hit_pct_mean": th_meta.get("hit_pct_mean"),
                "runs": th_results,
            },
        }
        with open(LEDGER_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"\n=== SUMMARY [{args.label}] ===\n"
            f"  Non-Thinking (T=0.7, top_p=0.8, top_k=20, pp=1.5): med={rec['non_thinking']['median']} mean={rec['non_thinking']['mean']} "
            f"[{rec['non_thinking']['min']}..{rec['non_thinking']['max']}] t/s | accept={nt_meta.get('mtp_accept_mean')}% | loops={rec['non_thinking']['loops']} leaks={rec['non_thinking']['leaks']}\n"
            f"  Thinking     (T=1.0, top_p=0.95, top_k=20, high):  med={rec['thinking']['median']} mean={rec['thinking']['mean']} "
            f"[{rec['thinking']['min']}..{rec['thinking']['max']}] t/s | accept={th_meta.get('mtp_accept_mean')}% | answered={rec['thinking']['answered']}/{len(th_results)} loops={rec['thinking']['loops']}\n",
            flush=True,
        )
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        srv_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
