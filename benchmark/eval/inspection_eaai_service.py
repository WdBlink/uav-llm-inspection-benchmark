"""Unified EAAI model service supporting local MLX and OpenAI-compatible HTTP APIs.

Implements the exact stdin/stdout JSON-lines protocol expected by LocalModelClient:
  1. Emits {"kind": "ready", "backend": ..., "model": ...}
  2. Reads {"messages": [...], "seed": int} lines from stdin
  3. Emits {"kind": "response", "status": "completed"|"policy_timeout"|"runtime_failure",
            "text": ..., "wall_seconds": ..., "deadline_exceeded": bool, "usage": ...}
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request


def _run_mlx(args):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model_dir = Path(args.model_path).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"MLX model directory not found: {model_dir}")
    tok_cfg = {"local_files_only": True}
    if args.fix_mistral_regex:
        tok_cfg["fix_mistral_regex"] = True

    model, tokenizer = load(str(model_dir), tokenizer_config=tok_cfg, trust_remote_code=False)
    print(json.dumps({"kind": "ready", "backend": "mlx", "model": model_dir.name}), flush=True)

    used_calls, used_tokens = 0, 0
    for line in sys.stdin:
        request = json.loads(line)
        messages, seed = request["messages"], int(request["seed"])
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer.encode(prompt)
        if (
            len(encoded) > args.max_input_tokens
            or used_calls >= args.max_calls
            or used_tokens + len(encoded) + args.max_output_tokens > args.max_total_tokens
        ):
            print(json.dumps({"kind": "not_started", "reason": "request budget/context exhausted"}), flush=True)
            continue

        used_calls += 1
        mx.random.seed(seed)
        started = time.monotonic()
        text, generated, status, error = "", 0, "completed", None
        try:
            for chunk in stream_generate(
                model,
                tokenizer,
                prompt=encoded,
                max_tokens=args.max_output_tokens,
                sampler=make_sampler(temp=args.temperature, top_p=args.top_p),
            ):
                generated += 1
                text += chunk.text
                if generated >= args.max_output_tokens or (time.monotonic() - started) > args.max_request_seconds:
                    break
        except Exception as exc:
            status, error = "runtime_failure", repr(exc)

        wall = time.monotonic() - started
        deadline_exceeded = wall > args.max_request_seconds
        if deadline_exceeded and status == "completed":
            status = "policy_timeout"
        used_tokens += len(encoded) + generated
        result = {
            "kind": "response",
            "status": status,
            "text": text,
            "error": error,
            "wall_seconds": wall,
            "deadline_exceeded": deadline_exceeded,
            "usage": {"calls": 1, "tokens": len(encoded) + generated},
            "input_tokens_submitted": len(encoded),
            "generated_tokens_observed": generated,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)


def _run_openai(args):
    base_url = args.base_url.rstrip("/")
    is_local = base_url.startswith(("http://127.0.0.1", "http://localhost"))
    api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else ""
    if not api_key:
        if is_local:
            api_key = "local-no-key"
        else:
            raise RuntimeError(f"API key environment variable {args.api_key_env} is not set")
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    print(
        json.dumps({"kind": "ready", "backend": "openai", "model": args.model_name, "endpoint": endpoint}),
        flush=True,
    )

    used_calls, used_tokens = 0, 0
    for line in sys.stdin:
        request = json.loads(line)
        messages, seed = request["messages"], int(request["seed"])
        if used_calls >= args.max_calls or used_tokens >= args.max_total_tokens:
            print(json.dumps({"kind": "not_started", "reason": "request budget exhausted"}), flush=True)
            continue

        used_calls += 1
        payload = {
            "model": args.model_name,
            "messages": messages,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_output_tokens,
            "seed": seed,
        }
        if args.disable_thinking:
            payload["enable_thinking"] = False
        if args.reasoning_effort:
            payload["reasoning_effort"] = args.reasoning_effort

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        started = time.monotonic()
        text, status, error = "", "completed", None
        prompt_toks, comp_toks = 0, 0
        try:
            with urllib.request.urlopen(req, timeout=args.max_request_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            choices = raw.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                text = msg.get("content") or ""
            usage = raw.get("usage") or {}
            prompt_toks = int(usage.get("prompt_tokens") or 0)
            comp_toks = int(usage.get("completion_tokens") or 0)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            status, error = "runtime_failure", f"HTTP {exc.code}: {err_body}"
        except TimeoutError:
            status, error = "policy_timeout", "HTTP request timed out"
        except Exception as exc:
            if "timed out" in str(exc).lower():
                status, error = "policy_timeout", repr(exc)
            else:
                status, error = "runtime_failure", repr(exc)

        wall = time.monotonic() - started
        deadline_exceeded = wall > args.max_request_seconds or status == "policy_timeout"
        if deadline_exceeded and status == "completed":
            status = "policy_timeout"
        tot = prompt_toks + comp_toks
        used_tokens += tot
        result = {
            "kind": "response",
            "status": status,
            "text": text,
            "error": error,
            "wall_seconds": wall,
            "deadline_exceeded": deadline_exceeded,
            "usage": {"calls": 1, "tokens": tot},
            "input_tokens_submitted": prompt_toks,
            "generated_tokens_observed": comp_toks,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)


def _run_ollama(args):
    base_url = args.base_url.rstrip("/")
    endpoint = base_url if base_url.endswith("/api/chat") else f"{base_url}/api/chat"
    print(
        json.dumps({"kind": "ready", "backend": "ollama", "model": args.model_name, "endpoint": endpoint}),
        flush=True,
    )

    used_calls, used_tokens = 0, 0
    for line in sys.stdin:
        request = json.loads(line)
        messages, seed = request["messages"], int(request["seed"])
        if used_calls >= args.max_calls or used_tokens >= args.max_total_tokens:
            print(json.dumps({"kind": "not_started", "reason": "request budget exhausted"}), flush=True)
            continue

        used_calls += 1
        payload = {
            "model": args.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "num_predict": args.max_output_tokens,
                "num_ctx": args.max_input_tokens + args.max_output_tokens,
                "seed": seed,
            },
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        text, status, error = "", "completed", None
        prompt_toks, comp_toks = 0, 0
        try:
            with urllib.request.urlopen(req, timeout=args.max_request_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            msg = raw.get("message") or {}
            text = msg.get("content") or ""
            prompt_toks = int(raw.get("prompt_eval_count") or 0)
            comp_toks = int(raw.get("eval_count") or 0)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            status, error = "runtime_failure", f"HTTP {exc.code}: {err_body}"
        except TimeoutError:
            status, error = "policy_timeout", "Ollama HTTP request timed out"
        except Exception as exc:
            if "timed out" in str(exc).lower():
                status, error = "policy_timeout", repr(exc)
            else:
                status, error = "runtime_failure", repr(exc)

        wall = time.monotonic() - started
        deadline_exceeded = wall > args.max_request_seconds or status == "policy_timeout"
        if deadline_exceeded and status == "completed":
            status = "policy_timeout"
        tot = prompt_toks + comp_toks
        used_tokens += tot
        result = {
            "kind": "response",
            "status": status,
            "text": text,
            "error": error,
            "wall_seconds": wall,
            "deadline_exceeded": deadline_exceeded,
            "usage": {"calls": 1, "tokens": tot},
            "input_tokens_submitted": prompt_toks,
            "generated_tokens_observed": comp_toks,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mlx", "openai", "ollama"), required=True)
    parser.add_argument("--model-path", type=Path, help="Local MLX model directory (for --backend mlx)")
    parser.add_argument("--fix-mistral-regex", action="store_true")
    parser.add_argument("--model-name", default="", help="Remote/Ollama model ID")
    parser.add_argument("--base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="", help="Optional OpenAI/MiniMax reasoning_effort (e.g. minimal, low)")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-calls", type=int, default=32)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--max-total-tokens", type=int, default=180000)
    parser.add_argument("--max-request-seconds", type=float, default=60.0)
    args = parser.parse_args()

    if args.backend == "mlx":
        _run_mlx(args)
    elif args.backend == "ollama":
        _run_ollama(args)
    else:
        _run_openai(args)


if __name__ == "__main__":
    main()
