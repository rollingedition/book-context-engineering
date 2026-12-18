"""Restart-safe queue for the recorded runs of Context Engineering.

A job is one cold call: a prompt, its token budget and its key, the SHA-256 of the prompt's token IDs. Jobs wait in
scratch, in queue/NAME.jsonl. A run answers the jobs whose call file does not yet exist, one file per call, in
scratch under recordings/NAME/calls/. A restart skips the finished calls. The recording goes into the book (through
Recording, with its manifest) only when every call exists; until then nothing is copied.

    python recordings/queue.py run NAME --model 0.6b --limit-seconds 480
    python recordings/queue.py serve NAME --model 4b     # loads the model once; stops when NAME.stop exists
    python recordings/queue.py status NAME --model 0.6b
    python recordings/queue.py check NAME --model 0.6b

Run it in the background, or with --limit-seconds, so no command passes the 10-minute limit, and run it again to
carry on. Each cold call starts with llm.reset(), so the runtime reuses no prefix from the call before. A job with
"warm": true skips that reset and reuses the cache the call before it left (chapter 5's whole tariff); such a queue must
run in one process, with no --limit-seconds, or its later calls lose the prefix they were recorded with.

A job with "grammar" (a llama.cpp GBNF string, chapter 6's masked arm) is answered under that grammar. Its key is the
prompt's key with the grammar's SHA-256 added (lib.replay.grammar_key), so the same prompt can be recorded once free and
once masked. A job with "arm" (chapter 9's cache on and off) has its key with the arm's SHA-256 added (lib.replay.arm_key):
the key must use the arm, because a cold and a warm call of one prompt would otherwise share a key and one would be
dropped as a duplicate. Jobs without "grammar" or "arm" keep their keys and behaviour exactly.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent
sys.path[:0] = [str(BOOK / "examples"), str(HERE)]  # lib, and recorded.py beside this file

from lib import replay, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds before any library loads)
from recorded import Recording, scratch  # noqa: E402

# This file is named queue.py, which shadows the standard library's queue module for anything that imports it
# later, so the folder that holds it leaves sys.path once the imports above are done.
sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != HERE]

N_CTX = {"0.6b": 16384, "4b": 32768}  # plan section 5.1: the 0.6B's sweeps stop at 16,384
THREADS = 4
SEED = 0
STOP = ["<|im_end|>"]
MAX_TOKENS = {"short": 32, "json": 256}
GGUF = {  # model label -> (repo, file); the revision, size and SHA-256 come from models.toml
    "4b": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    "0.6b": ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf"),
}
REUSE = re.compile(r"Llama\.generate: (\d+) prefix-match hit, remaining (\d+) prompt tokens to eval")


def queue_file(name: str) -> Path:
    return scratch() / "queue" / f"{name}.jsonl"


def recording_folder(name: str) -> Path:
    return scratch() / "recordings" / name


def log(message: str) -> None:
    path = scratch() / "plan" / "queue.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{stamp} {message}\n")
    print(message, flush=True)


def read_jobs(name: str) -> list[dict]:
    path = queue_file(name)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def enqueue(name: str, model: str, jobs: list[dict]) -> dict:
    """Add jobs for one recording. Each job has job_id, item_id, kind, split, setting, max_tokens and prompt.

    The key and the prompt's token count are computed here with the model's tokenizer. A call whose key is already
    queued is not added again, so re-running the enqueue is harmless.
    """
    tk = tokens.Tokens(model)
    path = queue_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = {job["key"] for job in read_jobs(name)}
    added = 0
    with path.open("a", encoding="utf-8") as f:
        for job in jobs:
            ids = tk.encode(job["prompt"])
            if len(ids) + job["max_tokens"] > N_CTX[model]:
                raise ValueError(f"{job['job_id']}: {len(ids)} prompt tokens and {job['max_tokens']} output "
                                 f"do not fit in the {N_CTX[model]}-token context of the {model} model")
            key = replay.job_key(job, ids)
            if key in seen:
                continue
            seen.add(key)
            row = dict(job, key=key, prompt_tokens=len(ids), model=model)
            f.write(json.dumps(row, sort_keys=True) + "\n")
            added += 1
    return {"added": added, "queued": len(seen)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_pins(model: str) -> dict:
    """The pins of one model's GGUF, read from recordings/models.toml (the single source for the pins)."""
    repo, file = GGUF[model]
    for entry in tomllib.loads((HERE / "models.toml").read_text(encoding="utf-8"))["model"]:
        if entry["repo"] == repo:
            pinned = entry["files"][file]
            return {"repo": repo, "revision": entry["revision"], "file": file, "licence": entry["licence"],
                    "sha256": pinned["sha256"], "size": pinned["size"]}
    raise KeyError(f"{repo} is not pinned in models.toml")


def gguf_path(model: str) -> Path:
    """The cached GGUF at its pinned revision, checked for size and SHA-256 before use."""
    pins = model_pins(model)
    path = tokens.hf_file(pins["repo"], pins["revision"], pins["file"])
    if path.stat().st_size != pins["size"]:
        raise ValueError(f"{pins['file']}: size differs from the pin")
    if sha256_file(path) != pins["sha256"]:
        raise ValueError(f"{pins['file']}: SHA-256 differs from the pin")
    return path


def load_llama(model: str):
    from llama_cpp import Llama

    return Llama(model_path=str(gguf_path(model)), n_ctx=N_CTX[model], n_threads=THREADS, n_threads_batch=THREADS,
                 seed=SEED, n_gpu_layers=0, verbose=True)


def parse_reuse(log_text: str, total: int) -> tuple[int, int]:
    """(reused, evaluated) from the verbose log. No prefix-match line means nothing was reused."""
    if "full prompt already cached" in log_text:
        return total, 0
    hits = REUSE.findall(log_text)
    if not hits:
        return 0, total
    reused, remaining = (int(x) for x in hits[-1])
    return reused, remaining


@contextlib.contextmanager
def stderr_to(path: Path):
    """Send the process's stderr, the runtime's verbose log included, into a file, at the file-descriptor level."""
    sys.stderr.flush()
    saved = os.dup(2)
    with path.open("wb") as f:
        os.dup2(f.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)


def run_call(llm, job: dict, tk: tokens.Tokens, stderr_path: Path) -> dict:
    ids = tk.encode(job["prompt"])
    if ids != llm.tokenize(job["prompt"].encode("utf-8"), special=True):
        raise RuntimeError(f"{job['job_id']}: the runtime tokenises this prompt differently from the book")
    if not job.get("warm"):
        llm.reset()  # a cold call: no prefix from the call before is reused; a "warm" job keeps the cache (chapter 5)
    extra = {}
    if job.get("grammar"):
        from llama_cpp import LlamaGrammar

        extra["grammar"] = LlamaGrammar.from_string(job["grammar"])
    with stderr_to(stderr_path):
        out = llm.create_completion(prompt=job["prompt"], max_tokens=job["max_tokens"], temperature=0.0,
                                    top_k=1, stop=STOP, **extra)
    usage, choice = out["usage"], out["choices"][0]
    if usage["prompt_tokens"] != len(ids):
        raise RuntimeError(f"{job['job_id']}: runtime counted {usage['prompt_tokens']} prompt tokens, "
                           f"the book {len(ids)}")
    reused, evaluated = parse_reuse(stderr_path.read_text(encoding="utf-8", errors="replace"), len(ids))
    if reused + evaluated != len(ids):
        raise RuntimeError(f"{job['job_id']}: reused and evaluated tokens do not add up to the prompt")
    return {"key": job["key"], "job_id": job["job_id"], "item_id": job["item_id"], "kind": job["kind"],
            "split": job["split"], "setting": job["setting"], "max_tokens": job["max_tokens"],
            "reply": choice["text"], "finish_reason": choice["finish_reason"],
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "reused_tokens": reused, "evaluated_tokens": evaluated}


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def llama_build() -> dict:
    import llama_cpp

    system_info = getattr(llama_cpp, "llama_print_system_info", None)
    info = system_info().decode("ascii", "replace").strip() if system_info else ""
    return {"llama_cpp_python": llama_cpp.__version__, "system_info": info}


def complete(name: str, model: str, jobs: list[dict], load_at_start: str) -> None:
    """Every call exists: write the recording into the book, with its manifest. Recording does the copy."""
    pins = model_pins(model)
    prompt_sha = hashlib.sha256("\n".join(sorted(j["key"] for j in jobs)).encode("utf-8")).hexdigest()
    manifest = {
        "pins": {k: pins[k] for k in ("repo", "revision", "file", "sha256", "size", "licence")},
        "thinking": "off: rendered with enable_thinking=False" if model == "0.6b" else "no thinking mode",
        "cpu_model": cpu_model(),
        "vcpus": os.cpu_count(),
        "threads": THREADS,
        "llama_cpp": llama_build(),
        "settings": {"temperature": 0.0, "top_k": 1, "seed": SEED, "n_ctx": N_CTX[model], "stop": STOP,
                     "max_tokens": MAX_TOKENS, "reset_before_each_cold_call": True},
        "load_average_at_start_of_last_run": load_at_start,
        "data_manifest_sha256": sha256_file(BOOK / "examples" / "data" / "railway" / "MANIFEST.json"),
        "jobs": len(jobs),
    }
    with Recording(name, model=pins["repo"], model_version=pins["revision"], prompt_sha256=prompt_sha,
                   fresh=False, **manifest):
        pass


def run(name: str, model: str, limit_seconds: float | None = None, max_jobs: int | None = None) -> dict:
    jobs = read_jobs(name)
    if any(j["model"] != model for j in jobs):
        raise ValueError(f"{name}: its jobs are for another model")
    calls = recording_folder(name) / "calls"
    calls.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (calls / f"{j['key']}.json").exists()]
    log(f"{name}: {len(jobs) - len(todo)} of {len(jobs)} calls recorded; {len(todo)} to run")
    load_at_start = " ".join(Path("/proc/loadavg").read_text().split()[:3])
    if todo:
        tk = tokens.Tokens(model)
        llm = load_llama(model)
        started, longest, done = time.monotonic(), 0.0, 0
        for job in todo:
            if max_jobs is not None and done >= max_jobs:
                break
            if limit_seconds is not None and time.monotonic() - started + longest > limit_seconds:
                break
            t0 = time.monotonic()
            call = run_call(llm, job, tk, scratch() / "queue" / f"{name}.stderr")
            write_json(calls / f"{job['key']}.json", call)
            seconds = time.monotonic() - t0
            longest, done = max(longest, seconds), done + 1
            log(f"{name}: call {done} ok, {job['prompt_tokens']} prompt tokens, {seconds:.1f} s, "
                f"reused {call['reused_tokens']}, completion {call['completion_tokens']}")
    remaining = sum(1 for j in jobs if not (calls / f"{j['key']}.json").exists())
    if remaining == 0 and jobs:
        complete(name, model, jobs, load_at_start)
        log(f"{name}: complete, copied into the book")
    return {"jobs": len(jobs), "done": len(jobs) - remaining, "remaining": remaining}


def stop_file(name: str) -> Path:
    return scratch() / "queue" / f"{name}.stop"


def pending(jobs: list[dict], calls: Path) -> list[dict]:
    """The jobs whose call file does not exist yet, in queue order. The only selection a serving run makes."""
    return [j for j in jobs if not (calls / f"{j['key']}.json").exists()]


def serve(name: str, model: str, poll_seconds: float = 1.0, max_polls: int | None = None) -> dict:
    """Load the model once, then answer each pending job in turn; with none pending, sleep a second and look again.
    Jobs appended by a driver while it runs are picked up on the next look. It stops when NAME.stop exists, and then,
    as run does, copies the recording into the book if every call exists."""
    calls = recording_folder(name) / "calls"
    calls.mkdir(parents=True, exist_ok=True)
    tk = tokens.Tokens(model)
    llm = load_llama(model)
    load_at_start = " ".join(Path("/proc/loadavg").read_text().split()[:3])
    polls = done = 0
    while not stop_file(name).exists():
        todo = pending(read_jobs(name), calls)
        if not todo:
            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            time.sleep(poll_seconds)
            continue
        job = todo[0]
        call = run_call(llm, job, tk, scratch() / "queue" / f"{name}.stderr")
        write_json(calls / f"{job['key']}.json", call)
        done += 1
        log(f"{name}: serve call {done} ok, {job['prompt_tokens']} prompt tokens, completion {call['completion_tokens']}")
    jobs = read_jobs(name)
    remaining = len(pending(jobs, calls))
    if remaining == 0 and jobs:
        complete(name, model, jobs, load_at_start)
        log(f"{name}: complete, copied into the book")
    return {"jobs": len(jobs), "done": len(jobs) - remaining, "remaining": remaining, "served": done}


def check(name: str, model: str) -> dict:
    """Replay every recorded call by its prompt's token IDs, and show that a changed prompt is a miss."""
    tk = tokens.Tokens(model)
    rep = replay.Replay(folder=recording_folder(name))
    jobs = [j for j in read_jobs(name) if (rep.calls_dir / f"{j['key']}.json").exists()]
    for job in jobs:
        ids = tk.encode(job["prompt"])
        if replay.job_key(job, ids) != job["key"]:  # a masked or an arm-keyed call is keyed by more than its prompt
            raise AssertionError(f"{job['job_id']}: the queued key differs from the key of its prompt")
        reply = json.loads((rep.calls_dir / f"{job['key']}.json").read_text(encoding="utf-8"))["reply"]
        if reply != json.loads((rep.calls_dir / f"{job['key']}.json").read_text(encoding="utf-8"))["reply"]:
            raise AssertionError(f"{job['job_id']}: replay differs from the recorded reply")
    if jobs:
        try:
            rep.answer(tk.encode(jobs[0]["prompt"] + " "))
        except replay.ReplayMiss:
            miss = "a changed prompt is a miss"
        else:
            raise AssertionError("a changed prompt was answered")
    else:
        miss = "no calls to check"
    return {"replayed": len(jobs), "check": miss}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "status", "check", "serve"):
        p = sub.add_parser(cmd)
        p.add_argument("name")
        p.add_argument("--model", required=True, choices=sorted(GGUF))
        if cmd == "serve":
            p.add_argument("--max-polls", type=int)  # for tests; a served run runs until NAME.stop exists
        if cmd == "run":
            p.add_argument("--limit-seconds", type=float)
            p.add_argument("--max-jobs", type=int)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        print(run(args.name, args.model, args.limit_seconds, args.max_jobs))
    elif args.cmd == "serve":
        print(serve(args.name, args.model, max_polls=args.max_polls))
    elif args.cmd == "status":
        jobs = read_jobs(args.name)
        calls = recording_folder(args.name) / "calls"
        done = sum(1 for j in jobs if (calls / f"{j['key']}.json").exists())
        print({"jobs": len(jobs), "done": done, "remaining": len(jobs) - done})
    else:
        print(check(args.name, args.model))


if __name__ == "__main__":
    main()
