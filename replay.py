import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import plistlib
import random
import re
import shutil
import signal
import socket
import subprocess
from tempfile import TemporaryDirectory
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


HTTP = build_opener(ProxyHandler({}))
WORDS = (
    "buffer cache worker queue window disk result input output test session "
    "batch retry delay block model index request memory read write file "
    "handle record trace table thread client offset page query timer"
).split()
METRICS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_cached_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
    "done_reason",
)


def arguments():
    parser = argparse.ArgumentParser(description="Replay synthetic local AI sessions on macOS.")
    parser.add_argument("output", type=Path, help="new JSON Lines file")
    parser.add_argument("--models", type=Path, required=True, help="source Ollama model store to clone")
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", type=Path, default=shutil.which("ollama"))
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--session", type=int, help="replay only this zero-based session from the workload")
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--schedule", choices=("interleaved", "serial"), default="interleaved")
    parser.add_argument("--prefix-words", type=int, default=1500)
    parser.add_argument("--turn-words", type=int, default=250)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chat", action="store_true", help="replay actual assistant replies through /api/chat")
    parser.add_argument("--resume-after-turn", type=int, help="keep this many chat turns when resuming")
    parser.add_argument("--disk-cache-mib", type=int, default=1024, help="persistent cache budget, 0 disables")
    transition = parser.add_mutually_exclusive_group()
    transition.add_argument("--unload-before-repeat", action="store_true")
    transition.add_argument("--switch-model", help="preload a second local model before resuming")
    parser.add_argument("--cache-trace", action="store_true")
    parser.add_argument("--record-text", action="store_true")
    parser.add_argument("--sampler", type=Path, help="compiled sample_macos executable")
    args = parser.parse_args()
    for key in ("sessions", "turns", "prefix_words", "turn_words", "context"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if platform.system() != "Darwin":
        parser.error("this recorder uses macOS telemetry")
    if args.disk_cache_mib != 0 and args.disk_cache_mib < 1024:
        parser.error("Ollama requires a disk cache of at least 1024 MiB when enabled")
    if args.session is not None and not 0 <= args.session < args.sessions:
        parser.error("--session must select an existing session")
    if args.switch_model == args.model:
        parser.error("--switch-model must select another model")
    if args.resume_after_turn is not None and (not args.chat or not 1 <= args.resume_after_turn <= args.turns):
        parser.error("--resume-after-turn needs --chat and a value from 1 to --turns")
    if args.binary is None:
        parser.error("Ollama executable unavailable")
    if not (args.models / "manifests").is_dir():
        parser.error("--models must point to an existing model store")
    return args


@contextmanager
def http_response(address, path, data=None, timeout=90):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(address + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with HTTP.open(req, timeout=timeout) as response:
            yield response
    except HTTPError as exc:
        raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read().decode()}") from exc


def request(address, path, data=None, timeout=90):
    with http_response(address, path, data, timeout) as response:
        return json.load(response)


def generate(address, data, record_text):
    chat = "messages" in data
    path = "/api/chat" if chat else "/api/generate"
    started = time.monotonic_ns()
    first_text = None
    chunks = []
    with http_response(address, path, data) as response:
        for line in response:
            piece = json.loads(line)
            if "error" in piece:
                raise RuntimeError(piece["error"])
            chunk = piece.get("message", {}).get("content") if chat else piece.get("response")
            if chunk:
                if first_text is None:
                    first_text = time.monotonic_ns()
                chunks.append(chunk)
            if piece.get("done"):
                if first_text is None or not piece.get("eval_count"):
                    raise RuntimeError("Ollama completed without generated text")
                reply = "".join(chunks)
                timing = {
                    "started_ns": started,
                    "first_text_ms": round((first_text - started) / 1_000_000, 3),
                    "wall_ms": round((time.monotonic_ns() - started) / 1_000_000, 3),
                    "output_sha256": sha256(reply.encode()).hexdigest(),
                }
                if record_text:
                    timing["output_text"] = reply
                return piece, timing, reply
    raise RuntimeError("Ollama closed the stream before reporting completion")


@contextmanager
def ollama_server(args, log, models_dir, cache_dir):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    host = f"127.0.0.1:{port}"
    address = f"http://{host}"
    env = {key: value for key, value in os.environ.items() if not key.startswith("OLLAMA_")}
    env.update(
        OLLAMA_HOST=host,
        OLLAMA_MODELS=str(models_dir),
        OLLAMA_NO_CLOUD="true",
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_MAX_LOADED_MODELS="1",
        OLLAMA_KV_CACHE_DIR=str(cache_dir),
        OLLAMA_KV_CACHE_DISK_SIZE=str(args.disk_cache_mib * 1024 * 1024),
    )
    if args.cache_trace:
        env["OLLAMA_DEBUG"] = "2"
    with subprocess.Popen(
        [str(args.binary.resolve()), "serve"],
        env=env, stdout=log, stderr=log, start_new_session=True,
    ) as server:
        try:
            deadline = time.monotonic() + 20
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    version = request(address, "/api/version", timeout=1)
                except (URLError, TimeoutError):
                    time.sleep(0.1)
                else:
                    break
            else:
                raise RuntimeError("isolated Ollama server failed to start")
            yield address, server.pid, version["version"]
        finally:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def process_tree(pid):
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True).splitlines()
    processes = [tuple(map(int, row.split())) for row in rows]
    descendants = {pid}
    previous_count = 0
    while previous_count < len(descendants):
        previous_count = len(descendants)
        descendants.update(child for child, parent, _ in processes if parent in descendants)
    return {process: 1024 * rss for process, _, rss in processes if process in descendants}


@contextmanager
def sample_processes(executable, pid, path):
    if executable is None:
        yield
        return
    stop = threading.Event()
    failures = []
    with path.open("x") as output:
        def record():
            while not stop.is_set():
                try:
                    started = time.monotonic_ns()
                    raw = subprocess.check_output([str(executable.resolve()), str(pid)], timeout=3)
                    sample = json.loads(raw)
                    output.write(json.dumps({"sample_ns": started, **sample}) + "\n")
                    output.flush()
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    failures.append(exc)
                    return
                stop.wait(0.25)

        worker = threading.Thread(target=record, name="process-sampler")
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()
        if failures:
            raise RuntimeError("native process sampler failed") from failures[0]


def system_counters():
    vm = subprocess.check_output(["vm_stat"], text=True)
    page_size = int(re.search(r"page size of (\d+) bytes", vm)[1])
    swapouts = int(re.search(r"^Swapouts:\s+(\d+)", vm, re.M)[1])
    entries = plistlib.loads(subprocess.check_output(["ioreg", "-a", "-r", "-c", "IOBlockStorageDriver"]))
    disks = [entry["Statistics"] for entry in entries if "Statistics" in entry]
    if not disks:
        raise RuntimeError("macOS block storage driver counters unavailable")
    return {
        "system_swapout_bytes": swapouts * page_size,
        "system_disk_read_bytes": sum(disk["Bytes (Read)"] for disk in disks),
        "system_disk_write_bytes": sum(disk["Bytes (Write)"] for disk in disks),
    }


def sessions_to_replay(args):
    return range(args.sessions) if args.session is None else (args.session,)


def turn_order(args):
    order = [(session, turn) for turn in range(args.turns) for session in sessions_to_replay(args)]
    return sorted(order) if args.schedule == "serial" else order


def prompts(args):
    rngs = [random.Random(session) for session in range(args.sessions)]
    histories = [
        f"System: Summarize the work log in one short sentence. Session {session}.\nWork log:\n"
        + " ".join(rng.choices(WORDS, k=args.prefix_words))
        for session, rng in enumerate(rngs)
    ]
    for session, turn in turn_order(args):
        histories[session] += "\nUser: " + " ".join(rngs[session].choices(WORDS, k=args.turn_words)) + "\nAssistant:"
        yield "turn", session, turn, histories[session]
        if turn + 1 < args.turns:
            histories[session] += " Work log recorded."
    for session in sessions_to_replay(args):
        yield "repeat-last", session, args.turns - 1, histories[session]


def chat_prompts(args, replies):
    histories = {}
    rngs = {}
    for session in sessions_to_replay(args):
        rngs[session] = random.Random(session)
        work_log = " ".join(rngs[session].choices(WORDS, k=args.prefix_words))
        instructions = f"Summarize the work log in one short sentence. Session {session}.\nWork log:\n{work_log}"
        histories[session] = [{"role": "system", "content": instructions}]
    for session, turn in turn_order(args):
        messages = histories[session]
        entry = " ".join(rngs[session].choices(WORDS, k=args.turn_words))
        messages.append({"role": "user", "content": f"New work log entry:\n{entry}"})
        yield "turn", session, turn, messages.copy()
        messages.append({"role": "assistant", "content": replies.pop((session, turn))})
    resume_after = args.turns if args.resume_after_turn is None else args.resume_after_turn
    history_end = 1 + 2 * resume_after
    for session in sessions_to_replay(args):
        messages = histories[session][:history_end] + [{"role": "user", "content": "What should I work on next?"}]
        yield "resume", session, resume_after, messages


def cache_bytes(path):
    return sum(file.stat().st_size for file in path.rglob("*.kv") if file.is_file())


def transition_runner(address, args, pid):
    before = set(process_tree(pid)) - {pid}
    if not before:
        raise RuntimeError("expected a live model runner before the transition")
    payload = {"model": args.model, "keep_alive": 0}
    expected = set()
    if args.switch_model:
        payload = {
            "model": args.switch_model,
            "keep_alive": "15m",
            "stream": False,
            "options": {"num_ctx": args.context},
        }
        expected = {args.switch_model}
    request(address, "/api/generate", payload)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        active = {model["name"] for model in request(address, "/api/ps")["models"]}
        current = set(process_tree(pid)) - {pid}
        if active == expected and not before.intersection(current) and (not expected or current):
            return sorted(before), sorted(current) if expected else []
        time.sleep(0.1)
    raise RuntimeError("the model transition did not replace the original runner")


def replay(args, output, address, pid, version, cache_dir):
    def write(row):
        output.write(json.dumps(row) + "\n")
        output.flush()

    available = {item["name"]: item["digest"] for item in request(address, "/api/tags")["models"]}
    if args.model not in available:
        raise RuntimeError(f"{args.model!r} is unavailable in the selected local model store")
    if args.switch_model and args.switch_model not in available:
        raise RuntimeError(f"{args.switch_model!r} is unavailable in the selected local model store")
    if args.switch_model and available[args.switch_model] == available[args.model]:
        raise RuntimeError("the alternate model has the same digest as the primary model")
    baseline = system_counters()
    write({
        "kind": "run",
        "ollama_version": version,
        "engine_sha256": args.engine_sha256,
        "macos": platform.mac_ver()[0],
        "hardware": subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "model": args.model,
        "model_digest": available[args.model],
        "sessions": args.sessions if args.session is None else 1,
        "selected_session": args.session,
        "turns": args.turns,
        "resume_after_turn": args.resume_after_turn,
        "schedule": args.schedule,
        "chat": args.chat,
        "disk_cache_mib": args.disk_cache_mib,
        "unload_before_repeat": args.unload_before_repeat,
        "switch_model": args.switch_model,
        "switch_model_digest": available.get(args.switch_model),
        "cache_trace": args.cache_trace,
        "prefix_words": args.prefix_words,
        "turn_words": args.turn_words,
        "context": args.context,
        "baseline": baseline,
    })
    old_runners = None
    alternate_runners = []
    replies = {}
    workload = chat_prompts(args, replies) if args.chat else prompts(args)
    for kind, session, turn, prompt in workload:
        if kind != "turn" and (args.unload_before_repeat or args.switch_model) and old_runners is None:
            started = time.monotonic_ns()
            old_runners, alternate_runners = transition_runner(address, args, pid)
            write({
                "kind": "unload",
                "started_ns": started,
                "wall_ms": round((time.monotonic_ns() - started) / 1_000_000, 3),
                "stopped_runners": old_runners,
                "alternate_runners": alternate_runners,
                "persistent_cache_file_bytes": cache_bytes(cache_dir),
            })
        if args.chat:
            payload = {"messages": prompt, "truncate": False}
            prompt_bytes = json.dumps(prompt, ensure_ascii=False, separators=(",", ":")).encode()
        else:
            payload = {"prompt": prompt, "raw": True}
            prompt_bytes = prompt.encode()
        result, timing, reply = generate(address, {
            "model": args.model,
            **payload,
            "stream": True,
            "think": False,
            "keep_alive": "15m",
            "options": {"num_ctx": args.context, "num_predict": 16, "temperature": 0, "seed": 1},
        }, args.record_text)
        if args.chat and kind == "turn":
            replies[session, turn] = reply
        active = request(address, "/api/ps")["models"]
        reported = next(item for item in active if item["name"] == args.model)
        counters = system_counters()
        processes = process_tree(pid)
        if kind != "turn" and alternate_runners:
            if len(active) != 1 or set(alternate_runners).intersection(processes):
                raise RuntimeError("the alternate runner was still loaded after the primary model resumed")
            alternate_runners = []
        write({
            "kind": kind,
            "session": session,
            "turn": turn,
            **timing,
            "prompt_bytes": len(prompt_bytes),
            "prompt_sha256": sha256(prompt_bytes).hexdigest(),
            "runner_pids": sorted(set(processes) - {pid}),
            "process_tree_rss_bytes": sum(processes.values()),
            "ollama_reported_model_bytes": reported["size"],
            **{key: result[key] for key in METRICS if key in result},
            **{key: counters[key] - baseline[key] for key in counters},
        })


def main():
    args = arguments()
    with args.binary.resolve().open("rb") as engine:
        args.engine_sha256 = file_digest(engine, "sha256").hexdigest()
    with args.output.open("x") as output, args.output.with_suffix(".server.log").open("x") as log:
        with TemporaryDirectory(prefix="local-inference-replay-") as directory:
            models_dir = Path(directory) / "models"
            cache_dir = Path(directory) / "checkpoints"
            subprocess.run(["cp", "-cRL", args.models, models_dir], check=True)
            with ollama_server(args, log, models_dir, cache_dir) as (address, pid, version):
                with sample_processes(args.sampler, pid, args.output.with_suffix(".process.jsonl")):
                    replay(args, output, address, pid, version, cache_dir)


if __name__ == "__main__":
    main()
