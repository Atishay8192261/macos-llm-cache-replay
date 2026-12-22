import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Run counterbalanced checkpoint recency pairs on macOS.")
    parser.add_argument("output", type=Path, help="new results directory")
    parser.add_argument("--models", type=Path, required=True, help="source model store to clone for each arm")
    parser.add_argument("--model", required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--patched", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--prefix-words", type=int, default=5000)
    parser.add_argument("--disk-cache-mib", type=int, default=2048)
    parser.add_argument("--chat", action="store_true", help="continue actual chat histories")
    parser.add_argument("--switch-model", help="preload a second local model instead of requesting an unload")
    args = parser.parse_args()
    for engine in (args.stock, args.patched):
        if not engine.is_file():
            parser.error(f"missing engine {engine}")
    if args.stock.samefile(args.patched):
        parser.error("stock and patched must be different executables")
    if not (args.models / "manifests").is_dir():
        parser.error("--models must point to an existing model store")

    args.output.mkdir(parents=True)
    paths = []
    with TemporaryDirectory(prefix="inference-replay-") as scratch:
        root = Path(scratch)
        sampler = root / "sample_macos"
        subprocess.run([
            "xcrun", "clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            HERE / "sample_macos.c", "-o", sampler,
        ], check=True)
        for arm in ("1-stock", "1-patched", "2-patched", "2-stock"):
            _, kind = arm.split("-")
            engine = args.stock if kind == "stock" else args.patched
            path = args.output / f"{arm}.jsonl"
            subprocess.run([
                sys.executable, HERE / "replay.py", path,
                "--binary", engine, "--models", args.models, "--model", args.model,
                "--sessions", str(args.sessions), "--turns", "2", "--prefix-words", str(args.prefix_words),
                "--disk-cache-mib", str(args.disk_cache_mib), "--cache-trace",
                "--sampler", sampler,
                *(["--switch-model", args.switch_model] if args.switch_model else ["--unload-before-repeat"]),
                *(["--chat"] if args.chat else []),
            ], check=True)
            paths.append(path)
            print(f"Completed {arm}", flush=True)
    subprocess.run([sys.executable, HERE / "persistence.py", *paths], check=True)


if __name__ == "__main__":
    main()
