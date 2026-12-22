import argparse
import json
from pathlib import Path
import re
from statistics import median


CACHE_EVENT = re.compile(r'prefix_cache\.go:\d+.*?\bmatched=(\d+)\s+cached=(\d+)\s+left=(\d+)')
INFERENCE_DONE = re.compile(r'^\[GIN\].*\bPOST\s+"/api/(?:generate|chat)"')
MIB = 1024 * 1024


def cache_by_request(path):
    requests, lookups = [], []
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if event := CACHE_EVENT.search(line):
                    lookups.append(int(event[2]))
                if INFERENCE_DONE.search(line):
                    requests.append(lookups)
                    lookups = []
    return requests


def summarize(path):
    with path.open() as stream:
        run, *rows = (json.loads(line) for line in stream)
    expected = run["sessions"] * (run["turns"] + 1)
    if run["kind"] != "run" or len(rows) != expected:
        raise ValueError(f"{path.name} does not contain a complete replay")

    warm = [i for i, row in enumerate(rows) if row["kind"] == "turn" and row["turn"] > 0]
    if not warm:
        warm = [i for i, row in enumerate(rows) if row["kind"] == "turn"]
    requests = cache_by_request(path.with_suffix(".server.log"))
    if len(requests) == len(rows) and all(requests):
        reused = f"{median(requests[i][0] for i in warm):.0f}"
        extra = str(sum(len(lookups) - 1 for lookups in requests))
    else:
        reused = extra = "—"
    return (
        run["schedule"],
        f"{len(rows)}",
        f"{median(rows[i]['wall_ms'] for i in warm):.1f}",
        f"{median(rows[i]['prompt_eval_duration'] for i in warm) / 1_000_000:.1f}",
        reused,
        extra,
        f"{max(row['process_tree_rss_bytes'] for row in rows) / MIB:.1f}",
        f"{rows[-1]['system_disk_write_bytes'] / MIB:.1f}",
        f"{rows[-1]['system_swapout_bytes'] / MIB:.1f}",
    )


def main():
    parser = argparse.ArgumentParser(description="Summarize completed replay runs.")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    columns = (
        "Schedule", "Requests", "Warm wall ms", "Warm prefill ms", "Warm cached tokens", "Extra cache lookups",
        "Max sampled RSS MiB", "System writes MiB", "System swapouts MiB",
    )
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for path in args.runs:
        print("| " + " | ".join(summarize(path)) + " |")


if __name__ == "__main__":
    main()
