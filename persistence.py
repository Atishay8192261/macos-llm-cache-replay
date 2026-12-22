import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from summarize import INFERENCE_DONE, MIB


RESTORE = re.compile(r'msg="KV checkpoint restored" tokens=(\d+)')


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def cache_events_by_request(path):
    requests = []
    restores, evictions, deadline = [], 0, False
    with path.open() as stream:
        for line in stream:
            if match := RESTORE.search(line):
                restores.append(int(match[1]))
            if 'msg="evicting leaf"' in line:
                evictions += 1
            if 'msg="KV checkpoint drain incomplete at shutdown" error="context deadline exceeded"' in line:
                deadline = True
            if INFERENCE_DONE.search(line):
                requests.append((restores, evictions, deadline))
                restores, evictions, deadline = [], 0, False
    return requests


def process_totals(path):
    io = {}
    peak = 0
    for sample in records(path):
        tree = sample["processes"]
        peak = max(peak, sum(proc["physical_footprint_bytes"] for proc in tree))
        for proc in tree:
            identity = proc["pid"], proc["start_abstime"]
            reads, writes = io.get(identity, (0, 0))
            io[identity] = max(reads, proc["disk_read_bytes"]), max(writes, proc["disk_write_bytes"])
    return peak / MIB, sum(value[0] for value in io.values()) / MIB, sum(value[1] for value in io.values()) / MIB


def unload_workload(path):
    rows = records(path)
    if not rows or rows[0].get("kind") != "run":
        raise ValueError(f"{path.name} is not a replay request trace")
    run, *events = rows
    unload = [index for index, row in enumerate(events) if row["kind"] == "unload"]
    if (
        len(unload) != 1
        or len(events) != run["sessions"] * (run["turns"] + 1) + 1
        or not run["cache_trace"]
    ):
        raise ValueError(f"{path.name} is missing a complete traced unload workload")
    index = unload[0]
    switch, resumes = events[index], events[index + 1:]
    resume_kind = "resume" if run.get("chat") else "repeat-last"
    if len(resumes) != run["sessions"] or any(row["kind"] != resume_kind for row in resumes):
        raise ValueError(f"{path.name} has incomplete resume requests")
    if set(switch["stopped_runners"]).intersection(resumes[0]["runner_pids"]):
        raise ValueError(f"{path.name} reused the same runner after the unload")
    if run.get("switch_model"):
        alternate = set(switch.get("alternate_runners", []))
        if not alternate or alternate.intersection(resumes[0]["runner_pids"]):
            raise ValueError(f"{path.name} did not complete a round trip through the alternate model")
    return run, events, index


def measure(path):
    run, events, index = unload_workload(path)
    switch, resumes = events[index], events[index + 1:]
    cache_events = cache_events_by_request(path.with_suffix(".server.log"))
    if len(cache_events) != len(events):
        raise ValueError(f"{path.name} has an unaligned cache trace")
    restored_tokens = [max(tokens, default=0) for tokens, _, _ in cache_events[index + 1:]]
    hits = sum(tokens > 0 for tokens in restored_tokens)
    if run["disk_cache_mib"] == 0 and (hits != 0 or switch["persistent_cache_file_bytes"] != 0):
        raise ValueError(f"{path.name} used persistence in the disabled arm")
    footprint, reads, writes = process_totals(path.with_suffix(".process.jsonl"))
    return {
        "run": run,
        "workload": [(row["kind"], row.get("prompt_sha256")) for row in events],
        "resume_outputs": [row["output_sha256"] for row in resumes],
        "cache_mib": switch["persistent_cache_file_bytes"] / MIB,
        "restore_hits": hits,
        "restored_tokens": restored_tokens,
        "pre_unload_evictions": sum(evictions for _, evictions, _ in cache_events[:index]),
        # The unload returns before the drain finishes. Either side of its
        # access log can contain the deadline message.
        "drain_deadline_reached": any(deadline for _, _, deadline in cache_events[index:index + 2]),
        "unload_ms": switch["wall_ms"],
        "first_resume_ttft_ms": resumes[0]["first_text_ms"],
        "later_resume_ttft_ms": median(row["first_text_ms"] for row in resumes[1:] or resumes),
        "later_resume_prefill_ms": median(row["prompt_eval_duration"] for row in resumes[1:] or resumes) / 1_000_000,
        "peak_sampled_footprint_mib": footprint,
        "process_reads_mib": reads,
        "process_writes_mib": writes,
    }


def review_pairs(results):
    pairs = defaultdict(list)
    model_config = ("model_digest", "ollama_version", "hardware", "macos", "context", "schedule")
    for name, result in results.items():
        prefix, _, _ = name.rpartition("-")
        pairs[prefix].append((name, result))
    for label, pair in pairs.items():
        if len(pair) != 2:
            continue
        (old_name, old), (new_name, new) = sorted(pair)
        modes = {name.rsplit("-", 1)[-1] for name, _ in pair}
        if modes == {"stock", "patched"}:
            if old["run"]["disk_cache_mib"] != new["run"]["disk_cache_mib"]:
                raise ValueError(f"{label} compares implementations with different cache budgets")
            if old["run"].get("engine_sha256") == new["run"].get("engine_sha256"):
                raise ValueError(f"{label} uses the same binary in both implementation arms")
        elif modes == {"off", "on"}:
            if old["run"]["engine_sha256"] != new["run"]["engine_sha256"]:
                raise ValueError(f"{label} compares cache budgets on different binaries")
        else:
            continue
        if old["run"].get("chat", False) != new["run"].get("chat", False):
            raise ValueError(f"{label} compares different request APIs")
        switch_config = ("switch_model", "switch_model_digest")
        if any(old["run"].get(key) != new["run"].get(key) for key in switch_config):
            raise ValueError(f"{label} compares different model transitions")
        if old["workload"] != new["workload"] or any(old["run"][key] != new["run"][key] for key in model_config):
            raise ValueError(f"{label} differs in request content or run configuration")
        same = sum(a == b for a, b in zip(old["resume_outputs"], new["resume_outputs"]))
        print(f"{old_name} vs {new_name} exact resume text matches {same}/{len(old['resume_outputs'])}")


def main():
    parser = argparse.ArgumentParser(description="Check and summarize an Ollama persistence study.")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if len({path.stem for path in args.runs}) != len(args.runs):
        parser.error("run filenames must be unique")
    results = {path.stem: measure(path) for path in args.runs}
    print("| Arm | Restored tokens by session | Pre-unload evictions | Drain timed out | Saved MiB | Transition ms | First resume ms | Later resume median ms | Later prefill ms | Peak footprint MiB | Process reads MiB | Process writes MiB |")
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, result in results.items():
        restored = ", ".join(str(count) for count in result["restored_tokens"])
        print(
            f"| {label} | {restored} | {result['pre_unload_evictions']} | "
            f"{'yes' if result['drain_deadline_reached'] else 'no'} | {result['cache_mib']:.1f} | "
            f"{result['unload_ms']:.0f} | {result['first_resume_ttft_ms']:.0f} | "
            f"{result['later_resume_ttft_ms']:.0f} | {result['later_resume_prefill_ms']:.0f} | "
            f"{result['peak_sampled_footprint_mib']:.0f} | {result['process_reads_mib']:.1f} | "
            f"{result['process_writes_mib']:.1f} |"
        )
    if len(results) > 1:
        print()
        review_pairs(results)


if __name__ == "__main__":
    main()
