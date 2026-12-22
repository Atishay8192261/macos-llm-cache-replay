import argparse
import re
from pathlib import Path

from persistence import unload_workload
from summarize import INFERENCE_DONE, MIB


STOP = re.compile(r'msg="stopping mlx runner subprocess" pid=(\d+)')
STOPPED = 'msg="MLX runner stopped"'
CHECKPOINT = re.compile(r'msg="KV checkpoint (saved|abandoned|restored)" tokens=\d+ bytes=(\d+)')


def checkpoint_traffic(log, stopped_runners, first_resume, request_count):
    sizes = {"saved_before": [], "saved_during": [], "abandoned_during": [], "restored": []}
    phase = "before"
    request_index = 0
    with log.open() as stream:
        for line in stream:
            if phase == "before" and (stop := STOP.search(line)) and int(stop[1]) in stopped_runners:
                phase = "during"
            if phase == "during" and STOPPED in line:
                if request_index not in (first_resume - 1, first_resume):
                    raise ValueError(f"{log.name} places the selected shutdown outside the transition")
                phase = "after"
            if match := CHECKPOINT.search(line):
                event, size = match.groups()
                if event == "restored" and first_resume <= request_index < request_count:
                    sizes["restored"].append(int(size))
                elif event == "saved" and phase != "after":
                    sizes[f"saved_{phase}"].append(int(size))
                elif event == "abandoned" and phase == "during":
                    sizes["abandoned_during"].append(int(size))
            if INFERENCE_DONE.search(line):
                request_index += 1
    if phase != "after" or request_index != request_count:
        raise ValueError(f"{log.name} is missing the selected runner shutdown or request boundaries")
    return {key: {"files": len(values), "bytes": sum(values)} for key, values in sizes.items()}


def measure_traffic(path):
    _, events, unload_index = unload_workload(path)
    return checkpoint_traffic(
        path.with_suffix(".server.log"), set(events[unload_index]["stopped_runners"]), unload_index + 1, len(events),
    )


def main():
    parser = argparse.ArgumentParser(description="Account for checkpoint file sizes in Ollama replay traces.")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print("| Arm | Saved before unload | Saved during unload | Abandoned during unload | Restored at follow-up |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for path in args.runs:
        traffic = measure_traffic(path)
        cells = [f"{item['bytes'] / MIB:.1f} MiB ({item['files']})" for item in traffic.values()]
        print(f"| {path.stem} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
