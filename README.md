# macOS LLM Cache Replay

Replay the same growing conversations in two orders on a Mac. Serial finishes each conversation before switching. Interleaved switches after every turn. Both use the same prompt text, model, and generation settings.

The [checkpoint study](STUDY.md) adds a controlled unload, verifies disk restores, and compares two Ollama builds. In two matched runs on a 24 GiB M5, the patch restored the latest checkpoint for 9 of 9 sessions. Stock restored 7 of 9 under the same shutdown deadline. [Results](results/README.md) · [Ollama PR #20809](https://github.com/ollama/ollama/pull/20809)

## Run

Use macOS, Python 3.11 or newer, and an existing Ollama model store containing the test model. The paired study also uses the macOS SDK through `xcrun clang`.

```sh
python3 replay.py serial.jsonl --models /path/to/local-models \
  --model qwen3.5:0.8b-mlx --schedule serial
python3 replay.py interleaved.jsonl --models /path/to/local-models \
  --model qwen3.5:0.8b-mlx --schedule interleaved
python3 summarize.py serial.jsonl interleaved.jsonl
```

The runner clones the input model store, starts its own loopback Ollama server with an empty checkpoint directory, and cleans up its temporary store after each run. It writes a JSON record for every request and keeps the server log beside the results. Ollama reports prompt and generation timings in nanoseconds. [Ollama Generate API](https://docs.ollama.com/api/generate)

## Interpret the output

- **Warm** covers turns after the first turn of each session. The report excludes the final repeat requests from warm medians.
- **Cached tokens** come from the first cache lookup logged for each API request. Extra lookups count additional events within those requests.
- **Sampled RSS** sums resident memory for the server and its descendants after each reply. Ollama's model-size estimate is recorded separately.
- **Disk writes and swapouts** are whole-system deltas. Use repeated, counterbalanced runs to distinguish workload effects from background activity.
