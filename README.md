# macOS LLM Cache Replay

Replay growing conversations on a Mac. Serial finishes each conversation before switching. Interleaved switches after every turn. The default workload uses fixed prompts so the two schedules can be compared exactly.

The [checkpoint study](STUDY.md) adds a controlled unload, verifies disk restores, and compares two Ollama builds. It covers edits to earlier prompts and new chat turns that carry forward actual model replies. [M5 results](results/README.md) · [Ollama PR #20809](https://github.com/ollama/ollama/pull/20809)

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

Add `--chat` to send a new follow-up using the assistant replies from earlier turns. Use `--unload-before-repeat` to unload the model before that follow-up, or `--switch-model llama3.2:3b` to preload another local model. The paired runner checks that both builds receive identical message histories and use the same alternate model.

Add `--resume-after-turn 1` in chat mode to follow up from the first turn after seeding a longer history. Run `python3 checkpoint_io.py run.jsonl` on a traced replay to see checkpoint file sizes before and during unload and at follow-up. It uses the replay's matching server log.

## Interpret the output

- **Warm** covers turns after the first turn of each session. The report excludes the final repeats or chat follow-ups from warm medians.
- **Cached tokens** come from the first cache lookup logged for each API request. Extra lookups count additional events within those requests.
- **Sampled RSS** sums resident memory for the server and its descendants after each reply. Ollama's model-size estimate is recorded separately.
- **Disk writes and swapouts** are whole-system deltas. Use repeated, counterbalanced runs to distinguish workload effects from background activity.
