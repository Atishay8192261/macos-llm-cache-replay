# M5 results

24 GiB Apple M5, macOS 26.6.2, Qwen3.5 0.8B MLX. [Protocol and prior work](../STUDY.md) · [Machine-readable results](m5.json)

## Disk persistence

Ollama 0.40.22, clean cache directories, two counterbalanced pairs per context length. Compare disk cache disabled with a 2 GiB cap.

| Context | First text after reload, disabled → enabled | Later resume median, disabled → enabled | Checkpoints on disk |
| --- | --- | --- | ---: |
| Short | 2.31 s → 3.12–3.13 s | 1.04 s → 0.38 s | 433 MiB |
| Long | 4.75–4.85 s → 3.76–3.86 s | 3.65 s → 0.92–0.94 s | 413 MiB |

Persistence increased unload time by around four seconds. Short and long contexts differed in the first response, which includes starting a new runner. All twelve paired resumed texts matched exactly.

## Shutdown order

[Ollama #20809](https://github.com/ollama/ollama/pull/20809) prioritizes recently used checkpoints during unload. Stock is `587e5b47`; patch is `b1d33fdb`.

| Matched pair | Latest checkpoints restored, stock → patch | Unload, stock → patch |
| --- | ---: | ---: |
| Stock first | 7 of 9 → 9 of 9 | 4.20 s → 4.17 s |
| Patched first | 7 of 9 → 9 of 9 | 4.19 s → 4.26 s |

Both pairs reached the shutdown deadline without logged pre-unload snapshot evictions. For each of the two affected sessions, reuse increased from 6,274 to 6,534 tokens. A separate stock run had pre-unload evictions and is retained in the dataset outside the shutdown-only comparison. The smaller three-session runs generally fit within the deadline.

Eight of nine resumed texts matched in each matched nine-session pair. In an isolated replay of the differing session, stock and patch produced identical text when each restored the full checkpoint. Stock also produced different text when it recomputed that session. These results cover one hardware configuration, model, and edited-history workload.

The JSON records timings, restored token counts, sampled resource totals, and prompt and output digests. It omits local paths, process identifiers, and raw server logs.
