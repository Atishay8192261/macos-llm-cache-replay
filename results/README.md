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

## Continuing an actual chat

Each of nine conversations uses two generated assistant replies, then sends a new follow-up after unload. Both builds received identical message histories in every pair. [Chat data](m5-chat.json)

| Prefix words | Run order | Longest prefix restored, stock → patch | Unload deadline, stock / patch | Seed leaf evictions, stock / patch |
| ---: | --- | ---: | --- | ---: |
| 5,000 | Stock first | 8 of 9 → 9 of 9 | yes / yes | 0 / 0 |
| 5,000 | Patch first | 9 of 9 → 9 of 9 | no / no | 0 / 0 |
| 6,000 | Stock first | 8 of 9 → 9 of 9 | yes / yes | 2 / 0 |
| 6,000 | Patch first | 7 of 9 → 9 of 9 | yes / yes | 0 / 0 |

In the two deadline-bound pairs with zero seed evictions, affected sessions recovered 282 more tokens and unload took about 4.2 seconds in both arms. The pair that finished within the deadline restored the longest observed prefix for all nine sessions on both builds. The early evictions in the 6,000-word stock-first pair prevent isolating the shutdown policy in that pair.

Across all four pairs, 35 of 36 paired follow-up replies matched exactly. The lone mismatch occurred in a session that restored 6,289 tokens on stock and 6,571 on the patch. In isolation, both builds gave the same reply with the 6,571-token restore. Stock gave a different reply with persistence disabled. Median first-text latency for later follow-ups moved in both directions across pairs.

## Switching to another model and back

After seeding Qwen chats, the benchmark preloads Llama 3.2 3B, then returns to Qwen with the next chat request. The server allows one loaded model, and each run verifies that both outgoing runners exited. Both Ollama builds use the same native Llama runner. [Switch data](m5-switch.json)

In two nine-chat comparisons, stock and patch each restored 6,571 tokens in every chat. All four arms finished their checkpoint drain within the deadline, and all 18 paired replies matched. Leaf evictions during seeding ranged from 6 to 14 per arm. These runs measured the model switch in a workload where both builds had time to save the latest prefixes.

In two separate three-chat pairs on stock, a 2 GiB cache took **1.52–1.72 s** longer to switch to Llama than a disabled cache. The first Qwen follow-up arrived in **1.28–1.29 s**, down from **2.35–2.36 s** with persistence disabled. All six paired replies matched.

| Chats revisited | With disk persistence |
| ---: | ---: |
| One | 0.46–0.64 s longer |
| Two | 0.72–0.89 s shorter |
| Three | 2.06–2.32 s shorter |

The table adds the initial switch to Llama and the first-text waits for successive Qwen follow-ups. It measures time spent waiting for those steps on this host, excluding time spent using Llama and generating the rest of each reply.

## Returning to an earlier turn

The three-chat runs with a 2 GiB cache saved 12 checkpoint files totaling 1,152.6 MiB during the switch away from Qwen. The follow-up determines which files are useful. [Checkpoint file sizes and paired request digests](m5-checkpoint-io.json)

| Follow-up history | Tokens restored per chat | Files restored | File sizes restored |
| --- | ---: | ---: | ---: |
| Both original turns | 6,571 | 3 | 292.3 MiB |
| First turn only | 6,289 | 3 | 281.8 MiB |

The seed prompts and replies were identical across the latest-turn and earlier-turn workloads. The earlier-turn pair used the same builds and cache settings as a latest-turn pair. With persistence disabled, the earlier-turn arm restored zero tokens. All three paired earlier-turn replies matched exactly.

Ollama writes checkpoints for different positions in the history. Returning to the first turn used an older checkpoint even though a longer one was available. The measured file sizes come from the checkpoint log. Actual SSD traffic may differ because macOS can cache file contents.
