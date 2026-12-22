# Checkpoint scheduling on Apple Silicon

## Why measure this

SiliconBench compares speed, memory, and output fidelity across Apple Silicon serving engines. This study holds the engine, hardware, and prompts constant and measures changes to one cache policy. [SiliconBench](https://arxiv.org/abs/2609.19169)

RadixAttention shows how an inference engine can reuse an exact token prefix across multi-turn requests. PagedAttention studies how KV state is stored and shared. They motivate tracing which prefix was restored and measuring the memory required to keep it. [SGLang](https://arxiv.org/abs/2312.07104) · [PagedAttention](https://arxiv.org/abs/2309.06180)

CacheGen compares fetching saved state with recomputing the context. The local version of that question is whether checkpoint reads and writes pay for themselves when someone returns to a model after unload. [CacheGen](https://arxiv.org/abs/2310.07240)

## Protocol

- Run pairs in ABBA order on one host with the same model digest, three conversations, deterministic generation, one active request, and an 8,192-token context. The second turn uses a fixed synthetic assistant response, so this workload includes a branch from the actual first reply.
- Give each run a fresh model process and empty, private checkpoint directory. Force a normal unload between the seed and resume requests, confirm the old runner exited, and verify disk restore events rather than inferring them from latency. For the persistence control, compare 0 MiB with 2,048 MiB. For a code comparison, use 2,048 MiB in both arms. [Ollama cache controls](https://docs.ollama.com/faq#how-do-i-control-the-mlx-conversation-cache)
- Record streamed first-text latency, prefill time, restored tokens, and output digests. Sample per-process physical footprint and disk I/O about four times per second. Keep system swapouts separate. The process I/O numbers describe what the OS attributes to observed processes and can miss writes made between the final sample and exit. [Apple process footprint guidance](https://developer.apple.com/videos/play/wwdc2022/10106/)
- Compare exact prompts and outputs and check the shutdown deadline. The single-host runs measure this workload and model. They do not establish effects for all models, workload schedules, SSDs, or cache budgets.

The initial pilot left the checkpoint directory at its default. Its ordering results are exploratory because persistent history could have carried across runs. The paired studies use separate directories.

## Run the stock and patched builds

```sh
python3 run_pairs.py /path/to/new-results \
  --models /path/to/local-models --model qwen3.5:0.8b-mlx \
  --stock /path/to/ollama-stock --patched /path/to/ollama-patched
```

Native MLX libraries must be available next to each Ollama executable. The runner builds the macOS sampler with the SDK and stores request records, process samples, and runner logs per arm.
