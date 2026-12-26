# Bugs

Bugs that took more than 15 minutes: symptom, cause, fix.

## vLLM fails at start-up: `nvcc fatal: Unknown option '--compress-mode=size'` (2026-12-24)

**Symptom:** `vllm serve` (0.35.0) loads the weights and then dies during the first profiling run with `RuntimeError: Ninja build failed` and `Engine core initialization failed`. The traceback runs through `flashinfer.sampling`.

**Cause:** FlashInfer JIT-compiles its top-k/top-p sampling kernel the first time it is used. With no `CUDA_HOME` set, it uses whichever `nvcc` is on `PATH`. Here that was `/usr/bin/nvcc` from Ubuntu's `nvidia-cuda-toolkit` package, CUDA 12.0, which doesn't know a flag FlashInfer passes. The vLLM environment ships a matching nvcc 13.2 (`nvidia-cuda-nvcc` wheel), but nothing pointed FlashInfer at it.

**Fix:** in the serving terminal, before `vllm serve`:
`set -x CUDA_HOME ~/venvs/vllm/lib/python3.12/site-packages/nvidia/cu13`
Fallback: `set -x VLLM_USE_FLASHINFER_SAMPLER 0`, so vLLM uses its PyTorch sampler and nothing is compiled.

## Changing the eval padding changed which events were tested (2026-12-25)

**Symptom:** with seed 0, the 3 s padding run scored 6/10 against 4/10 for 1 s padding, which looked like a real gain. But positives 7 and 9 turned out to be different events in the two runs, so they weren't comparable.

**Cause:** `choose_clips` drew positives and negatives from one random stream, alternating. Each negative retries until its window is free of events, and how many retries that takes depends on the window length. So the padding shifted every random draw that came after the first negative. A dry run printed only the first 6 clips, which happened to match.

**Fix:** draw all positives first from `Random(seed)`, then the negatives from a separate `Random(f"{seed}-negatives")`. I checked seeds 0–2: the positive events are now identical across paddings and the negatives stay event-free. After the fix, padding made no difference (4 → 4, 3 → 3).

