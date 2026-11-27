# Inkling-2-Mini on RTX 3090

OpenAI-compatible server for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on one or two RTX 3090s. It uses the official `vllm/vllm-openai:inkling-2-mini` image plus the Ampere overlays from [lulakien/inkling2-mini-3090-recipe](https://github.com/lulakien/inkling2-mini-3090-recipe) (`9f246b3a`). Nothing in the image is rebuilt. The first start downloads the checkpoint and compiles kernels. Later starts reuse `data/`.

## Requirements

- Linux, Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and a driver that supports CUDA 13
- One RTX 3090 (24 GB) for the single-GPU profiles, or two for the `2gpu-*` profiles
- About 20 GB for the checkpoint and about 36 GB for the image
- The published 128K and 262K profiles allocate the whole card. Those GPUs need to be headless

## Start

```bash
git clone https://github.com/bgeneto/inkling2-mini-3090.git
cd inkling2-mini-3090
docker compose up -d
docker compose logs -f
```

The API listens on `0.0.0.0:8001` (`http://<server>:8001/v1`). The model name defaults to `inkling-2-mini` (`SERVED_NAME` in `.env`). If `VLLM_API_KEY` is empty, the first boot writes a key to `data/state/api-key` and prints it in the log.

```bash
bash scripts/smoke.sh
```

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Authorization: Bearer $(cat data/state/api-key)" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
    "max_tokens": 256,
    "temperature": 0,
    "reasoning_effort": "low"
  }'
```

Reasoning comes back in `message.reasoning`. The answer is `message.content`. `reasoning_effort` is `none`, `low`, `medium`, or `high`. Tool calling and JSON-schema `response_format` use the image's Inkling parsers.

Stop with `docker compose down`. That leaves `data/` in place. `docker compose down -v` is not used; the bind mounts are not named volumes.

## Profiles

Set `PROFILE` in `.env` (see `.env.example`). `auto` uses the recipe's one-GPU FP8 memory settings (`launch/1gpu.sh` with `PROFILE=262k`) with a 204,800-token cap and the vision tower on. It runs on GPU 1 with two concurrent requests.

| Profile | GPUs | Context | KV | What it is |
|---|---|---|---|---|
| `1gpu-262k` | 1, headless | 204,800 | FP8 E4M3 | Default. Recipe 262K knobs, shorter cap, vision on |
| `1gpu-128k` | 1, headless | 131,072 | BF16 | Recipe `PROFILE=128k` |
| `2gpu-262k` | 2 | 262,144 | BF16 | Set `device_ids` in `docker-compose.yml` to `["0", "1"]` |
| `2gpu-512k` | 2 | 524,288 | BF16 | Same decode speed as 2-GPU 262K, longer prefill |
| `2gpu-1m` | 2 | 1,048,576 | FP8 | Long prefill is slow on Ampere |

These profiles use the recipe's memory settings, including `gpu-memory-utilization` 1.0 on one GPU. The card has to be free. A display or another process on it makes the server fail at startup. Vision is on by default (`MM=1`). The recipe only smoke-tested that tower on two GPUs; the shorter 204,800-token cap is what leaves room for it on one card.

Published single-stream decode on a headless 3090 at 280 W, from the recipe (temp 0, reasoning effort low, DSpark k=7):

| Profile | Code | Explanation | Story |
|---|---|---|---|
| 1 GPU, 128K BF16 | 242 tok/s | 130 | 97 |
| 1 GPU, 262K FP8 | 254 tok/s | 126 | 101 |
| 2 GPUs, 262K BF16 | 313 tok/s | 166 | 126 |

Code is faster because the drafter accepts more tokens. Prefill on those runs also used [gpu-unlock](https://github.com/Zagitta/gpu-unlock); decode is memory-bandwidth bound and does not. This repo does not install gpu-unlock. A power limit other than 280 W is logged and left alone.

## Configuration

`.env` is optional. Compose reads it for the variables below.

| Variable | Default | Effect |
|---|---|---|
| `PROFILE` | `auto` | Profile from the table |
| `SERVED_NAME` | `inkling-2-mini` | Name clients send as `model` |
| `GPU` | `1` | Host GPU index. `gpus: all` was ignoring the old env var and leaving the process on GPU 0 |
| `MAXSEQS` | `2` on one GPU | Concurrent requests. Two-GPU profiles default higher unless this is set |
| `MAXLEN` | `204800` on the default profile | Context cap in tokens. `262144` restores the recipe's full one-GPU cap |
| `MM` | `1` | Vision tower. `0` adds `--language-model-only` |
| `BIND_ADDRESS` | `0.0.0.0` | Interface the published port binds |
| `PORT` | `8001` | Host and container port |
| `VLLM_API_KEY` | generated | Bearer token. Empty keeps the key already in `data/state/api-key` |
| `HF_TOKEN` | empty | Hub token. The checkpoint is public; a token only raises the rate limit |
| `WARMUP` | `1` | `0` skips the post-boot kernel warm-up |

Any variable from the recipe launcher can be set in the `environment` block: `MAXLEN`, `MAXSEQS`, `GMU`, `KV_DTYPE`, `SPEC=0`, `W8=`, `EXTRA`. Do not lower `KV_MARGIN_MB` below 512 on the single-GPU profiles. The first long prefill runs out of memory.

Changing a patch means deleting `data/cache`. The Triton and inductor caches are tied to those files.

## Layout

`patches/` is the recipe's overlay set, including `patches/hostar` and `patches/diffs`. `config/pins.env` records the image digest, checkpoint revision, and recipe commit. `scripts/entrypoint.sh` downloads the checkpoint when `data/models` is empty. If `config.json` is present but is not Inkling-2-Mini, startup stops instead of serving that other model. It then copies the 27 overlay files onto the image's vLLM and Triton packages, links `/hostar`, and starts the server.

The image digest is `vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e` (vLLM `0.1.dev25855+g7cb5dae22`). The checkpoint revision is `ed40e7da625f594fc9c4990f5f66be24873c22d7`.

## License

Apache-2.0. See `NOTICE` for the recipe, vLLM, and Triton attribution.
