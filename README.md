# lowcomm

## Motivation

Millions of GPUs sit fragmented and underused in personal machines,
universities, labs and clouds, while independent researchers can't afford
the clusters modern training needs. The long-term vision is to make the
internet itself a collaborative infrastructure for training AI: scattered,
heterogeneous machines that come and go, joined into one training run.

## What this project is

lowcomm is a GPU connector. It joins scattered, unreliable GPU machines
(behind NAT, different hardware, coming and going) into one pool you can
submit work to. Low-communication (DiLoCo-style) training is the main
workload being built on top of it.

**Status:** early development. This README lists only what exists and is
tested (on CPU, localhost):

Connector (`lowcomm.connector`):
- A coordinator that hands out tasks under leases. A lease stays alive only
  while its node names it in heartbeats. When a node dies or goes silent,
  its tasks are retried on another node, up to a configured attempt limit.
  Completing a task is idempotent, and stale results are rejected.
- Tasks are matched to nodes by workload kind and by numeric capability
  requirements (e.g. minimum VRAM). Capabilities are measured on the node.
- Owners can cancel tasks, and can give a task a maximum duration after
  which a hung attempt loses its lease even while its node heartbeats.
  `lowcomm infer` cancels a job's unfinished tasks when it fails, times out
  or is interrupted, or when submitting breaks partway.
- Finished tasks and their results are kept for a retention period (one
  hour by default), then forgotten, so memory doesn't grow without bound.
- An HTTP transport. Nodes only make outbound requests. Messages are framed
  as JSON metadata plus a raw payload with a SHA-256 checksum, never pickle.
  Every request needs a room key (see Rooms), unknown keys are rejected, and
  body sizes are limited. The client never follows redirects, so the key
  can't be forwarded elsewhere.
- Built-in TLS for a coordinator with a public IP (a VPS, or a router port
  forward). `--tls-self-signed` creates a certificate once and room codes
  carry its fingerprint. Nodes accept only that certificate, and check it
  before sending their key. `--tls-cert/--tls-key` take a real certificate.
- A node agent: heartbeats, and retries with backoff when the coordinator
  is unreachable, including when a proxy or tunnel answers with its own
  error page. It
  re-registers after a coordinator restart and reports workload crashes so
  the task is retried. It stops loudly on errors it can't recover from,
  instead of hanging.

Known limits:
- Tasks live in memory only, so a coordinator restart loses them; rooms
  and keys survive.
- Keys are sent as bearer tokens, so anyone on the path who can read the
  TLS-terminated traffic (e.g. a tunnel provider) can see them.
- The client refuses plain HTTP to anything but loopback. TLS comes from a
  tunnel or from the coordinator itself. See
  [docs/connecting.md](https://github.com/Omdeepb69/LowComm/blob/main/docs/connecting.md) for Tailscale, ngrok and VPS
  setups; only the VPS mode has run, on a LAN address.

Batch inference (`lowcomm.workloads`):
- Text generation with any Hugging Face causal LM, chunked into tasks
  across the pool, with results returned in prompt order. Models are cached
  on each node. Uses fp16 on GPU and fp32 on CPU. `trust_remote_code` is
  always off.
- Each result records the device, tokens generated, generation time and
  model-load time.

Rooms (`lowcomm.connector.rooms`):
- One coordinator hosts isolated **rooms**. Each room has an **owner key**
  (submits work, reads results, can also run nodes) and a **join key** (can
  only run nodes). Only SHA-256 hashes of keys are stored, in a rooms file
  readable only by its owner. Rooms survive a coordinator restart.
- A **room code** (`lowcomm1:...`) packs the coordinator URL and a key into
  one string.
- A web dashboard at `http://127.0.0.1:8471/` on the coordinator machine
  shows each room's nodes (GPUs, GPU memory, CPU, RAM, running tasks, last
  contact) and the pool's totals. It asks for the admin key. It is served
  only by the loopback admin server, and refuses requests whose Host header
  isn't loopback, so a website can't reach it through DNS rebinding.
  `lowcomm room list` prints the same per node.
- Rooms are created and closed through a separate admin server that only
  listens on loopback. Closing a room revokes its keys immediately, and its
  nodes exit with an error.

Command line (`lowcomm`):

```sh
export LOWCOMM_ADMIN_KEY=$(lowcomm key)
lowcomm coordinator                                   # rooms on :8470, admin on 127.0.0.1:8471
                                                      # (VPS: --host 0.0.0.0 --port 8443 --tls-self-signed)
lowcomm room create friends --public-url https://<your-tunnel-or-host>
                                                      # prints an OWNER code and a JOIN code
LOWCOMM_CODE=<join code>  lowcomm node                # on each machine; --device cuda:1, mps, cpu
LOWCOMM_CODE=<owner code> lowcomm infer --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --prompts prompts.txt --output out.jsonl
lowcomm room list / lowcomm room close <room-id>
```

Secrets (admin key, room codes) are read from environment variables or
files, never from command-line arguments.

Trust model. Use rooms with people you trust:
- A **join-key** holder sees every prompt in the room, can return wrong
  results, and can stall the room by taking tasks and dropping them.
- An **owner-key** holder can make every node download and run any Hugging
  Face model. Nodes load only safetensors weights (never pickle), never run
  code shipped in a model repo, refuse local paths unless allowed, and can
  restrict models with `--allow-model`.

Verified so far: Linux, CPU only, including a run with a real model
(SmolLM2-135M-Instruct) over loopback, over pinned TLS on a LAN address, and
over the internet through an ngrok tunnel (node and submitter on the same
laptop as the coordinator, so the traffic made a round trip through ngrok).
Windows and macOS (including Apple GPUs via `--device mps`) are supported in
code but have not run yet; CI is configured for all three operating systems
but has not run. GPU runs are untested.

Training workload (`lowcomm.training`):
- A small GPT (decoder-only transformer) in plain torch.
- A binary token-shard format (validated header, memory-mapped, no pickle)
  and deterministic, disjoint batch windows over a token range.
- Warmup + cosine learning-rate schedule.
- An AdamW inner trainer. Its fp16/CUDA path exists but has not been run
  on a GPU yet.

There is no distributed training yet.

## Install

```sh
pip install lowcomm                  # library and CLI
pip install "lowcomm[inference]"     # + transformers, for inference nodes
pip install "lowcomm[tls]"           # + cryptography, for --tls-self-signed
pip install --no-deps lowcomm        # Kaggle/Colab: keep their CUDA torch
```

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest            # on machines with ROS installed: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

## License

Apache-2.0
