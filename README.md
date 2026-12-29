<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/logo.svg" alt="lowcomm" height="88">
  </picture>
</h1>

**Join scattered GPUs into one pool and run work on it.** Your laptop, a
friend's gaming PC, a lab desktop behind a firewall, a Kaggle or Colab
notebook: each one runs `lowcomm node`, and you send work to all of them at
once from anywhere.

[![PyPI](https://img.shields.io/pypi/v/lowcomm)](https://pypi.org/project/lowcomm/)
[![Python](https://img.shields.io/pypi/pyversions/lowcomm)](https://pypi.org/project/lowcomm/)
[![License](https://img.shields.io/pypi/l/lowcomm)](LICENSE)

![The lowcomm dashboard: one row per node, with every task attempt of the last 15 minutes drawn as a bar on a shared clock](https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/dashboard-light.png)

<sub>The dashboard, showing demo data: every task attempt of the last 15
minutes, one row per node. Red bars failed and were retried. The hatched bar is
a node that went silent, so its task moved to another one.</sub>

---

## Contents

- [Why](#why)
- [What works today](#what-works-today)
- [How it works](#how-it-works)
- [Install](#install)
- [Tutorial 1: a pool on one machine](#tutorial-1-a-pool-on-one-machine)
- [Tutorial 2: run your own Python function on the pool](#tutorial-2-run-your-own-python-function-on-the-pool)
- [Tutorial 3: add Kaggle and Colab GPUs through ngrok](#tutorial-3-add-kaggle-and-colab-gpus-through-ngrok)
- [Tutorial 4: friends' machines with Tailscale](#tutorial-4-friends-machines-with-tailscale)
- [Tutorial 5: a coordinator on a VPS with pinned TLS](#tutorial-5-a-coordinator-on-a-vps-with-pinned-tls)
- [The dashboard](#the-dashboard)
- [Command reference](#command-reference)
- [Security and trust](#security-and-trust)
- [Troubleshooting](#troubleshooting)
- [Status and limits](#status-and-limits)
- [Development](#development)

---

## Why

Millions of GPUs sit idle in personal machines, universities and free
notebook tiers, while independent researchers can't afford a cluster. The
machines are there; what's missing is a simple, safe way to join them.

Joining them is hard because they are all different:

- **Behind NAT.** Notebooks and home machines can't accept incoming
  connections.
- **Unreliable.** Notebooks get recycled, laptops close, Wi-Fi drops.
- **Mixed hardware.** A T4 with 16 GB, a laptop with 4 GB, a CPU-only box.

lowcomm's answer is a **GPU connector**:
- One small coordinator holds the work.
- Every machine only ever makes outbound requests to it.
- Work is handed out under leases that expire, so a machine that disappears
  only delays its task. The task is retried on another machine.

Batch inference is the first workload. Low-communication (DiLoCo-style)
distributed training is being built on top of the same connector.

---

## What works today

Only features that exist and are tested are listed here. Where something has
been verified matters, so see [Status and limits](#status-and-limits).

| | |
|---|---|
| **Pool** | A coordinator hands tasks to nodes under expiring leases. If a node dies or goes silent, its task is retried on another node, up to an attempt limit. |
| **Rooms** | One coordinator hosts isolated rooms. Each room has an **owner code**, which submits work and reads results, and a **join code**, which can only run tasks. |
| **Matching** | Tasks name a workload kind and minimum capabilities (for example `gpu_vram_bytes=15e9`). Nodes measure their own hardware. |
| **Batch inference** | `lowcomm infer` runs any Hugging Face causal LM over a file of prompts across the pool and returns results in order. |
| **Your own code** | Any Python function `bytes -> bytes` can be a workload. See Tutorial 2. |
| **Reachability** | Works through ngrok, Tailscale Funnel, or a public IP with built-in TLS pinned through the room code. |
| **Dashboard** | Which node ran what, when, and what went wrong, at `http://127.0.0.1:8471/` on the coordinator machine. |
| **Control** | Cancel tasks, set per-task time limits, and finished results are cleaned up automatically. |
| **Safety** | No pickle anywhere on the network. Keys are stored only as hashes, admin is loopback only, and nodes load safetensors weights only. |

---

## How it works

![Architecture: nodes on Kaggle, Colab, friends' laptops and lab desktops make outbound HTTPS requests through a tunnel to one coordinator on your laptop](https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/architecture.svg)

**The coordinator** runs on one machine you control, usually your laptop. It
serves two ports:

| Port | Who talks to it | Exposed? |
|---|---|---|
| `8470` rooms | nodes and submitters, with a room code | yes, through a tunnel or a public address |
| `8471` admin | you: create rooms, view the dashboard | **never**, loopback only |

**A node** is one process per device (one per GPU). It does five things in a
loop:
1. registers its capabilities (GPU count, VRAM, compute capability, CPU
   cores, RAM);
2. asks for a task it can run;
3. runs it while heartbeating;
4. sends the result back;
5. repeats.

It never listens on a port.

**A room code** is one string, `lowcomm1:...`, holding the coordinator URL,
a key, and (for self-signed TLS) the certificate's fingerprint. Hand someone
a join code and they can add machines. Keep the owner code for yourself.

### Leases: how a vanishing node doesn't lose work

Every task a node takes comes with a **lease**:
- The lease has a time to live (30 s by default) and stays alive only while
  the node's heartbeats name it.
- If the heartbeats stop (the notebook was recycled, the laptop closed), the
  lease expires and the task goes back in the queue for another node.
- A result sent on an expired lease is rejected, so a slow node that comes
  back can't overwrite a newer result.
- Completing a task twice is harmless.

```mermaid
sequenceDiagram
    participant N1 as Node A (Colab)
    participant C as Coordinator
    participant N2 as Node B (Kaggle)
    N1->>C: acquire()
    C-->>N1: task 7, lease L1 (30 s)
    loop every 10 s
        N1->>C: heartbeat [L1]
    end
    Note over N1: notebook recycled
    Note over C: 30 s without a heartbeat naming L1<br/>lease expired, task 7 is pending again
    N2->>C: acquire()
    C-->>N2: task 7, lease L2
    N2->>C: complete(L2, result)
    C-->>N2: ok
```

A task is retried up to `--max-attempts` times (3 by default) and then marked
failed with the reason. The submitter can also give each attempt a maximum
duration (`--task-timeout`): an attempt that hangs while its node keeps
heartbeating is taken back too.

### The journal: how a coordinator crash doesn't lose work

Every change (a task submitted, a lease granted, a result accepted) is written
to a journal file and flushed to the disk *before* the coordinator answers. A
restarted coordinator replays the file and carries on:
- Finished results, queued tasks, the queue order and attempt counts are all kept.
- A node that was busy during the crash keeps its lease and finishes its task.
- Requests that arrive together share one disk flush.
- A half-written record at the end of the file is dropped: nobody was told it
  succeeded. Damage anywhere else stops the coordinator from starting, instead
  of silently losing work.
- If the disk fails or fills up, the coordinator exits with code 1.

There is one file per room, in `~/.lowcomm/journal` (next to the rooms file),
readable only by you. It holds your prompts and results **unencrypted** until
they expire (`--retain-finished`) and the file is next compacted. Closing a
room deletes its file. `--no-journal` keeps everything in memory instead.

See it survive being killed: `python examples/crash_demo.py`

### The wire format

Every request and response is one frame:

```
"LCW" | version (1 byte) | metadata length (4 bytes) | SHA-256 of payload (32 bytes) | JSON metadata | payload bytes
```

Metadata is JSON, and payloads are raw bytes checked against their hash.
Nothing received from the network is ever unpickled. Bodies have a size
limit (`--max-body-mib`).

---

## Install

```sh
pip install lowcomm                  # library and CLI
pip install "lowcomm[inference]"     # + transformers, for inference nodes
pip install "lowcomm[tls]"           # + cryptography, for --tls-self-signed
pip install --no-deps lowcomm        # Kaggle/Colab: keeps their CUDA torch
```

Python 3.11 or newer. lowcomm depends on PyTorch; for a CPU-only
coordinator, install the CPU build first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

---

## Tutorial 1: a pool on one machine

Everything runs on your laptop, so nothing needs to be reachable yet. Open
three terminals.

**Terminal 1: the coordinator.**

```sh
export LOWCOMM_ADMIN_KEY=$(lowcomm key)        # save this; room commands need it
lowcomm coordinator
```

```
INFO lowcomm: rooms served on http://127.0.0.1:8470; admin on http://127.0.0.1:8471 (loopback only)
INFO lowcomm: dashboard: http://127.0.0.1:8471/ (asks for the admin key)
INFO lowcomm: 0 room(s) loaded from /home/you/.lowcomm/rooms.json
```

**Terminal 2: create a room.** Run this with the same `LOWCOMM_ADMIN_KEY`.

```sh
lowcomm room create friends --public-url http://127.0.0.1:8470
```

```
room 'friends' created (id c10036887ce286de55b438f53716f9ef)

OWNER code (keep private; submits work and reads results):
  lowcomm1:eyJ1cmwiOi...

JOIN code (give to people adding machines; can only run tasks):
  lowcomm1:eyJ1cmwiOi...

Use a code via the LOWCOMM_CODE environment variable or --code-file.
```

Save the two codes in files, for example `owner.code` and `join.code`.
Codes are secrets: lowcomm reads them from an environment variable or a file,
never from a command-line argument, which other users of the machine could
see.

**Still in terminal 2: start a node** with the join code.

```sh
pip install "lowcomm[inference]"
LOWCOMM_CODE=$(cat join.code) lowcomm node          # --device cuda:1, mps or cpu
```

```
INFO lowcomm: node on cpu (torch.float32), workloads ['infer'], capabilities {'cpu_count': 8.0, 'ram_bytes': 7948640256.0, 'gpu_count': 0.0}
INFO lowcomm.connector.agent: registered as node 3ba11e833fb4797237580c8c30e3b6b2
```

**Terminal 3: run a job** with the owner code.

```sh
cat > prompts.txt <<'EOF'
The capital of France is
Water boils at a temperature of
The largest planet in our solar system is
A haiku about GPUs:
EOF

LOWCOMM_CODE=$(cat owner.code) lowcomm infer \
    --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --prompts prompts.txt --output out.jsonl --max-new-tokens 12
```

The prompts are split into tasks (`--chunk-size`, 8 prompts each by
default). Any node in the room can pick them up. When all are done,
`out.jsonl` holds one line per prompt, in order. This output is from a CPU
run:

```json
{"prompt": "The capital of France is", "completion": " Paris. Paris is the largest city in France and the capital", "device": "cpu", "dtype": "float32"}
{"prompt": "Water boils at a temperature of", "completion": " 100°C.\n\nThe boiling point", "device": "cpu", "dtype": "float32"}
```

`infer` also logs how many tokens were generated, the wall time, and which
devices did the work.

Open **http://127.0.0.1:8471/**, paste the admin key, and you'll see the
node on the dashboard. Start a second node in another terminal, or on
another GPU with `--device cuda:1`, and the next job is shared between them.

Useful `infer` options:
- `--require gpu_vram_bytes=15e9`: only nodes with at least 15 GB of VRAM;
- `--task-timeout 600`: retry an attempt elsewhere after 10 minutes;
- `--timeout 3600`: give up on the whole job;
- `--temperature 0.7 --seed 1`: sampling (0, the default, is greedy).

If `infer` fails, times out or is interrupted with Ctrl-C, it cancels the
job's unfinished tasks so they stop using other people's GPUs.

---

## Tutorial 2: run your own Python function on the pool

Inference is one workload. Any function that takes bytes and returns bytes
can be one. Here the pool counts primes below 1,000,000 in 10 slices.

**`worker.py`** runs on every machine that joins (join code):

```python
import json
import os
import threading

from lowcomm.connector.agent import AgentConfig, NodeAgent
from lowcomm.connector.http import HttpCoordinatorClient
from lowcomm.connector.rooms import RoomCode

code = RoomCode.decode(os.environ["LOWCOMM_CODE"])  # the JOIN code
api = HttpCoordinatorClient(code.url, key=code.key, pin=code.pin,
                            timeout=30, max_body_bytes=64 << 20)


def count_primes(payload: bytes) -> bytes:
    lo, hi = json.loads(payload)
    n = sum(all(k % d for d in range(2, int(k**0.5) + 1)) for k in range(max(lo, 2), hi))
    return json.dumps(n).encode()


NodeAgent(api, {"primes": count_primes}, {"cpu_count": float(os.cpu_count() or 1)},
          AgentConfig(), threading.Event()).run()
```

**`submit.py`** runs wherever you are (owner code):

```python
import json
import os
import threading

from lowcomm.connector.batch import gather, submit_all
from lowcomm.connector.http import HttpCoordinatorClient
from lowcomm.connector.rooms import RoomCode

code = RoomCode.decode(os.environ["LOWCOMM_CODE"])  # the OWNER code
api = HttpCoordinatorClient(code.url, key=code.key, pin=code.pin,
                            timeout=30, max_body_bytes=64 << 20)

ranges = [(i, i + 100_000) for i in range(0, 1_000_000, 100_000)]
ids = submit_all(api, "primes", (json.dumps(r).encode() for r in ranges), {})
counts = [json.loads(r) for r in gather(api, ids, poll_interval=0.5, timeout=600,
                                        stop=threading.Event())]
print(f"{sum(counts)} primes below 1,000,000 ({len(ids)} tasks)")
```

```sh
LOWCOMM_CODE=$(cat join.code)  python worker.py &      # as many as you like
LOWCOMM_CODE=$(cat join.code)  python worker.py &
LOWCOMM_CODE=$(cat owner.code) python submit.py
```

```
78498 primes below 1,000,000 (10 tasks)
```

How the pieces fit:
- **Workload names** are the keys of the handler dict (`"primes"`). A task
  only goes to a node that registered that name.
- **Capabilities** are any numbers you choose. The submitter's requirements
  dict (`{}` here) sets minimums, for example `{"cpu_count": 4}`.
- **If your handler raises**, the task fails on that attempt and is retried
  on another node.
- **Stopping a worker**: call `.set()` on the `threading.Event` and the node
  finishes cleanly.
- **Payloads** are plain bytes. Use JSON, numpy's `tobytes()`, safetensors,
  or anything else that isn't pickle.
- **Without a network**: `lowcomm.connector.coordinator.Coordinator` has the
  same methods as `HttpCoordinatorClient`, so the same code runs in one
  process for tests.

---

## Tutorial 3: add Kaggle and Colab GPUs through ngrok

Notebooks can't accept connections, but they can make outbound HTTPS
requests. ngrok gives your laptop's room port a public HTTPS address.

**On your laptop:**

```sh
lowcomm coordinator                              # terminal 1
ngrok config add-authtoken <your-ngrok-token>    # once
ngrok http 8470                                  # terminal 2: note the https:// forwarding URL
lowcomm room create kaggle-colab --public-url https://<your-subdomain>.ngrok-free.dev
```

Start ngrok **after** the coordinator is running. Before handing out codes,
check that the URL answers as lowcomm:

```sh
curl -s -X POST https://<your-subdomain>.ngrok-free.dev/rpc/x | head -c 3   # prints LCW
```

If it prints anything else, another program is answering on that port.

**In the notebook** (Kaggle: turn on Internet in the settings). Store the
**join** code as a secret named `LOWCOMM_CODE`, never in a cell: on Kaggle
under Add-ons → Secrets, on Colab under the key icon. Then:

```python
!pip install --no-deps lowcomm      # --no-deps keeps the notebook's CUDA torch

import os, subprocess, sys
import torch

from kaggle_secrets import UserSecretsClient                    # Kaggle
os.environ["LOWCOMM_CODE"] = UserSecretsClient().get_secret("LOWCOMM_CODE")
# Colab instead:
#   from google.colab import userdata
#   os.environ["LOWCOMM_CODE"] = userdata.get("LOWCOMM_CODE")

# One node per GPU (Kaggle gives 2 x T4).
for gpu in range(torch.cuda.device_count()):
    subprocess.Popen(
        [sys.executable, "-m", "lowcomm.cli", "node",
         "--device", f"cuda:{gpu}", "--poll-interval", "3"],
        stdout=open(f"node{gpu}.log", "w"), stderr=subprocess.STDOUT,
    )
```

Check `node0.log` for `registered as node ...`, and watch the nodes appear
on your dashboard. Then submit from your laptop:

```sh
LOWCOMM_CODE=$(cat owner.code) lowcomm infer --model Qwen/Qwen2.5-0.5B-Instruct \
    --prompts prompts.txt --output out.jsonl --require gpu_count=1
```

T4s have no bf16, so nodes use fp16 on CUDA by default.

**What to know about ngrok:**
- ngrok ends TLS on its own servers, so **ngrok can read room keys and
  payloads**. Use a VPS (Tutorial 5) if that matters to you.
- On the free plan, from one home connection in India (measured 2026-12-01):
  - about 3% of requests were dropped at one request per second, and 3 to
    10% at faster rates;
  - bursts of about 100 requests a minute were sometimes followed by a short
    blackout.

  lowcomm retries through drops, so jobs still finish, just slower. That's
  why the notebook nodes above use `--poll-interval 3`.
- If the ngrok URL changes, old codes still work with
  `--url https://<new-url>` on `lowcomm node` and `lowcomm infer`.

**Check the platform's rules first.** Colab's FAQ lists "running distributed
computing workers" as not allowed on the free tier; paid compute units lift
that. Read Kaggle's terms for your use.

---

## Tutorial 4: friends' machines with Tailscale

[Tailscale Funnel](https://tailscale.com/kb/1223/funnel) gives your laptop a
public HTTPS address too. Unlike ngrok, TLS ends on your own machine, so the
relay can't read keys or payloads.

```sh
lowcomm coordinator
sudo tailscale up                       # once, to log in
tailscale funnel --bg 8470              # prints https://<machine>.<tailnet>.ts.net
lowcomm room create friends --public-url https://<machine>.<tailnet>.ts.net
```

The first time, Tailscale asks you to enable HTTPS certificates and Funnel
for your tailnet in its admin console. `tailscale funnel --bg off` stops
exposing the port.

If every machine is in your tailnet (friends you've invited, not notebooks),
use `tailscale serve --bg 8470` instead. You get the same URL, reachable only
inside the tailnet.

Your friends then run:

```sh
pip install "lowcomm[inference]"
LOWCOMM_CODE=$(cat join.code) lowcomm node               # NVIDIA: picks cuda
LOWCOMM_CODE=$(cat join.code) lowcomm node --device mps  # Apple silicon
```

---

## Tutorial 5: a coordinator on a VPS with pinned TLS

With a public IP you need no tunnel and no one in the middle. The
coordinator needs no GPU.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "lowcomm[tls]"

export LOWCOMM_ADMIN_KEY=$(lowcomm key)
lowcomm coordinator --host 0.0.0.0 --port 8443 --tls-self-signed
lowcomm room create pool --public-url https://<public-ip>:8443
```

```
room 'pool' created (id ...)

codes pin the coordinator's self-signed certificate (<first 16 hex digits of its fingerprint>...)
```

How the pinning works:
- `--tls-self-signed` creates a certificate once, in `~/.lowcomm/tls`, and
  reuses it after restarts.
- Room codes carry the certificate's SHA-256 fingerprint.
- Nodes check that fingerprint before sending their key, and accept no other
  certificate. No domain or certificate authority is involved, and nodes
  need only the standard library.
- A node that meets a different certificate stops with exit code 2.
- Deleting `~/.lowcomm/tls` invalidates every code.

Setup notes:
- **Firewall:** open TCP 8443 in the VPS firewall and the provider's
  security group. Never open 8471.
- **A real certificate:** with a domain and a Let's Encrypt certificate, use
  `--tls-cert fullchain.pem --tls-key privkey.pem`. Codes then carry no pin.
- **Keep it running** with `tmux` or a systemd service.
- **The dashboard from your laptop:** run
  `ssh -L 8471:127.0.0.1:8471 user@<public-ip>`, then open
  `http://127.0.0.1:8471/`.

**Home router instead of a VPS:** the same steps work on your laptop if you
forward TCP 8443 on the router to it. This needs a real public IPv4: the WAN
address on the router's status page must match what https://ifconfig.me
shows. If they differ, your ISP uses carrier-grade NAT, and you need a tunnel
or a VPS.

---

## The dashboard

Open `http://127.0.0.1:8471/` on the coordinator machine and enter the admin
key. It refreshes every 2 seconds.

<table>
<tr>
<td><img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/dashboard-dark.png" alt="A failed task opened on the dashboard in dark mode: its error, limits and all three attempts" width="560"></td>
<td><img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/dashboard-phone.png" alt="The dashboard on a phone" width="200"></td>
</tr>
</table>

<sub>Demo data. It follows your system's light or dark setting and works on a
phone.</sub>

How to read it:
- **The headline** says how many nodes are working and how many tasks wait.
  Next to it are the things that need you: nodes that stopped answering, tasks
  no connected node can run, and tasks that failed.
- **Nodes:** one row per node, one bar per attempt, over the last 5 minutes,
  15 minutes or hour.
  - Teal finished, blue is running, red failed or ran over its time limit.
  - Hatched amber is a node that went silent. Its task goes to another node
    when the lease ends. The countdown on the right shows how long that is.
  - Nodes that left stay listed while their attempts are in view.
- **Tasks:** running first, then waiting, then finished. Filter by state, or
  search by id, node, room or error. Open a task (or click its bar) for the
  full error, its limits and sizes, and every attempt.
- **How much it keeps:** up to 300 waiting tasks, 300 finished tasks and 300
  ended attempts per room. After a coordinator restart, times from before it
  are shown as unknown.
- **Connection lost:** a banner appears and the last known state stays on
  screen until the coordinator answers again.

The same information is in the terminal:

```sh
lowcomm room list
```

```
80086a0a790af61cb230b561e1a4e9c0  demo                 nodes=2 pending=0 leased=0 done=10 failed=0
    node b16a490a  CPU only         8 cores  idle       seen 1s ago
    node a6841bd2  CPU only         8 cores  idle       seen 0s ago
```

The dashboard is served only on the loopback admin port. It refuses requests
whose `Host` header isn't a loopback name, so a web page can't reach it
through DNS rebinding. Node-supplied text is always shown as text, never as
HTML. The key is kept for the browser tab only.

---

## Command reference

```sh
lowcomm key                                    # print a fresh random admin key
lowcomm coordinator [--host H] [--port 8470] [--admin-port 8471]
                    [--lease-ttl 30] [--max-attempts 3] [--retain-finished 3600]
                    [--journal-dir DIR | --no-journal]
                    [--tls-self-signed | --tls-cert C --tls-key K]
lowcomm room create NAME --public-url URL      # prints owner and join codes
lowcomm room list                              # rooms, nodes, task counts
lowcomm room close ROOM_ID                     # revokes the codes now; nodes exit
lowcomm node  [--device auto|cpu|cuda:N|mps] [--allow-model ID ...]
              [--poll-interval S] [--code-file F] [--url URL]
lowcomm infer --model ID --prompts FILE [--output out.jsonl] [--chunk-size 8]
              [--max-new-tokens 64] [--temperature 0] [--seed 0]
              [--require NAME=MIN ...] [--task-timeout S] [--timeout S]
```

`lowcomm <command> --help` lists every option.

**Where secrets come from:**

| | |
|---|---|
| Admin key | the `LOWCOMM_ADMIN_KEY` environment variable |
| Room code | `LOWCOMM_CODE`, or a file given with `--code-file` |

**What the coordinator keeps on disk:**

| | |
|---|---|
| `~/.lowcomm/rooms.json` | rooms and the hashes of their keys, readable only by you |
| `~/.lowcomm/tls/` | the self-signed certificate |

---

## Security and trust

What lowcomm does:
- **Fails closed.** Every request needs a room key, and unknown keys are
  rejected. A join key can't submit work or read results.
- **Stores no plain keys.** Only SHA-256 hashes of keys are saved. Closing a
  room revokes its keys immediately.
- **Keeps admin local.** The admin server only listens on loopback.
- **Protects the key in transit.** The client refuses plain HTTP to anything
  but loopback, and never follows redirects, so a key can't be forwarded to
  another host.
- **Never unpickles network data.**
- **Restricts what nodes load.** Models load from safetensors only, with
  `trust_remote_code` always off. Local model paths are refused, and
  `--allow-model` restricts a node to the models you list.

What it can't protect you from, so **use rooms with people you trust**:
- **A join-code holder** sees every prompt in the room, can return wrong
  results, and can slow the room down by taking tasks and dropping them.
- **An owner-code holder** can make every node download and run any Hugging
  Face model, within the limits above.
- **Your tunnel provider:** behind ngrok, ngrok can read keys and payloads.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `coordinator unreachable (...); retrying` on a node | Normal during network drops: the node backs off and retries. If it never recovers, check the tunnel is up and the URL in the code is right (`--url` overrides it). |
| `Address already in use` when starting the coordinator | Another program has 8470/8471. Use `--port` and `--admin-port`, and create rooms with `--admin-port` too. |
| `curl` on the public URL doesn't print `LCW` | The tunnel points at the wrong port or program. Start the tunnel after the coordinator, forwarding to its room port. |
| Node exits with code 2 and a certificate pin error | The coordinator's certificate changed, or something is intercepting. Create new codes if you regenerated the certificate. |
| `That key was rejected` on the dashboard | `LOWCOMM_ADMIN_KEY` differs from the one the coordinator was started with. |
| Tasks stay `pending` | No node in that room has the workload or meets `--require`. Check `lowcomm room list`. |
| Kaggle/Colab replaced its CUDA torch | Install with `pip install --no-deps lowcomm`. |

---

## Status and limits

lowcomm is early. Tested so far:

| Setup | Status |
|---|---|
| Linux, CPU, loopback | **runs**: the test suite (425 tests) and real model runs (SmolLM2-135M-Instruct) |
| Through an ngrok tunnel over the internet | **runs**: node, submitter and coordinator on one laptop, all traffic going through ngrok |
| Pinned TLS (`--tls-self-signed`) | **runs** on a LAN address, not yet over the internet |
| GPUs (CUDA, fp16 on T4) | code path exists, **not yet run on a GPU** |
| Kaggle, Colab, Tailscale | steps above follow the platforms' docs, **not yet run** |
| Windows, macOS, Apple `mps` | supported in code, **not yet run**; CI is configured for all three but hasn't run |

Known limits:
- **A submit can be saved without you hearing back:** if the coordinator
  crashes just before its answer, the task runs anyway. Submitting again runs
  it twice.
- **Time limits restart with the coordinator:** a running task gets its full
  `--task-timeout` again after a restart.
- **Keys are bearer tokens:** whoever can read the decrypted traffic (for
  example a tunnel provider) can see them.
- **One coordinator:** while it's down, nothing new is handed out. Nodes keep
  retrying until it's back. If its disk is lost, so are the tasks.

Also in the package, not yet connected to the pool (`lowcomm.training`):
- a small GPT in plain torch;
- a binary token-shard format (memory-mapped, no pickle) with deterministic
  batch windows;
- a warmup + cosine learning-rate schedule;
- an AdamW inner trainer.

Distributed (DiLoCo) training is the next milestone.

---

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Omdeepb69/LowComm && cd LowComm
uv sync
uv run pytest            # with ROS installed: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Tests run on CPU and need no network beyond localhost.

## License

Apache-2.0
