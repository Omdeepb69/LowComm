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
[![CI](https://github.com/Omdeepb69/LowComm/actions/workflows/ci.yml/badge.svg)](https://github.com/Omdeepb69/LowComm/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/lowcomm)](https://github.com/Omdeepb69/LowComm/blob/main/LICENSE)

![The lowcomm dashboard: one row per node, with every task attempt of the last 15 minutes drawn as a bar on a shared clock](https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/dashboard-light.png)

<sub>The dashboard, showing demo data: every task attempt of the last 15
minutes, one row per node. Red bars failed and were retried. The hatched bar is
a node that went silent, so its task moved to another one.</sub>

```python
import lowcomm

lowcomm.serve({"shout": bytes.upper})  # on every machine that helps

lowcomm.map_tasks("shout", [b"hello", b"world"])  # wherever you are: [b"HELLO", b"WORLD"]
```

---

## Contents

**Start here**

- [Why](#why) and [what works today](#what-works-today)
- [Install](#install)
- [Quickstart: a pool on one machine](#quickstart-a-pool-on-one-machine)

**Learn**

- [How it works](#how-it-works)
- [Run your own Python code](#run-your-own-python-code)
- [Examples](#examples): 11 programs you can run right now
- [Settings](#settings): change anything, without editing code
- [Best practices](#best-practices)

**Connect real machines**

- [Which way should I connect?](#which-way-should-i-connect)
- [Kaggle and Colab through ngrok](#kaggle-and-colab-through-ngrok)
- [Friends' machines with Tailscale](#friends-machines-with-tailscale)
- [Your own server with pinned TLS](#your-own-server-with-pinned-tls)

**Look things up**

- [The dashboard](#the-dashboard)
- [Command reference](#command-reference)
- [Python reference](#python-reference)
- [Security and trust](#security-and-trust)
- [Troubleshooting](#troubleshooting)
- [Status and limits](#status-and-limits)
- [Development](#development)

---

## Why

Millions of GPUs sit idle in personal machines, universities and free notebook
tiers, while independent researchers can't afford a cluster. Joining them is
hard because they are all different:

- **Behind NAT.** Notebooks and home machines can't accept incoming connections.
- **Unreliable.** Notebooks get recycled, laptops close, Wi-Fi drops.
- **Mixed hardware.** A T4 with 16 GB, a laptop with 4 GB, a box without a GPU.

lowcomm's answer is one small coordinator that holds the work. Every machine
only makes outbound requests to it. Work is handed out under leases that
expire, so a machine that disappears only delays its task.

### What works today

| | |
|---|---|
| **Pool** | Tasks go to nodes under expiring leases. If a node dies or goes silent, its task is retried on another one, up to an attempt limit. |
| **Crash-proof** | Tasks, leases and results are saved before they are acknowledged. Kill the coordinator, start it again, and the job carries on. |
| **Rooms** | One coordinator hosts isolated rooms. An **owner code** submits work and reads results. A **join code** can only run tasks. |
| **Matching** | Tasks ask for minimum capabilities, such as `gpu_vram_bytes=15e9`. Nodes measure their own hardware, and you can add names of your own. |
| **Your own code** | Any Python function from bytes to bytes can run on the pool. |
| **Batch inference** | `lowcomm infer` runs a Hugging Face language model over a file of prompts and returns the results in order. |
| **Reachability** | ngrok, Tailscale, or a public address with built-in TLS that room codes pin. |
| **Dashboard** | Which node ran what, when, and what went wrong. |
| **Settings** | Every option can be a flag, an environment variable or a line in a config file. |
| **Safety** | No pickle on the network. Keys are stored only as hashes. The admin side never leaves your machine. |

[Status and limits](#status-and-limits) says what has been run where.

---

## Install

Version 0.2.0, which this page describes, is installed from GitHub:

```sh
pip install "lowcomm @ git+https://github.com/Omdeepb69/LowComm"
```

The release on PyPI (`pip install lowcomm`) can be older than this page. Check
the badge at the top: before 0.2.0 there is no config file, no
`lowcomm.serve`, and no recovery after a crash.

Python 3.11 or newer. Extras, in the same form as above:

| Install | When |
|---|---|
| `"lowcomm[inference] @ git+..."` | nodes that run language models (adds transformers) |
| `"lowcomm[tls] @ git+..."` | a coordinator with its own certificate (adds cryptography) |
| `pip install --no-deps ...` | Kaggle and Colab, so their CUDA build of torch stays |

lowcomm depends on PyTorch. For a coordinator without a GPU, install the small
build first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

---

## Quickstart: a pool on one machine

Everything here runs on your laptop, so nothing has to be reachable yet.

**1. Start the coordinator.** Keep this terminal open.

```sh
mkdir -p ~/.lowcomm && lowcomm key > ~/.lowcomm/admin.key
export LOWCOMM_ADMIN_KEY_FILE=~/.lowcomm/admin.key
lowcomm coordinator
```

```
INFO lowcomm: rooms served on http://127.0.0.1:8470; admin on http://127.0.0.1:8471 (loopback only)
INFO lowcomm: dashboard: http://127.0.0.1:8471/ (asks for the admin key)
```

**2. Create a room** in a second terminal.

```sh
export LOWCOMM_ADMIN_KEY_FILE=~/.lowcomm/admin.key
lowcomm room create friends
```

```
room 'friends' created (id c10036887ce286de55b438f53716f9ef)

OWNER code (keep private; submits work and reads results):
  lowcomm1:eyJ1cmwiOi...

JOIN code (give to people adding machines; can only run tasks):
  lowcomm1:eyJ1cmwiOi...
```

Save the two codes as `owner.code` and `join.code`. They are secrets: lowcomm
reads them from a file or an environment variable, never from the command line,
which other users of the machine can see.

**3. Start a node** with the join code.

```sh
lowcomm node --code-file join.code
```

**4. Run a job** with the owner code, in a third terminal.

```sh
cat > prompts.txt <<'END'
The capital of France is
Water boils at a temperature of
The largest planet in our solar system is
END

lowcomm infer --code-file owner.code --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --prompts prompts.txt --output out.jsonl --max-new-tokens 12
```

`out.jsonl` has one line per prompt, in order:

```json
{"prompt": "The capital of France is", "completion": " Paris. Paris is the largest city in France and the capital", "device": "cpu", "dtype": "float32"}
```

**5. Look at it.** Open the dashboard address that the coordinator printed and
paste the key from `~/.lowcomm/admin.key`. Start a second node in another
terminal, and the next job is shared between them.

---

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/architecture.svg" alt="Kaggle, Colab, a friend's laptop and a lab desktop connect outward, through a public HTTPS address, to one coordinator on your laptop or a small server. You submit work the same way." width="100%">
</picture>

**The coordinator** runs on one machine you control. It has two ports:

| Port (default) | Who uses it | Exposed? |
|---|---|---|
| rooms, `8470` | nodes and submitters, with a room code | yes, through a tunnel or a public address |
| admin, `8471` | you: create rooms, open the dashboard | **never**, this machine only |

**A node** is one process per GPU. It reports what the machine has, asks for a
task it can run, runs it while sending heartbeats, returns the result, and asks
again. It never listens on a port.

**A room code** is one string holding the coordinator's address, a key and, for
a self-signed certificate, its fingerprint. Give someone a join code and they
can add machines. Keep the owner code.

### Leases: how a vanishing node doesn't lose work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/lease-dark.svg">
  <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/lease.svg" alt="Node A runs task 7 and sends heartbeats until its notebook is recycled. Thirty seconds after its last heartbeat the lease ends, and node B runs the task as a second attempt." width="100%">
</picture>

- A lease stays alive only while the node's heartbeats name it.
- When it ends, the task goes back in the queue for another node.
- A result sent on an old lease is refused, so a slow node can't overwrite a
  newer result. Sending the same result twice is harmless.
- A task is tried up to `--max-attempts` times and then marked failed, with the
  reason. `--task-timeout` also takes back a task that hangs while its node
  keeps sending heartbeats.

### The journal: how a crash doesn't lose work

Every change is written to a file and flushed to the disk *before* the
coordinator answers. After a crash it replays the file and carries on. This is
[`examples/crash_demo.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/crash_demo.py),
which kills a working coordinator three times:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/crash-dark.svg">
  <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/crash.svg" alt="Output of crash_demo.py: the coordinator is killed after 6, 14 and 22 of 30 tasks. Each time it restarts knowing every finished task, and all 30 finish correctly with one attempt each." width="100%">
</picture>

- Finished results, queued tasks, their order and attempt counts are all kept.
  A node that was busy during the crash keeps its lease and finishes its task.
- A half-written record at the end of the file is dropped: nobody was told it
  succeeded. Damage anywhere else stops the coordinator from starting, instead
  of silently losing work.
- If the disk fails or fills up, the coordinator exits with code 1.
- There is one file per room, in `~/.lowcomm/journal`, readable only by you. It
  holds your prompts and results **unencrypted** until they expire. Closing a
  room deletes its file. `--no-journal` keeps everything in memory instead.

<details>
<summary><b>The wire format</b></summary>

Every request and response is one frame:

```
"LCW" | version (1 byte) | metadata length (4 bytes) | SHA-256 of payload (32 bytes) | JSON metadata | payload bytes
```

Metadata is JSON. Payloads are raw bytes, checked against their hash. Nothing
received from the network is ever unpickled, and bodies have a size limit
(`--max-body-mib`).

</details>

---

## Run your own Python code

Inference is only the built-in workload. Any function that takes bytes and
returns bytes can be one.

**1. Write the function**, in `worker.py`:

```python
import json


def count_primes(payload: bytes) -> bytes:
    low, high = json.loads(payload)
    found = sum(all(n % d for d in range(2, int(n**0.5) + 1)) for n in range(max(low, 2), high))
    return json.dumps(found).encode()
```

**2. Try it without a network.** `local_pool` runs a coordinator and its nodes
inside your process, so this works in a test or a notebook:

```python
import lowcomm
from worker import count_primes

with lowcomm.local_pool({"primes": count_primes}) as api:
    print(lowcomm.map_tasks("primes", [b"[0, 1000]", b"[1000, 2000]"], api=api))
    # [b'168', b'135']
```

**3. Run it on real machines.** On each one, with a join code:

```sh
lowcomm node --code-file join.code --handler primes=worker:count_primes
```

**4. Send it work** from anywhere, with the owner code in `LOWCOMM_CODE`:

```python
import json

import lowcomm

ranges = [(i, i + 100_000) for i in range(0, 1_000_000, 100_000)]
counts = lowcomm.map_tasks("primes", [json.dumps(r).encode() for r in ranges])
print(sum(map(json.loads, counts)))  # 78498
```

No address, key or timeout appears in the code: they come from the room code
and the [settings](#settings).

- **If your function raises**, that attempt fails and the task is tried again,
  on any node.
- **Special hardware or data:** start the node with `--capability big_disk=1`
  and submit with `require={"big_disk": 1}`.
- **Payloads** are plain bytes: JSON, numpy's `.npy`, safetensors, an image.
  Avoid pickle, because opening one can run code.

---

## Examples

Each file runs as it is, on a small pool inside its own process:

```sh
git clone https://github.com/Omdeepb69/LowComm && cd LowComm
python examples/count_primes.py
```

The same file also works on a real pool: add `worker` on the machines that help
and `submit` where you are, with the room code in `LOWCOMM_CODE`.

| Example | Use it when you want to | Shows |
|---|---|---|
| [`count_primes.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/count_primes.py) | run one function over many inputs | the smallest complete job |
| [`monte_carlo.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/monte_carlo.py) | simulate, and get the same answer every time | a random stream per task, so a retry changes nothing |
| [`process_images.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/process_images.py) | process images, audio or arrays | binary payloads without pickle, batching |
| [`word_count.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/word_count.py) | go through logs or text files | map and reduce, cutting files at line ends |
| [`hyperparameter_sweep.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/hyperparameter_sweep.py) | try many training settings | keeping the results when some tasks fail |
| [`evaluate_llm.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/evaluate_llm.py) | score a language model on your questions | the built-in inference, from Python |
| [`low_communication_training.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/low_communication_training.py) | train one model on several machines | DiLoCo-style rounds, compared with ordinary data parallel |
| [`mixed_hardware.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/mixed_hardware.py) | send big jobs only to big GPUs | requirements and capabilities of your own |
| [`resumable_job.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/resumable_job.py) | stop a long job and carry on tomorrow | saving each result as it arrives |
| [`retries_and_timeouts.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/retries_and_timeouts.py) | see what failure looks like | crashes, hangs and tasks that never work |
| [`crash_demo.py`](https://github.com/Omdeepb69/LowComm/blob/main/examples/crash_demo.py) | see the coordinator survive `kill -9` | the journal (Linux and macOS) |

`evaluate_llm.py` needs the `inference` extra and downloads a small model. Each
file explains its options with `--help`.
[`examples/deploy/`](https://github.com/Omdeepb69/LowComm/tree/main/examples/deploy)
has config files and systemd services for a server, a laptop and a GPU machine.

### Training over slow connections

Averaging gradients after every step needs a fast network. DiLoCo-style training
lets each worker take many steps alone, then averages how far the weights moved.
The training example does both with the same model, text and number of steps:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/training-dark.svg">
  <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/training.svg" alt="Loss against data moved. Averaging every 40 steps moves 19 MB and reaches a loss of 2.22. Averaging every step moves 770 MB and reaches 1.89." width="100%">
</picture>

It moves 40 times less data, and pays for that with a higher loss after the same
number of steps. This is one run of a 119,000-parameter model on a laptop CPU: a
demonstration of the trade, not a benchmark. Try your own:

```sh
python examples/low_communication_training.py --inner-steps 20 --workers 4
python examples/low_communication_training.py --every-step
```

---

## Settings

Nothing has to be edited in the code. Every option of every command can be
given in four places:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/settings-dark.svg">
  <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/settings.svg" alt="A setting is looked up on the command line, then in the environment, then in the config file, and otherwise the default is used." width="100%">
</picture>

```sh
lowcomm config show                                 # every setting, and where its value comes from
lowcomm config template > ~/.lowcomm/config.toml    # a file to start from, all commented out
```

`config show` marks what isn't a default:

```
[coordinator]
  port                   9000  <- LOWCOMM_PORT
  lease_ttl              60.0  <- /home/you/.lowcomm/config.toml: [coordinator] lease_ttl
  max_attempts           3
```

**The config file** is TOML. The top level applies to every command, and a
`[coordinator]`, `[room]`, `[node]` or `[infer]` section only to that one:

```toml
public_url = "https://your-name.ngrok-free.dev"

[coordinator]
lease_ttl = 60
dashboard_windows = [900, 3600, 14400]   # seconds

[node]
poll_interval = 3
allow_model = ["Qwen/Qwen2.5-0.5B-Instruct"]
```

**The environment variable** is `LOWCOMM_` and the option's name:
`--poll-interval 3` is `LOWCOMM_POLL_INTERVAL=3`. Lists take commas, switches
take `true` or `false`.

- A misspelt name in the file is an error, not silently ignored. `config show`
  points out misspelt variables.
- A flag replaces a list from the file. It doesn't add to it, so an allow-list
  never grows by accident.
- Secrets don't go in the config file, so you can share it. Use
  `admin_key_file` and `code_file`.
- `LOWCOMM_HOME` moves everything lowcomm keeps on disk (default `~/.lowcomm`),
  and `LOWCOMM_CONFIG` or `--config` names another config file.

A few things are fixed on purpose. The admin server only listens on loopback,
because whoever reaches it with the key controls every room. The file and
network formats have fixed markers, so that versions understand each other.

---

## Best practices

### Size your tasks

A task costs a request to fetch it and one to return the result. If the work
itself is short, nodes mostly wait for the network:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/task-size-dark.svg">
  <img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/task-size.svg" alt="Share of node time spent working, by task length. On one machine, 0.1 second tasks reach 84% and 1 second tasks 97%. With 150 ms added to each request, 0.1 second tasks reach 23%, 1 second tasks 75% and 10 second tasks 96%." width="100%">
</picture>

<sub>Measured with two nodes and tasks that only sleep. The delay stands in for a
real network; yours will differ.</sub>

- **Aim for 10 seconds to 10 minutes per task.** Put several inputs in one
  payload to get there (`--chunk-size` for `lowcomm infer`).
- **Not much longer, either.** A lost node costs the whole attempt, and
  notebooks do vanish.
- **Prefer hundreds of tasks to many thousands.** The submitter asks about each
  unfinished task every few seconds.

### Write functions that can run twice

A task can run more than once: its node may lose the connection after finishing.

- **Return the result; don't write it somewhere.** If you must write, use a name
  made from the input, so that a second run overwrites the first.
- **Give each task its own seed**, as in `monte_carlo.py`. Then a retry returns
  the same numbers.
- **Load models once**, outside the function or behind `functools.cache`, not on
  every task.
- **Keep payloads small.** Send a name or an address that the node can fetch,
  not a 2 GB file.

### Expect failure

- **Always set `task_timeout`.** Without it, a task that hangs is never given to
  another node.
- **Save results as they arrive** in a job that runs for hours, as in
  `resumable_job.py`. The coordinator forgets finished results after
  `--retain-finished` seconds, one hour by default.
- **`map_tasks` stops at the first task that fails for good.** When a failure is
  just another result, watch the tasks yourself, as in
  `hyperparameter_sweep.py`.
- **Raise `--lease-ttl` on bad connections.** Lower it when nodes vanish often
  and you want their tasks back sooner.

### Keep it safe

- **Give out join codes only**, and only to people you trust with the prompts.
- **One room per project or group.** Closing a room revokes its codes at once.
- **Codes and keys belong in files or secret stores**, never in a notebook cell,
  a commit or a command line.
- **On a machine you lend out**, list the allowed models with `--allow-model`.
- **Never expose the admin port.** Use `ssh -L` to see the dashboard from
  elsewhere.

### Test before you scale

Try the function in `local_pool`, then on one real node with two tasks, then on
everything. A mistake that fails 1,000 tasks fails them three times each.

---

## Which way should I connect?

| Your situation | Use | Who can read the traffic |
|---|---|---|
| Everything on one machine | nothing, as in the quickstart | nobody else |
| Notebooks and quick tries | [ngrok](#kaggle-and-colab-through-ngrok) | ngrok can |
| Friends' and lab machines | [Tailscale](#friends-machines-with-tailscale) | only you and the nodes |
| Always on, or many nodes | [your own server](#your-own-server-with-pinned-tls) | only you and the nodes |

In all of them you expose the room port and nothing else.

## Kaggle and Colab through ngrok

Notebooks can't accept connections, but they can make requests. ngrok gives your
laptop's room port a public HTTPS address.

**On your laptop**, with the coordinator already running:

```sh
ngrok config add-authtoken <your-ngrok-token>    # once
ngrok http 8470                                  # prints the https:// address
lowcomm room create kaggle-colab --public-url https://<your-name>.ngrok-free.dev
```

Before handing out codes, check that the address answers as lowcomm:

```sh
curl -s -X POST https://<your-name>.ngrok-free.dev/rpc/x | head -c 3   # prints LCW
```

**In the notebook** (on Kaggle, turn on Internet in the settings). Store the
**join** code as a secret named `LOWCOMM_CODE`: on Kaggle under Add-ons →
Secrets, on Colab under the key icon. Then, in one cell:

```
!pip install --no-deps "lowcomm @ git+https://github.com/Omdeepb69/LowComm"
```

and in the next:

```python
import os
import subprocess
import sys

import torch

try:
    from kaggle_secrets import UserSecretsClient

    os.environ["LOWCOMM_CODE"] = UserSecretsClient().get_secret("LOWCOMM_CODE")
except ImportError:  # Colab
    from google.colab import userdata

    os.environ["LOWCOMM_CODE"] = userdata.get("LOWCOMM_CODE")
os.environ["LOWCOMM_POLL_INTERVAL"] = "3"  # gentle on a free tunnel

# One node per GPU. Kaggle can give you two.
for gpu in range(torch.cuda.device_count()):
    subprocess.Popen(
        [sys.executable, "-m", "lowcomm.cli", "node", "--device", f"cuda:{gpu}"],
        stdout=open(f"node{gpu}.log", "w"),
        stderr=subprocess.STDOUT,
    )
```

Check `node0.log` for `registered as node ...`, and watch the nodes appear on
your dashboard. Then submit from your laptop:

```sh
lowcomm infer --code-file owner.code --model Qwen/Qwen2.5-0.5B-Instruct \
    --prompts prompts.txt --output out.jsonl --require gpu_count=1
```

**What to know about ngrok:**

- It ends TLS on its own servers, so **ngrok can read room keys and payloads**.
- On the free plan, from one home connection in India (measured 2026-12-01),
  about 3% of requests were dropped at one per second and 3 to 10% at faster
  rates. Bursts of about 100 requests a minute were sometimes followed by a
  short blackout. lowcomm retries, so jobs still finish, only slower.
- If the address changes, old codes still work: set `LOWCOMM_URL`, or pass
  `--url`, on the nodes and where you submit.

**Check the platform's rules first.** Colab's FAQ lists "running distributed
computing workers" as not allowed on the free tier; paid compute units lift
that. Read Kaggle's terms for your use.

## Friends' machines with Tailscale

[Tailscale Funnel](https://tailscale.com/kb/1223/funnel) also gives your laptop
a public HTTPS address. TLS ends on your own machine, so the relay can't read
keys or payloads. With the coordinator running:

```sh
sudo tailscale up                       # once, to log in
tailscale funnel --bg 8470              # prints https://<machine>.<tailnet>.ts.net
lowcomm room create friends --public-url https://<machine>.<tailnet>.ts.net
```

The first time, Tailscale asks you to enable HTTPS certificates and Funnel for
your tailnet. `tailscale funnel --bg off` stops exposing the port. If every
machine is in your tailnet, use `tailscale serve --bg 8470` instead: the same
address, reachable only from inside.

Your friends then run:

```sh
lowcomm node --code-file join.code                 # NVIDIA: picks cuda
lowcomm node --code-file join.code --device mps    # Apple silicon
```

## Your own server with pinned TLS

With a public address you need no tunnel and nobody in the middle. The
coordinator needs no GPU.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "lowcomm[tls] @ git+https://github.com/Omdeepb69/LowComm"

lowcomm coordinator --host 0.0.0.0 --port 8443 --tls-self-signed
lowcomm room create pool --public-url https://<public-ip>:8443
```

To keep it running after a crash or a reboot, use
[`lowcomm-coordinator.service`](https://github.com/Omdeepb69/LowComm/blob/main/examples/deploy/lowcomm-coordinator.service)
with
[`server.toml`](https://github.com/Omdeepb69/LowComm/blob/main/examples/deploy/server.toml).
The steps are at the top of the service file.

**How pinning works.** `--tls-self-signed` creates a certificate once, in
`~/.lowcomm/tls`. Room codes carry its fingerprint, and nodes check that before
sending their key. No domain or certificate authority is involved. A node that
meets another certificate stops with exit code 2. Deleting the certificate
invalidates every code.

- **Firewall:** open TCP 8443 on the server and at the provider. Never open the
  admin port.
- **A real certificate:** with a domain, use `--tls-cert fullchain.pem
  --tls-key privkey.pem`. Codes then carry no pin.
- **The dashboard from your laptop:** `ssh -L 8471:127.0.0.1:8471 user@<public-ip>`,
  then open `http://127.0.0.1:8471/`.
- **A home router instead of a server:** forward TCP 8443 to your laptop. This
  needs a real public IPv4 address: the WAN address on the router's status page
  must match what https://ifconfig.me shows. If they differ, use a tunnel.

---

## The dashboard

Open the address that the coordinator prints (`http://127.0.0.1:8471/` by
default) on the same machine, and enter the admin key.

<table>
<tr>
<td><img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/dashboard-dark.png" alt="A failed task opened on the dashboard in dark mode: its error, limits and all three attempts" width="560"></td>
<td><img src="https://raw.githubusercontent.com/Omdeepb69/LowComm/main/docs/images/dashboard-phone.png" alt="The dashboard on a phone" width="200"></td>
</tr>
</table>

<sub>Demo data. It follows your system's light or dark setting and works on a
phone.</sub>

- **The headline** says how many nodes are working and how many tasks wait. Next
  to it is what needs you: nodes that stopped answering, tasks no connected node
  can run, and tasks that failed.
- **Nodes:** one row per node, one bar per attempt. Teal finished, blue is
  running, red failed or ran over its time limit, and hatched amber is a node
  that went silent. The countdown shows when its task moves on.
- **Tasks:** running first, then waiting, then finished. Filter by state, or
  search by id, node, room or error. Open one for the full error and every
  attempt.
- **Connection lost:** a banner appears, and the last known state stays on
  screen until the coordinator answers again.

| Setting | Default | Changes |
|---|---|---|
| `dashboard_refresh` | 2 | seconds between updates |
| `dashboard_windows` | 300, 900, 3600 | the time spans to choose from, in seconds |
| `dashboard_rows` | 25 | tasks listed before "Show more" |
| `dashboard_history` | 300 | waiting tasks, finished tasks and attempts kept in view per room |

After a restart, times from before it are shown as unknown. The same overview is
in the terminal:

```sh
lowcomm room list
```

```
80086a0a790af61cb230b561e1a4e9c0  demo                 nodes=2 pending=0 leased=0 done=10 failed=0
    node b16a490a  CPU only         8 cores  idle       seen 1s ago
    node a6841bd2  CPU only         8 cores  idle       seen 0s ago
```

---

## Command reference

| Command | Does |
|---|---|
| `lowcomm key` | prints a fresh random admin key |
| `lowcomm coordinator` | runs the coordinator |
| `lowcomm room create NAME` | creates a room and prints its codes |
| `lowcomm room list` | lists rooms, nodes and task counts |
| `lowcomm room close ROOM_ID` | revokes the codes now and deletes the tasks; nodes exit |
| `lowcomm node` | joins a room and runs tasks |
| `lowcomm infer` | runs a language model over a file of prompts |
| `lowcomm config show` | lists every setting and where it comes from |
| `lowcomm config template` | prints a config file to start from |

`lowcomm COMMAND --help` lists every option with its default. The ones you are
most likely to need:

| Option | Default | For |
|---|---|---|
| `coordinator --lease-ttl` | 30 | seconds of silence before a task moves on |
| `coordinator --max-attempts` | 3 | tries before a task is marked failed |
| `coordinator --retain-finished` | 3600 | seconds that results are kept |
| `coordinator --port`, `--admin-port` | 8470, 8471 | when another program has them; `0` picks a free one |
| `coordinator --max-body-mib` | 512 | the largest task or result |
| `node --device` | auto | `cpu`, `cuda:1`, `mps` |
| `node --handler NAME=MODULE:FUNCTION` | | your own code |
| `node --capability NAME=NUMBER` | | something tasks can ask for |
| `node --allow-model MODEL` | any | the only models this node will run |
| `infer --require NAME=MIN` | | for example `gpu_vram_bytes=15e9` |
| `infer --chunk-size` | 8 | prompts per task |
| `infer --task-timeout` | none | seconds per attempt |
| `infer --temperature`, `--seed` | 0, 0 | sampling; 0 always takes the likeliest token |

If `infer` fails, times out or is stopped with Ctrl-C, it cancels its unfinished
tasks, so they stop using other people's GPUs.

**Secrets**

| | |
|---|---|
| Admin key | `LOWCOMM_ADMIN_KEY`, or a file named with `--admin-key-file` |
| Room code | `LOWCOMM_CODE`, or a file named with `--code-file` |

**On disk**, in `~/.lowcomm` or `LOWCOMM_HOME`

| | |
|---|---|
| `config.toml` | your settings, if you made one |
| `rooms.json` | rooms and the hashes of their keys, readable only by you |
| `journal/` | each room's tasks and results |
| `tls/` | the self-signed certificate |

**Exit codes**: 0 finished, 1 the job or the journal failed or a setting is
wrong, 2 the node was refused (a closed room, a wrong key or another
certificate) or the command line is wrong.

---

## Python reference

| Call | Does |
|---|---|
| `lowcomm.serve(handlers)` | joins a room and runs its tasks until Ctrl-C. Options: `capabilities`, `stop`, `config` |
| `lowcomm.map_tasks(kind, payloads)` | runs one task per payload and returns the results in order. Options: `require`, `task_timeout`, `timeout`, `poll_interval`, `stop` |
| `lowcomm.local_pool(handlers, nodes=2)` | a pool inside this process, for tests |
| `lowcomm.connect()` | a client for the room in `LOWCOMM_CODE` |

`serve` reports CPU cores and RAM by itself. For a GPU, add
`capabilities=probe_capabilities(torch.device("cuda:0"))` from
`lowcomm.connector.probe`.

For full control, use the client directly. `connect()` and `local_pool()` give
you the same methods:

```python
import time

import lowcomm

api = lowcomm.connect()
task = api.submit("primes", b"[0, 1000]", {"cpu_count": 4}, max_seconds=60)
while api.status(task).state not in ("done", "failed"):
    time.sleep(1)
print(api.status(task).attempts, api.result(task))
```

`api.cancel(task)` stops a task. `lowcomm.connector.batch` has `submit_all`,
`gather` and `cancel_all`, the parts that `map_tasks` is made of.

---

## Security and trust

What lowcomm does:

- **Fails closed.** Every request needs a room key. A join key can't submit work
  or read results.
- **Stores no plain keys.** Only their SHA-256 hashes are saved. Closing a room
  revokes its keys immediately.
- **Keeps admin local.** It only listens on loopback, and refuses requests whose
  `Host` header isn't a loopback name, so a web page can't reach it through DNS
  rebinding.
- **Protects keys in transit.** Clients refuse plain HTTP to anything but
  loopback, and never follow redirects.
- **Never unpickles network data.** The dashboard shows node-supplied text as
  text, never as HTML.
- **Restricts what nodes load.** Safetensors only, `trust_remote_code` always
  off, local paths refused.

What it can't protect you from, so **use rooms with people you trust**:

- **A join-code holder** sees every task in the room, can return wrong results,
  and can slow the room down by taking tasks and dropping them.
- **An owner-code holder** can make every node download and run any Hugging Face
  model, within the limits above.
- **Your tunnel provider:** ngrok can read keys and payloads.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A setting seems to be ignored | `lowcomm config show` says where each value comes from. |
| `unknown setting ...` | A misspelt name in the config file, or an option in the wrong section. |
| `coordinator unreachable (...); retrying` on a node | Normal during network drops. If it never recovers, check that the tunnel is up and the address in the code is right (`--url` overrides it). |
| `Address already in use` | Another program has the port. Set `port` and `admin_port` in the config file, so that every command agrees. |
| `--public-url is needed` | The coordinator listens on a public address, so it can't know which one nodes use. |
| `curl` on the public address doesn't print `LCW` | The tunnel points at the wrong port. Start it after the coordinator, forwarding to the room port. |
| Node exits with code 2 and a certificate error | The coordinator's certificate changed, or something is intercepting. Create new codes if you made a new certificate. |
| `cannot load handler ...` | Start the node in the directory that holds your module, or install it. |
| `That key was rejected` on the dashboard | It differs from the key the coordinator was started with. |
| Tasks stay `pending` | No node in that room has the workload or meets `--require`. The dashboard says which. |
| `cannot recover the tasks` | The journal is damaged or another coordinator is using it. Stop the other one, or move the named file away to start without it. |
| Kaggle or Colab replaced its CUDA torch | Install with `--no-deps`. |

---

## Status and limits

lowcomm is early. Tested so far:

| Setup | Status |
|---|---|
| Linux, CPU, one machine | **runs**: the test suite and real models (SmolLM2-135M-Instruct) |
| Through ngrok over the internet | **runs**: node, submitter and coordinator on one laptop, all traffic going through ngrok |
| Pinned TLS | **runs** on a LAN address, not yet over the internet |
| Windows, macOS | the test suite runs in CI (see the badge); not yet used for real work |
| GPUs (CUDA, fp16 on T4) | the code exists, **not yet run on a GPU** |
| Kaggle, Colab, Tailscale, the systemd services | the steps follow the platforms' documentation, **not yet run** |

Known limits:

- **A submit can be saved without you hearing back.** If the coordinator crashes
  just before its answer, the task runs anyway. Submitting again runs it twice.
- **Time limits restart with the coordinator.** A running task gets its full
  time again after a restart.
- **Keys are bearer tokens.** Whoever can read the decrypted traffic has them.
- **One coordinator.** While it is down, nothing new is handed out; nodes keep
  retrying until it is back. If its disk is lost, so are the tasks.

`lowcomm.training` has the parts for training: a small GPT, a token file format,
a learning-rate schedule and a trainer. A `lowcomm train` command is
the next milestone.

---

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Omdeepb69/LowComm && cd LowComm
uv sync
uv run pytest            # with ROS installed: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Tests run on CPU and need no network beyond localhost. Every example is tested,
and so is every Python block on this page for formatting. To add an example, put
it in `examples/` with `_example.run`, and list it in `tests/test_examples.py`.

| Path | Holds |
|---|---|
| `src/lowcomm/pool.py` | `serve`, `map_tasks`, `local_pool`, `connect` |
| `src/lowcomm/settings.py` | flags, environment, config file |
| `src/lowcomm/connector/coordinator.py` | tasks, nodes and leases, without any network |
| `src/lowcomm/connector/journal.py` | saving and recovering them |
| `src/lowcomm/connector/http.py` | the two servers and their clients |
| `src/lowcomm/connector/dashboard.html` | the dashboard, one file without dependencies |
| `src/lowcomm/workloads/` | built-in workloads |

## License

Apache-2.0
