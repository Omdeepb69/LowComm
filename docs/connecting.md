# Making the coordinator reachable

Nodes (Kaggle, Colab, friends' machines) only make outbound HTTPS requests to
the coordinator, so the only thing that needs to be reachable is the
coordinator's room port. Pick one of three ways.

| | Who is in the middle | TLS ends at | Needs |
|---|---|---|---|
| **Tailscale Funnel** | Tailscale relays the encrypted connection | your machine | a Tailscale account |
| **ngrok** | ngrok | ngrok's servers: ngrok can read keys and payloads | an ngrok account |
| **VPS / port forward** | nobody | the coordinator (`--tls-self-signed`) | a machine with a public IP |

Whichever you pick:
- Only expose the room port (default 8470). The admin port (8471) listens on
  loopback and must never be tunnelled or forwarded.
- Create rooms on the machine running the coordinator. `--public-url` is the
  address nodes will use.
- If the address changes later (a new tunnel URL, a new home IP), the codes
  still work with `--url NEW_URL` on `lowcomm node` / `lowcomm infer`.

Verified status:
- **ngrok:** run end to end over the internet (node, submitter and
  coordinator on one laptop, all traffic going through ngrok).
- **VPS mode:** run on one machine over its LAN address, not over the
  internet.
- **Tailscale:** the steps follow its documentation and haven't been run
  with lowcomm yet.

## Tailscale Funnel

```sh
export LOWCOMM_ADMIN_KEY=$(lowcomm key)     # keep this; rooms need it
lowcomm coordinator                         # 127.0.0.1:8470, no TLS of its own
sudo tailscale up                           # once, to log in
tailscale funnel --bg 8470                  # prints https://<machine>.<tailnet>.ts.net
lowcomm room create pool --public-url https://<machine>.<tailnet>.ts.net
```

On first use, Tailscale asks you to enable HTTPS certificates and Funnel for
the tailnet in its admin console. `tailscale funnel --bg off` (or
`tailscale funnel reset`) stops exposing it.

If every node is in your tailnet (friends' machines, not notebooks), use
`tailscale serve --bg 8470` instead: same URL, but reachable only inside
the tailnet.

## ngrok

```sh
lowcomm coordinator
ngrok config add-authtoken <token>          # once
ngrok http 8470                             # prints an https:// forwarding URL
lowcomm room create pool --public-url https://<the-ngrok-url>
```

ngrok terminates TLS on its own servers, so it sees room keys and every
payload. Free plans have bandwidth limits, which is fine for inference but
small for training. When ngrok restarts, nodes see its "offline" page,
treat it as a network failure, and keep retrying until it is back.

Measured on the free plan from one home connection in India (2026-12-01;
the same connection reached pypi.org 60 of 60 times):
- About 3% of requests were dropped by ngrok at one request per second, and
  3 to 10% at faster rates.
- Bursts of about 100 requests in a minute were sometimes followed by a short
  blackout in which every request failed.
- lowcomm treats each drop as a network failure and retries, so jobs still
  finish, just slower. Run notebook nodes with `--poll-interval 3` or more,
  so idle nodes send fewer requests.

Also check your monthly request and bandwidth allowance on the ngrok
dashboard: every node polls and heartbeats all the time.

## VPS (or a port forward on your home router)

Install the coordinator with TLS support. It doesn't need a GPU or CUDA:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "lowcomm[tls]"
```

Run it on the public interface with a self-signed certificate:

```sh
export LOWCOMM_ADMIN_KEY=$(lowcomm key)
lowcomm coordinator --host 0.0.0.0 --port 8443 --tls-self-signed
lowcomm room create pool --public-url https://<public-ip>:8443
```

- The certificate is created once in `~/.lowcomm/tls` and reused, so codes
  survive restarts. Deleting that directory invalidates every code.
- Room codes carry the certificate's fingerprint, and nodes accept only that
  certificate. No domain or certificate authority is involved, and nodes
  need nothing beyond the standard library.
- Open TCP 8443 in the VPS firewall (and in the cloud provider's security
  group or list).
- With a domain and a real certificate (e.g. from Let's Encrypt), use
  `--tls-cert fullchain.pem --tls-key privkey.pem` instead. Then the codes
  carry no pin.
- Keep the coordinator running with `tmux` or a systemd service.
- To see the dashboard from your laptop, forward the admin port over ssh:
  `ssh -L 8471:127.0.0.1:8471 user@<public-ip>`, then open
  `http://127.0.0.1:8471/`. Never open the admin port in the firewall.

**Home port forward:** the same steps work on your laptop. Forward TCP 8443
on the router to the laptop's LAN address, port 8443. This only works if the
router has a real public IPv4: the WAN address on the router's status page
must equal what https://ifconfig.me shows. If they differ, your ISP uses
carrier-grade NAT and you need a tunnel or a VPS.

## Joining from a notebook (Kaggle, Colab)

Check the platform's terms first. Colab's FAQ lists "running distributed
computing workers" as disallowed on the free tier; paid compute units lift
that. Kaggle's acceptable-use policy has not been checked here.

Kaggle and Colab already have CUDA torch and transformers, so install
lowcomm without dependencies (they would replace the CUDA torch). On Kaggle,
turn on Internet in the notebook settings.

```sh
pip install --no-deps lowcomm
```

Put the **join** code in the notebook's secrets (Kaggle: Add-ons → Secrets;
Colab: the key icon), never in a cell. Then:

```python
import os, subprocess, sys
import torch

# Kaggle:
from kaggle_secrets import UserSecretsClient

os.environ["LOWCOMM_CODE"] = UserSecretsClient().get_secret("LOWCOMM_CODE")
# Colab instead:
#   from google.colab import userdata
#   os.environ["LOWCOMM_CODE"] = userdata.get("LOWCOMM_CODE")

# One node per GPU (Kaggle has 2x T4).
for gpu in range(torch.cuda.device_count()):
    subprocess.Popen(
        [sys.executable, "-m", "lowcomm.cli", "node", "--device", f"cuda:{gpu}"],
        stdout=open(f"node{gpu}.log", "w"),
        stderr=subprocess.STDOUT,
    )
```

Check `node0.log` for `registered as node ...`. To see the nodes, run
`lowcomm room list` on the machine running the coordinator (over ssh for a
VPS): the admin port answers only there. Submit work from anywhere with the
owner code.
