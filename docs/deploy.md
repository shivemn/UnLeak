# Deploying Unleak on an Oracle Cloud A1 server

This puts the whole service (gateway with TLS, API, worker, Postgres, Valkey) on
one ARM64 machine with Docker Compose. It takes about an hour, most of it the
first image build.

## 1. The server

* An Oracle Cloud **Ampere A1** instance running **Ubuntu 24.04** (or 22.04). The
  Always Free allowance covers up to 4 OCPUs and 24 GB; 2 OCPUs and 12 GB is the
  smallest size that runs everything, including video and speech.
* A **boot volume of at least 60 GB**: the image is large (models, PyTorch).
* A **domain name** with an A record pointing at the instance's public IP.
* In the instance's VCN **security list**, allow TCP **80** and **443** from
  anywhere (80 is needed for the TLS certificate).
* Convert the account to **pay-as-you-go** (it stays free within the limits);
  otherwise Oracle may reclaim an idle Always Free instance.

## 2. Prepare the machine

Log in with SSH, then:

```bash
sudo apt-get update && sudo apt-get upgrade -y

# Docker and the Compose plugin
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER" && newgrp docker

# Oracle's Ubuntu images block 80 and 443 in iptables as well as in the security list
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save

# Files being processed live in RAM; swap off keeps them from ever reaching disk
sudo swapoff -a && sudo sed -i '/ swap / s/^/#/' /etc/fstab
```

## 3. Get the code and set the secrets

```bash
git clone https://github.com/shivemn/UnLeak.git && cd UnLeak
cp .env.example .env
for name in POSTGRES_PASSWORD UNLEAK_TOKEN_KEY UNLEAK_RATE_SALT UNLEAK_SCRATCH_SECRET UNLEAK_TRACE_SECRET; do
  sed -i "s/^$name=.*/$name=$(python3 -c 'import secrets; print(secrets.token_hex(32))')/" .env
done
nano .env   # set UNLEAK_DOMAIN to your domain
chmod 600 .env
```

**Back up `UNLEAK_TRACE_SECRET` now**, somewhere off the server (a password
manager). It is the only secret that matters later: without it, Trace marks made
by this server can never be read again, and anyone who has it can read and forge
them. The other secrets can be regenerated at any time (see section 7).

## 4. Build and start

```bash
docker compose up -d --build
```

The first build takes 30 to 60 minutes on an A1: it compiles nsjail and jpeglib
and downloads about 2 GB of models (faces, plates, OCR, Shield's encoders, speech),
each checked against a pinned SHA-256. Later builds reuse most of it.

## 5. Check it

```bash
docker compose ps                                   # all services "running" / "healthy"
curl -fs https://YOUR-DOMAIN/healthz                # {"ok":true}, over a real certificate

# The sandbox works on this host, as the unprivileged unleak user, seeing no processes
# (prints "10001 cpuinfo")
docker compose exec worker nsjail --mode o --quiet --chroot / --user 10001:10001:1 --group 10001:10001:1 \
  --disable_proc --tmpfsmount /proc --bindmount_ro /proc/cpuinfo:/proc/cpuinfo \
  -- /bin/sh -c 'echo $(id -u) $(ls /proc)'

# JPEGs are edited block by block on ARM64 (prints True)
docker compose exec worker python -c "from unleak.formats.image import jpeg; print(jpeg.available())"

# A real job, end to end (invented numbers)
printf 'SPECIMEN. Call 9876543210. PAN ABCPE1234F.\n' > t.txt
curl -fs -F file=@t.txt https://YOUR-DOMAIN/v1/jobs
```

The last command returns a job; ask for it again with
`curl -fs https://YOUR-DOMAIN/v1/jobs/JOB-ID` until it is `ready`, then download
it from the `download` link. Each file can be downloaded once.

Then open `https://YOUR-DOMAIN/` in a browser, on a phone too: redact a test file
with review on, untick one item, download it, and check that the item you kept
is still there and the rest is gone.

**If the sandbox check fails**, the host does not let the worker create
namespaces (some kernels and AppArmor settings forbid it). Jobs would then fail.
Either fix the host, or fall back to resource limits only: in `compose.yaml`,
under `worker`, set `UNLEAK_SANDBOX: process` and `docker compose up -d`. That
still isolates each stage in its own process with memory and CPU limits, but
without nsjail's network, filesystem and system-call restrictions.

## 6. Day to day

* **Logs:** `docker compose logs -f api worker`. They never contain file names,
  file content or client addresses.
* **Counters** (jobs, deliveries, failures, queue depth), on the server only:
  `docker compose exec api python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode())"`
* **Updates:** `git pull && docker compose up -d --build`. Jobs in flight during
  the restart fail and their files are destroyed; users submit them again.
* **Backups:** nothing to back up but `.env`. Postgres holds only job metadata
  for at most half an hour, and file bytes never outlive their job.
* **Speed and memory:** see the benchmark table in the summary of the latest CI
  run (GitHub, Actions, the ARM64 3.12 test job). On two cores, a document takes
  well under a second, a photo or scanned page one to two seconds, a minute of
  video several minutes. Videos are capped at 10 minutes and audio at an hour.

## 7. Rotating secrets

| Secret | What changing it does |
| --- | --- |
| `UNLEAK_TRACE_SECRET` | New marks use the new key. Put the old value in `UNLEAK_TRACE_PREVIOUS_SECRETS` (comma-separated), or old marks stop being readable. |
| `UNLEAK_SCRATCH_SECRET` | Jobs in flight at that moment fail. Nothing else. |
| `UNLEAK_TOKEN_KEY` | Download links already handed out stop working. |
| `UNLEAK_RATE_SALT` | Rate-limit counters start afresh. |
| `POSTGRES_PASSWORD` | Change it inside Postgres too, or start with a fresh `pgdata` volume. |

After editing `.env`: `docker compose up -d`.

## 8. What protects the files

* Bytes are only ever in a RAM-backed volume (swap off), encrypted per job with a
  key that is forgotten when the job ends; a single download destroys the job.
* Every stage that reads an uploaded file runs in nsjail: no network, a read-only
  system, only its own job's folder, memory and CPU limits, and a system-call
  filter. The API never parses uploads.
* Caddy keeps no access logs, adds strict security headers and serves TLS with
  automatic certificates; `/metrics` is not reachable from outside.
