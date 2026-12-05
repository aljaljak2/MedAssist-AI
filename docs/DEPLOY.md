# Deploying the public demo (free)

The whole stack runs on one free Oracle Cloud "Always Free" ARM server, behind Caddy with
automatic HTTPS on a free DuckDNS subdomain. Total cost: 0.

```
visitor ──HTTPS──> Caddy :443 ──> Streamlit UI ──> API ──> Postgres, Qdrant
                         └──────> /api, /docs ──┘          (internal network only)
```

What the public demo adds (`PUBLIC_DEMO=true`, set by `docker-compose.prod.yml`):

- **Protected core corpus.** Documents uploaded with the admin token cannot be deleted by
  visitors.
- **Visitor uploads** are allowed (3 per visitor per day, 20 in total) and are deleted
  automatically after 24 hours.
- **Rate limits** protect the free LLM quota: 20 questions per visitor per hour, 600 per day
  in total. Visitors see a clear message when a limit is reached.
- **Only Caddy is reachable from the internet.** The databases, the API container and the UI
  have no published ports; the REST API and its docs are served through Caddy at `/api` and
  `/docs`.

All limits are environment variables (see `.env.example`).

## 1. Create the server (Oracle Cloud)

1. Sign up at [cloud.oracle.com](https://www.oracle.com/cloud/free/). A card is needed for
   identity verification; Always Free resources are not charged. Pick your **home region**
   carefully (it cannot be changed), ideally one close to you.
2. **Compute → Instances → Create instance**:
   - **Image:** Canonical Ubuntu 24.04.
   - **Shape:** Ampere `VM.Standard.A1.Flex`, **2 OCPU, 12 GB memory** (the Always Free limit).
     If you get "out of capacity", try another availability domain or retry later.
   - **Networking:** create a new VCN with a public subnet and **assign a public IPv4 address**.
   - **SSH keys:** upload your public key (`~/.ssh/id_ed25519.pub`; create one with
     `ssh-keygen -t ed25519` if you don't have one).
   - Boot volume: the default 50 GB is enough.
3. Note the instance's **public IP address**.
4. **Open ports 80 and 443:** open the instance's subnet → **Security List** → **Add Ingress
   Rules**: source `0.0.0.0/0`, TCP, destination ports `80,443`.

## 2. Get a free domain (DuckDNS)

1. Sign in at [duckdns.org](https://www.duckdns.org/) (GitHub or Google login).
2. Add a subdomain, e.g. `medassist-yourname` → `medassist-yourname.duckdns.org`.
3. Set its **current ip** to the server's public IP and click **update ip**.

## 3. Prepare the server

```bash
ssh ubuntu@<PUBLIC_IP>

# Oracle's Ubuntu images block incoming traffic with iptables; allow HTTP and HTTPS.
sudo iptables -I INPUT $(sudo iptables -L INPUT --line-numbers | awk '/REJECT/{print $1; exit}') \
  -p tcp -m multiport --dports 80,443 -m state --state NEW -j ACCEPT
sudo netfilter-persistent save

# Docker Engine from Docker's official repository (installs the Compose plugin too).
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
exit   # log out and back in so the docker group applies
```

## 4. Get the code and configure it

The repository must be readable from the server: make it public (useful anyway for a CV
project) or add a read-only [deploy key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys).

```bash
ssh ubuntu@<PUBLIC_IP>
git clone https://github.com/<you>/MedAssist-AI.git
cd MedAssist-AI
# Model cache and corpus folders, writable by the container user (uid 1000).
mkdir -p data/models data/corpus && sudo chown -R 1000:1000 data/models
cp .env.example .env
nano .env
```

In `.env`, set:

```bash
LLM_API_KEY=gsk_...                               # your Groq key
POSTGRES_PASSWORD=<output of: openssl rand -hex 16>
ADMIN_TOKEN=<output of: openssl rand -hex 24>
DOMAIN=medassist-yourname.duckdns.org
# Use the production overrides with every plain `docker compose` command:
COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml
```

## 5. Copy the corpus PDFs

Europe PMC blocks scripted downloads, so copy the 10 PDFs from your computer (run this
**locally**, in the project folder):

```bash
scp data/corpus/*.pdf ubuntu@<PUBLIC_IP>:~/MedAssist-AI/data/corpus/
```

## 6. Start and ingest

On the server:

```bash
cd ~/MedAssist-AI
docker compose up -d --build        # first run: image build + ~0.5 GB model download (~10 min)
docker compose ps                    # wait until api and ui are "healthy"

# Ingest the corpus as the admin, so it becomes the protected core corpus.
docker compose exec api python scripts/ingest_corpus.py
```

Open `https://medassist-yourname.duckdns.org`. Caddy obtains the HTTPS certificate on the first
request (needs ports 80 and 443 open, step 1.4 and 3). The API docs are at `/docs`.

## Operating it

| Task | Command (on the server, in `~/MedAssist-AI`) |
|---|---|
| Deploy a new version | `git pull && docker compose up -d --build` |
| Logs | `docker compose logs -f api` (or `ui`, `caddy`) |
| Status | `docker compose ps` |
| Remove a corpus document | `docker compose exec api python -c "import os,httpx; httpx.delete('http://localhost:8000/api/v1/documents/<id>', headers={'X-Admin-Token': os.environ['ADMIN_TOKEN']}).raise_for_status()"` |

Notes:

- The admin token only works from inside the server: Caddy strips the `X-Admin-Token` header
  from public requests.
- Rate-limit counters are kept in memory and reset when the API restarts.
- Oracle may reclaim Always Free instances it considers idle (very low CPU, network and
  memory use over 7 days). The running stack keeps several GB of memory in use, but check the
  Oracle console occasionally.
- If the server's IP ever changes, update it on DuckDNS.
