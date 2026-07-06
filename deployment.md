# RepuLink-Tool — Deployment Guide (for developers)

This guide covers deploying RepuLink-Tool to a server with Docker, behind a Traefik
reverse proxy with a real domain and automatic HTTPS. It assumes the generic
Traefik/Docker Compose flow from `deployment.md` (the original FastAPI template's
guide) as a base, with the RepuLink-specific pieces called out explicitly below.

## 0. The one thing that will break everything if you skip it

RepuLink-Tool does **not** do its own authentication. Login, signup, and password
changes all depend on a remote Keycloak instance and a companion "User Management
Service", configured in `.env`:

```
KEYCLOAK_BASE_URL=http://10.22.12.250:9090
USER_MANAGEMENT_API_URL=http://10.22.12.250:8800
```

These are private (`10.x`) addresses — only reachable from inside whatever network
they live on (e.g. a university LAN/VPN), not from the open internet. **The server
you deploy to must be able to reach both addresses directly.** Before doing anything
else, SSH into the target server and check:

```bash
curl -sS -o /dev/null -w "%{http_code}\n" http://10.22.12.250:9090/realms/dips_services
curl -sS -o /dev/null -w "%{http_code}\n" http://10.22.12.250:8800/docs
```

Both should return an HTTP status (200/404 is fine — anything is better than a
timeout/connection-refused). If they time out, nobody will be able to log in once
deployed, and there's nothing further in this guide that fixes that — you'd need the
server on the right network/VPN first.

## 1. Prerequisites

- A server with [Docker Engine](https://docs.docker.com/engine/install/) installed
  (not Docker Desktop), reachable via SSH, **on the same network as the Keycloak
  host above**.
- A domain name, with DNS already pointed at the server's IP (an `A` record for the
  domain itself, plus whatever subdomains you plan to use — see step 4).
- This repo cloned (or rsynced) onto the server, or built as Docker images and pushed
  to a registry the server can pull from.

## 2. One-time Traefik setup (skip if Traefik is already running on this server)

Traefik is the reverse proxy that terminates HTTPS and routes `api.yourdomain.com` /
`dashboard.yourdomain.com` to the right container. This only needs to be done once
per server, even if you later deploy other stacks alongside RepuLink.

```bash
# On the server:
mkdir -p /root/code/traefik-public/
```

From your local machine, copy the Traefik compose file over:

```bash
rsync -a docker-compose.traefik.yml root@your-server:/root/code/traefik-public/
```

Back on the server, create the shared Docker network and set the required env vars:

```bash
docker network create traefik-public

export USERNAME=admin
export PASSWORD=<choose a real password>
export HASHED_PASSWORD=$(openssl passwd -apr1 $PASSWORD)
export DOMAIN=yourdomain.com
export EMAIL=you@yourdomain.com   # used for Let's Encrypt — can't be @example.com

cd /root/code/traefik-public/
docker compose -f docker-compose.traefik.yml up -d
```

## 3. Configure `.env` for this deployment

Copy `.env` to the server (or edit it there) and change the following. **Do not**
touch the `KEYCLOAK_*` / `USER_MANAGEMENT_*` block — those stay exactly as they are.

| Variable | Current (dev) value | Set it to |
|---|---|---|
| `ENVIRONMENT` | `local` | `production` (or `staging`) |
| `DOMAIN` | `localhost` | your real domain, e.g. `repulink.example.com` |
| `FRONTEND_HOST` | `http://localhost:5173` | `https://dashboard.<DOMAIN>` |
| `STACK_NAME` | `repulink-tool` | fine as-is, or differentiate staging/production |
| `BACKEND_CORS_ORIGINS` | localhost origins | `https://dashboard.<DOMAIN>` |
| `SECRET_KEY` | `password` | a real secret — see below |
| `FIRST_SUPERUSER_PASSWORD` | `password` | a real password |
| `POSTGRES_PASSWORD` | `password` | a real password |

Generate real secrets with:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Run that twice — once for `SECRET_KEY`, once for `POSTGRES_PASSWORD` (and again for
`FIRST_SUPERUSER_PASSWORD` if you want it random rather than memorable).

`FIRST_SUPERUSER` (`wenbo.wu@soton.ac.uk`) is the locally-seeded admin row used as a
fallback — it has no real login since credentials live in Keycloak, not here. Leave
it as-is unless you want a different placeholder email.

## 4. Deploy

From the directory containing `docker-compose.yml` on the server, with the `.env`
above in place:

```bash
docker compose -f docker-compose.yml build
docker compose -f docker-compose.yml up -d
```

Note the explicit `-f docker-compose.yml` — this skips `docker-compose.override.yml`,
which is dev-only (live-reload, exposed dev ports, mailcatcher, etc.) and must not run
in production.

This brings up: `db` (Postgres), `prestart` (runs Alembic migrations + seeds the
superuser, then exits), `backend`, `frontend`, and `adminer`. Traefik picks up the
routing labels automatically — no extra Traefik config needed per-deploy.

### What happens automatically

- **Migrations**: the `prestart` container runs `alembic upgrade heads` every time
  you deploy. New migrations (e.g. the reputation engine's tables) apply themselves;
  you don't run anything manually.
- **Seed data**: `prestart` also seeds the superuser row if missing. It will *not*
  recreate the `alice/bob/carol/david` demo users in their own right — those are part
  of `initial_data.py` and reseed on every restart if deleted; harmless, but worth
  knowing if you've cleaned them up before and they reappear.

## 5. Verify

```bash
curl -sS https://api.<DOMAIN>/api/v1/utils/health-check/
```

Then open `https://dashboard.<DOMAIN>` in a browser and confirm signup/login actually
works end-to-end — this is the real test of the Keycloak reachability check from
step 0.

## 6. Redeploying after code changes

There is no live bind-mount in production (by design — the override file with
hot-reload is dev-only). Every code change requires a rebuild:

```bash
docker compose -f docker-compose.yml build backend frontend
docker compose -f docker-compose.yml up -d backend frontend
```

## 7. Backups

The only persistent state RepuLink-Tool owns locally is the Postgres volume
(`app-db-data`) — everything else (user identity, credentials) lives in the remote
Keycloak/Mongo service. Back up the volume regularly:

```bash
docker compose exec db pg_dump -U postgres app > backup-$(date +%F).sql
```

## 8. Continuous Deployment

There's no GitHub Actions CD configured for this fork (the `.github/workflows`
directory referenced by the generic template's deployment docs doesn't exist here).
Deployment today is the manual `docker compose build && up -d` flow above. If you
want automated deploys later, `deployment.md`'s "Continuous Deployment" section is a
reasonable starting point to adapt.
