# RepuLink-Tool

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/frontend-React%2019-61DAFB.svg)](https://react.dev)
[![Docker](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED.svg)](DEPLOYMENT.md)

RepuLink-Tool is a full-stack reference implementation of **RepuLink**, a two-layer
trust and reputation model that combines interaction feedback with social
endorsements to compute accountable, explainable reputation scores — including
backward-propagated accountability for endorsers of misbehaving nodes.

It's a portable, working demo of the model described in:

> Wenbo Wu and George Konstantinidis, **"Enforcing Trust Accountability with
> Backward Propagation"**, KDD '26. [`paper/RepuLink.pdf`](paper/RepuLink.pdf)

## What it does

- **Interactions** — users connect, exchange a request/response, and rate completed
  interactions (-5 to +5).
- **Endorsements** — users vouch for one another with a confidence score, forming a
  social trust graph independent of direct interaction history.
- **Local trust score** — a pairwise trust score between any two users, computed
  directly from one user's own ratings of another (paper Eq. 2).
- **Global reputation** — a single network-wide score per user, computed by
  propagating trust through both the interaction and endorsement layers, with
  Backward Endorsement Penalty/Reward Propagation (BEPP/BERP) holding endorsers
  accountable for who they vouch for. Recomputes automatically after every rating
  or endorsement, with a visible history/trend per user.
- **Trust Network graph** — an interactive, per-user view of everyone they've rated,
  visualized as a graph (node color = trust score, node size = interaction volume).
- **Identity via Keycloak** — authentication, signup, and password management are
  delegated to an external Keycloak realm and a companion user-management service,
  rather than RepuLink owning passwords itself.

## Tech stack

| | |
|---|---|
| **Backend** | [FastAPI](https://fastapi.tiangolo.com), [SQLModel](https://sqlmodel.tiangolo.com) (Pydantic + SQLAlchemy), PostgreSQL, Alembic, PyJWT |
| **Frontend** | React 19, [TanStack Router](https://tanstack.com/router) / [Query](https://tanstack.com/query), Tailwind CSS, shadcn/ui, [React Flow](https://reactflow.dev) (trust graph), [Recharts](https://recharts.org) (reputation trend) |
| **Identity** | Keycloak (OIDC), external user-management service |
| **Infra** | Docker Compose, Traefik (HTTPS in production) |

## Quickstart (local development)

Requires Docker and an `.env` file (see [`.env`](.env) for the full list of
variables — note `KEYCLOAK_BASE_URL` / `USER_MANAGEMENT_API_URL` must point to a
reachable Keycloak + user-management instance for login/signup to work at all).

```bash
docker compose watch
```

This starts Postgres, runs migrations, and brings up the backend (with hot reload)
and frontend. Once running:

- Frontend: http://localhost:5173
- Backend API docs: http://localhost:8000/docs
- Adminer (DB UI): http://localhost:8080

See [`development.md`](development.md) for the full local dev workflow (tests,
linting, regenerating the frontend's API client, etc.).

## Deploying to a server

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for a step-by-step guide covering Traefik,
HTTPS, production environment variables, and — importantly — the Keycloak network
reachability requirement that will silently break login if missed.

## Using RepuLink

See [`USER_GUIDE.md`](USER_GUIDE.md) for a plain-language walkthrough of the app:
signing up, sending interactions, endorsing other users, reading your reputation
trend, and exploring your personal trust network graph.

## Project structure

```
backend/    FastAPI app, SQLModel models, Alembic migrations, the reputation engine
frontend/   React app (TanStack Router file-based routes, shadcn/ui components)
paper/      The RepuLink paper this tool implements
scripts/    Build/deploy/test helper scripts
```

## License

[MIT](LICENSE) © Wenbo Wu

## Security

See [`SECURITY.md`](SECURITY.md) for how to report a vulnerability.
