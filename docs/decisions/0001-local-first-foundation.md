# 0001: Local-first foundation

- **Status:** accepted
- **Date:** 2026-12-26

## Context

Ballet Lab 2.0 is a new single-user app that runs on an M1 MacBook Air with 8 GB of RAM and handles
private video. The implementation plan sets the stack and rules out cloud infrastructure until
there is a local release.

## Decision

- **Monorepo** with a FastAPI backend and a React, TypeScript and Vite frontend.
- **Conda environment `balletlab`** with Python 3.11, replacing the venv in the plan at the owner's
  request. `environment.yml` pins direct dependencies; `package-lock.json` pins all frontend ones.
- **Loopback only.** The bind address is a constant, not a setting. The API also rejects
  non-local Host headers, which blocks DNS rebinding.
- **Same-origin API access** through the Vite proxy, so CORS stays off.
- **Ports 8010 and 5183**, because Docker was using 8000 and 5173 on the development machine.
  One optional `.env` configures both servers.
- **oxlint** for frontend linting, because typescript-eslint does not support TypeScript 7 yet.
- **Only Phase 0 code.** Later modules and dependencies arrive with the tickets that need them.

## Alternatives considered

- CORS for the frontend origin: works, but opens access that development does not need.
- Vite's `react-ts` template: adds demo content that would be removed.

## Consequences

- The proxy exists only in development. The local release must choose how to serve the built
  frontend, for example from FastAPI.
- Indirect Python dependencies are not locked. Revisit when ML packages arrive in Phase 1.
- WebSockets need their own origin check, because browsers do not apply CORS to them.
