# TENSORIX Security Threat Model (Local Backend)

1. **Network Exposure:** Defaults to loopback (`127.0.0.1:8000`). Public exposure is disabled by default.
2. **Authentication:** All non-health endpoints require `Authorization: Bearer <token>` compared via `hmac.compare_digest`. Tokens are generated with `secrets.token_urlsafe(32)` if `TENSORIX_API_TOKEN` is unset and are never logged or returned by API endpoints.
3. **DNS Rebinding / CSRF:** `Host` and `Origin` headers are strictly validated against allowlists. Unrestricted wildcard CORS is disabled.
4. **Path Traversal & Arbitrary File Read:** Clients can only supply IDs matching `^[a-zA-Z0-9_-]{1,64}$`. Artifact downloads are restricted to allowlisted filenames (`model.json`, `weights.npz`) resolved strictly inside the model root.
5. **Unsafe Deserialization / Code Execution:** No `pickle`, `eval`, `exec`, or dynamic imports from metadata. Model and dataset archives always use `allow_pickle=False`. Only allowlisted built-in layer types are constructed.
6. **Resource Exhaustion (DoS):** Bounded limits enforced on request body (`5 MiB`), dataset rows (`10,000`), features (`1,024`), epochs (`500`), batch size (`1,024`), parameters (`5,000,000`), artifact size (`128 MiB`), concurrent jobs (`1`), queue depth (`8`), and SSE buffer (`500` events).
7. **Interrupted Job Integrity:** On server restart, any job left `queued`/`running` in SQLite is transitioned to `failed`, preventing interrupted jobs from appearing completed.
8. **Sensitive Data Leakage:** Structured errors never expose environment variables, credentials, stack traces, or host filesystem paths.
9. **Phase 11A Dependency & Secret Audit:** Source scan across `tensorix/`, `server/`, and `web/src/` found **0** accidental credentials or keys. `npm --prefix web audit --omit=dev` reported **0 critical, 0 high, and 1 moderate** advisory (`echarts <6.1.0`, `GHSA-fgmj-fm8m-jvvx`, XSS; fix requires breaking major upgrade `echarts@6.1.0` and was not force-upgraded). `pip-audit` is not installed in `.venv` and should be run in CI/release environments.
