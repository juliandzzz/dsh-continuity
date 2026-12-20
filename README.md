# dsh-continuity

Handoff-based context compaction, lossless session history search, and ReMe-inspired long-term memory for DeepSeek Harness (DSH).

## Why dsh-continuity?

### 1. Preventing Compaction Information Loss and Task Drift

Conventional coding-agent compaction compresses an entire conversation into a single lossy summary. Over long, multi-step engineering sessions, repeated summarization drops exact file/symbol anchors, settled dead ends, and subtle user constraints—leading to silent information loss, summary feedback loops, and gradual task drift.

`dsh-continuity` replaces lossy one-shot summaries with two complementary mechanisms:

- **Structured Cold-Start Handoff (`<rootDir>/handoffs/<scope>.md`)**: Created automatically when a session starts. The plugin deterministically appends incoming human user messages and parent-agent delegations verbatim under `## User Requirements (Verbatim)` (preventing transcription errors or omissions), while the active agent maintains the mutable cold-start brief above (`Context & Goal`, `Anchors & Live State`, `Settled Decisions & Dead Ends`, `Next Steps`) directly inside the main loop (with full prompt prefix-cache reuse) and prunes obsolete verbatim entries when no longer needed. When compaction cuts the context window, the surface is replaced with a lightweight pointer to the handoff file rather than an ever-decaying recursive summary.
- **Lossless On-Demand Session History (`history` tool)**: Every informative event across the current session and its ancestors is indexed in SQLite (`continuity.db`) and hydrated on demand from DSH's durable session logs (`.jsonl.zstd` or SQLite store). The handoff can stay short and focused on remaining work because exact past commands, diffs, error outputs, and user messages remain verbatim-searchable whenever needed.

### 2. ReMe-Inspired Long-Term Memory

Cross-session memory in `dsh-continuity` adapts the **[ReMe](https://github.com/agentscope-ai/ReMe)** (*Remember Me, Refine Me*, AgentScope) agent-memory architecture into a self-contained, in-process DSH plugin:

- **Capture vs. Consolidation Separation**: Low-overhead post-turn extraction (`memory-extract`) captures durable findings into daily working notes (`daily/YYYY-MM-DD/<topic>`) via a single prefix-cached call that always reuses the active session's exact model and request parameters. Heavier **Dream consolidation** runs offline (on schedule or on demand), clustering unconsolidated daily notes and refining them through a two-phase extract-and-integrate pipeline into three durable digest buckets (`digest/wiki/*`, `digest/procedure/*`, `digest/personal/*`) with explicit supersession/temporal-validity tracking.
- **Hybrid Retrieval & Deterministic Projections**: Combines CJK-aware FTS5 BM25, optional Voyage dense embeddings with RRF fusion and reranking, wikilink-neighbor graph expansion, bounded multi-hop reflection (`expand`), once-per-window awareness cues, and 4 deterministic navigation views (`architecture`, `concepts`, `conventions`, `decisions`).

### 3. Single-Process, Prefix-Cache-First Runtime

Everything runs in-process inside the DSH Host (plus a native WebUI Client bundle) backed by a single WAL SQLite database (`<rootDir>/continuity.db`) owned by one Rust N-API crate (`crates/continuity`). Aside from offline Dream consolidation, every model interaction—automatic compaction, manual `/compact`, and post-turn memory extraction—is designed to preserve and reuse the session's warm KV prefix cache.

## Capabilities

1. **Handoff Compaction & Token Budget** (`src/compaction/`):
   - **Automatic (write-then-cut)**: Tracks provider-reported prompt pressure with a passive 5% context gauge. At `tokenBudget.thresholdRatio`, injects a single `<system-reminder>` so the agent updates `<rootDir>/handoffs/<scope>.md` in the main loop (full prefix-cache hit); the next step cuts mechanically from disk.
   - **Manual `/compact`**:
     - `/compact` — synthesizes an updated handoff via one warm-prefix-cached `ctx.llm` call, cuts the window cleanly, and stays `idle`.
     - `/compact <user message>` (supports attachments) — tailors the handoff specifically to the upcoming user message, cuts the window, and immediately dispatches that message to start the next turn.
     - `/compact --now` — cuts immediately from whatever handoff is on disk with zero model calls.
2. **Session History Search (`history` tool)** (`src/history/`):
   - Indexes informative session events into `continuity.db` (skipping regenerated boilerplate) and hydrates full payloads on demand from DSH V4 `.jsonl.zstd` logs or SQLite session stores.
3. **Long-Term Memory & Dream Consolidation (`memory` tool)** (`src/memory/`, `src/client/`):
   - **Post-turn extraction**: Single prefix-cached `ctx.llm` call after completed turns writes durable daily cards (`daily/YYYY-MM-DD/<topic>`).
   - **Dream consolidation**: Clusters unconsolidated daily cards (DBSCAN over Voyage embeddings when configured, domain fallback otherwise) and synthesizes `digest/wiki/*`, `digest/procedure/*`, and `digest/personal/*` notes via structured tool calls (`submit_memory_units` / `submit_dream_action`). Daily runs trigger on the first user message at or after `dream.dailyTime`.
   - **Hybrid retrieval & projections**: CJK-aware FTS5 BM25 + optional Voyage dense vectors (`voyage-4-large` / `voyage-4-lite`) fused via RRF with optional reranking (`rerank-2.5-lite`), graceful lexical fallback when `VOYAGE_API_KEY` is absent, once-per-window awareness injection, and 4 deterministic views (`architecture`, `concepts`, `conventions`, `decisions`).
   - **WebUI workspace**: Sidebar **Memory** view (all 8 DSH locales) with **Organize** (run/cancel Dream, schedule, custom batch options) and **Settings** (live `.volatile()` config, Dream model route, Voyage key, index maintenance).

## Configuration

Edit live in DSH WebUI (**Memory -> Settings**) or via profile config (`cordis.patch.yml`). Mount local builds with a `file://` URL so Loader applies `.volatile()` edits in-place without restarting the plugin.

- `rootDir`: Plugin data directory (default `~/.dsh/continuity`).
- `record`: `enabled`, `maxItemChars`, `retentionDays`.
- `history`: `enabled`.
- `tokenBudget`: `enabled`, `thresholdRatio` (`0.01..0.99`, default `0.8`).
- `limits`: `historyItems`, `maxHistoryItems`, `historyCharsPerItem`.
- `memory`: `enabled`, `autoMemoryEnabled`, `language` (`en` | `zh` | `none`), `searchLimit`, `dreamModel` (`{ provider, model, reasoningEffort }`; Dream defaults to `ctx.agentDefaultModel`, while post-turn extraction always reuses the active session's model and request parameters).
- `retrieval`: `rrfK`, `candidateLimit`, `rerank`, `rerankCandidateLimit`, `denseMinSimilarity` (`0..1`).
- `reflect`: `maxExpansionPasses`, `initialSearchLimit`.
- `dream`: `dailyEnabled`, `dailyTime` (`HH:MM`, local wall clock), `domainConcurrency` (`1..32`), `requestsPerMinute`, `clusterEps` (`0.01..1`), `defaultBatchSize`, `maxUnits`.

Optional Voyage AI credential (`VOYAGE_API_KEY`) is stored in DSH `ctx.credentials` and synced live on `credentials/reference-updated`.

## Development & Verification

```bash
pnpm run build          # Rust N-API addon + Host TS + WebUI Client bundle
pnpm run build:napi     # crates/continuity -> lib/continuity.node (requires DSH restart)
pnpm run build:ts       # src/ -> lib/ (HMR-reloads automatically when dsh-hmr watches lib/)
pnpm run build:client   # src/client/ -> lib/client.js (refresh browser)

cargo test --workspace  # Rust unit & integration tests
pnpm run test           # Build + packaging hygiene + Vitest suite
pnpm run check          # oxlint + type-aware lint + oxfmt --check + tsrs typecheck
```

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the single cold-start map of entrypoints, module ownership, subsystem state machines, RPC contract, and core invariants.

## License

MIT + NO CLAUDE License (`MITNC-1.0`). See [LICENSE](LICENSE).
