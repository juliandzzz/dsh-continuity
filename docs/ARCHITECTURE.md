# Architecture

Path-anchored cold-start map of `dsh-continuity`: entrypoints, module ownership, subsystem contracts, and invariants.

## Topology

All Host logic runs inside the DSH process with a strict one-way `TypeScript -> Rust` N-API boundary (zero reverse callbacks into JS):

```text
DSH WebUI Browser (lib/client.js)
  │  ctx.connection.rpc.call('/continuity', ...)
  ▼
DSH Host Plugin (lib/index.js — src/index.ts)
  ├── Config (Schemastery + .volatile()) -> ctx.settings.update / ctx.credentials
  ├── Compaction (src/compaction/): write-then-cut token budget + manual /compact
  ├── History (src/history/): event recorder + on-demand V4/SQLite log reader + history tool
  └── ContinuityMemoryService (src/memory/)
        ├── Post-turn extractor (prefix-cached ctx.llm.stream)
        ├── DreamRunner (structured tool calls via ctx.llm.stream + RPM limiter + AbortController)
        ├── DreamScheduler (first user message at/after local dailyTime)
        ├── memory tool (search / expand / browse) + awareness projection
        └── /continuity owner-only RPC handler
  │  N-API (one-way)
  ▼
Rust Native Engine (crates/continuity -> lib/continuity.node)
  ├── retrieval/   leaf primitives: CJK segmentation, SIMD cosine, Voyage HTTP client
  ├── db/          WAL SQLite (<rootDir>/continuity.db), schema_meta, runtime_state
  ├── history/     6 history index tables, FTS, rendering, prune/repair/resetHistoryTables
  ├── memory/      notes CRUD, CJK-FTS5, wikilinks, vector cache, atomic embedding migration
  └── projections/ policy, multi-hop reflect, 4 deterministic views, awareness, DBSCAN clustering
```

## Module Map

| Path | Owns |
| --- | --- |
| `src/index.ts` | Cordis plugin entrypoint (`name`, `inject`, `Config`, `apply`), mounts history, compaction, `ContinuityMemoryService`, RPC, credential sync, and 24h maintenance. |
| `src/config.ts` | Schemastery `Config` (with `.volatile()` bounds/patterns), `resolveConfig`, `readVolatile`, `parseDailyTime`. |
| `src/native-engine.ts` | Unified N-API native engine loader and typed boundary declarations shared across `history/`, `memory/`, and `src/index.ts`. |
| `src/compaction/compaction.ts`, `compact-engine.ts`, `compact-command.ts` | Session-start handoff wiring (`mountCompaction`), mechanical cut (`compactSession`), warm-prefix manual `/compact` synthesis + next-message dispatch, HMR-safe per-agent command lifecycle. |
| `src/compaction/token-budget.ts` | Passive 5% context gauge (starting at 10%) and automatic write-then-cut arm/wait/fallback/forced-cut loop on `agent/pre-step`. |
| `src/compaction/handoff.ts` | Session-start creation, automatic verbatim user/parent-agent ingestion, and atomic read/write/prune for `<rootDir>/handoffs/<scope>.md`. |
| `src/compaction/handoff-prompt.ts` | System-prompt section (`continuity:handoff`) defining the 5-section cold-start handoff format. |
| `src/compaction/checkpoint-history.ts` | Deterministic `HISTORY INDEX` pointer renderer for delivered compaction windows. |
| `src/compaction/state.ts` | Encapsulated per-session transient boundary state (`CompactionBudgetState`: armed cycle, failed-cut sample keys, notified gauge buckets). |
| `src/compaction/compaction-projection.ts` | Session projection (`continuityCompaction`) tracking `modelSelection`, compacted window metadata, durable compaction/usage causality (`lastCompactionSeq`, `lastUsageSeq`), and session `loadedSkills`. |
| `src/history/` | `recorder.ts`, `log-reader.ts`, `history-event.ts`, `history-tools.ts`, `private-state.ts`. |
| `src/memory/llm.ts`, `json-repair.ts` | Shared `ctx.llm.stream` runner (`streamBlocks`, `completeWithStructuredTool`), JSON extraction/repair, model catalog listing, route resolution, RPM limiter. |
| `src/memory/extractor.ts` | Single prefix-cached post-turn extraction into `daily/YYYY-MM-DD/<topic>` cards. |
| `src/memory/dream.ts` | `DreamRunner` (`SUBMIT_MEMORY_UNITS_TOOL`, `SUBMIT_DREAM_ACTION_TOOL`), concurrent package pool, cancellation, and `DreamReport` persistence. |
| `src/memory/scheduler.ts` | `DreamScheduler`: triggers daily Dream at most once per day on the first user message at or after local `dream.dailyTime`. |
| `src/memory/service.ts` | `ContinuityMemoryService`: coordinates engine lifecycle, Voyage credentials (`VOYAGE_API_KEY`), extraction queue, Dream, and retrieval. |
| `src/memory/rpc.ts` | Owner-only `/continuity` Host RPC endpoints (`ctx.connection.rpc.handle`). |
| `src/memory/tools.ts`, `awareness.ts`, `guidance.ts` | Model-facing `memory` tool, once-per-window awareness injection, static memory guidance section. |
| `src/client/` | Browser WebUI bundle (`lib/client.js`): strongly typed locales, RPC client, shared UI primitives, and modular Organize / Settings / Maintenance tabs using host `react` and `--dsw-alias-*` tokens. |
| `crates/continuity/` | Single Rust N-API crate implementing `NativeContinuityEngine` over `<rootDir>/continuity.db`. |

## FR–DP Matrix & Coupling Boundaries

Strictly lower-triangular (decoupled DAG, verified at 0 diagnostics by `deslop`):

| Functional Requirement (FR) | `retrieval/` | `db/` | `history/` | `memory/` | `projections/` | `src/compaction/` | `src/memory/` | `src/client/` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FR1** Tokenization, SIMD cosine, Voyage HTTP (`crates/continuity/src/retrieval/`) | **X** | | | | | | | |
| **FR2** WAL SQLite lifecycle, `schema_meta`, `runtime_state` (`crates/continuity/src/db/`) | x | **X** | | | | | | |
| **FR3** History indexing, search & V4/SQLite hydration (`crates/continuity/src/history/`, `src/history/`) | | x | **X** | | | | | |
| **FR4** Notes CRUD, vector cache, hybrid search & embedding migration (`crates/continuity/src/memory/`) | x | x | | **X** | | | | |
| **FR5** Multi-hop reflect, 4 views, awareness & DBSCAN clustering (`crates/continuity/src/projections/`) | x | | | x | **X** | | | |
| **FR6** Handoff compaction & manual `/compact` (`src/compaction/`) | | | | | | **X** | | |
| **FR7** Post-turn extraction, Dream runner/scheduler, `memory` tool & `/continuity` RPC (`src/memory/`) | | | | x | x | | **X** | |
| **FR8** Multilingual WebUI Organize & Settings panels (`src/client/`) | | | | | | | x | **X** |

- **Composition roots**: `src/index.ts` (Host Cordis wiring) and `crates/continuity/src/lib.rs` (`NativeContinuityEngine` one-way N-API facade) wire DP1–DP7 without owning domain state or introducing back-edges.
- **Coupling invariants**: `crates/continuity/src/retrieval/` stays a pure leaf layer; `Db::conn` stays `pub(super)` inside `crates/continuity/src/memory/` (accessed only via `impl Db`); `src/compaction/`, `src/history/`, and `src/memory/` remain mutually independent.

## Subsystem Contracts

### 1. Handoff Compaction (`src/compaction/`)

- **Session-start creation & automatic verbatim ingestion (`compaction.ts`, `handoff.ts`)**: `session/created` initializes `<rootDir>/handoffs/<scope>.md` from the 4-heading skeleton if missing or empty (never overwriting an existing handoff on reload). Live `session/event` `user/message` events from human users (`source.kind === 'user'`) or a subagent's direct parent (`source.kind === 'agent-message'` with `senderSessionId === session.header.parentSession`, stripping relay wrapper and result-delivery boilerplate) are appended atomically under `## User Requirements (Verbatim)` (capped at 8,000 Unicode chars with a `history` item pointer). The model never transcribes new messages into that section and only prunes completed/obsolete entries. Plugin writes while armed advance `ArmedState.baselineMtimeMs` only when the model has not yet written a newer file, so steer messages never falsely trigger an early cut or erase a completed model edit.
- **Pointer-only replacement**: Compaction replaces everything after the system head with a pointer message (`[CONTEXT COMPACTED]`, required first step to read `<rootDir>/handoffs/<scope>.md`, History window index, and Host state). The handoff body is never inlined on the surface; its exact snapshot is recorded on `compaction/summary.summary` (canonical `ContentBlock[]` rendered by DSH's compaction preview sidebar and Trajectory).
- **Automatic write-then-cut (`token-budget.ts`)**: Uses only provider-reported `pressureTokens` (never local token estimates).
  - Below `floor(contextWindow * thresholdRatio)`: appends one passive `<system-reminder>` per 5% bucket starting at 10% (reset on any cut or disposal).
  - At threshold: arms the session (`baselineMtimeMs`) and injects one reminder directing the agent to finish all handoff edits in one step.
  - On subsequent pre-steps: cuts immediately with `handoffUpdated: true` once the file is non-empty and `mtimeMs > baselineMtimeMs`; sends one fallback nudge after 2 armed steps; forces a cut (`handoffUpdated: false`, adding a `WARNING` line to the pointer) after 5 armed steps or at 90% pressure. `turn/end` clears any pending arm; `cutAtPressure` prevents cutting the same settled pressure sample twice.
- **Manual `/compact` (`compaction.ts`)**:
  - Registered on each `agent.ctx` (shadowing any global `command-compact`), with disposers tracked on the plugin's own `commandCtx.effect` and existing agents attached via `ctx.get('agents')?.list()` so HMR unloads and reloads cleanly without leaking handlers.
  - `/compact` (no args): runs inside `agent.runMaintenance`, issues one warm-prefix-cached `ctx.llm.stream` call (`purpose: 'compaction'`, exact `surfaceMessages` + `tools` + `toolHistory` + `sessionId` + matching `header.config` controls) to produce the updated handoff, writes it atomically, cuts with `handoffUpdated: true`, and leaves the session `idle`.
  - `/compact <user message>` (with optional attachments): passes the upcoming user message and attachments into the warm-prefix-cached handoff prompt so the model retains only relevant prior context, cuts with `handoffUpdated: true`, and dispatches the message via `agent.followup(...)` immediately after `runMaintenance` exits.
  - `/compact --now`: skips the LLM and cuts mechanically from disk (`handoffUpdated: false`).
  - Any failure or abort during handoff synthesis leaves the disk handoff, session surface, and inbox untouched.
- **Transaction identity**: `compaction/start`, `compaction/summary`, `compaction/end`, and the replacement checkpoint's `source` share `compactionId` (and `sourceCommandId` for `/compact`). `CommandResult.sourceEventSeq` points to `compaction/summary.seq`.

### 2. Session History (`src/history/`)

- Records only informative events into 6 history tables inside `<rootDir>/continuity.db` (skipping harness notices and regenerated boilerplate).
- Hydrates full message payloads on demand from DSH V4 `.jsonl.zstd` logs (frame-indexed without full decompression) or `ctx.sessionPersistence.open(id, 'read')` for SQLite stores.
- `engine.resetHistoryTables()` clears only the 6 history tables; `continuity.db` is never deleted during rebuilds.

### 3. Long-Term Memory & Dream (`src/memory/`)

- **Post-turn extraction (`extractor.ts`)**: Triggered on top-level `turn/end` when `memory.enabled && memory.autoMemoryEnabled`; sends one prefix-cached `ctx.llm.stream` call (`purpose: 'memory-extract'`) reusing the active session's exact `requestHeader().config`, `tools`, `toolHistory`, and `sessionId`, and upserts non-skipped cards into `daily/YYYY-MM-DD/<topic>`.
- **Dream consolidation (`dream.ts`)**: Selects unconsolidated daily clusters via `engine.selectDreamPackages`, extracts durable units via `completeWithStructuredTool` (`submit_memory_units`), looks up candidate digests via `engine.findDreamTargets`, plans `create | corroborate | refine | correct` actions via `completeWithStructuredTool` (`submit_dream_action`), and commits atomically via `engine.applyDreamCommit`. Text-JSON fallback via `parseLlmJsonObject` remains active for non-tool models.
- **Scheduling (`scheduler.ts`)**: Never uses a background wall-clock timer; starts at most one Dream per local day when a user sends a message at or after `dream.dailyTime` and unconsolidated daily notes exist.
- **Retrieval & graceful degradation**: Hybrid CJK-FTS5 BM25 + Voyage dense cosine (SIMD) fused via RRF with optional Voyage rerank; missing `VOYAGE_API_KEY` runs cleanly in lexical FTS5 mode.

### 4. DSH Integration, RPC & Database

- **Live configuration**: `config.update` writes via `ctx.settings.update(entry.options.id, patch)` (falling back to `ctx.configEditor.edit` only when `settings` is absent). Profile entries must use a `file://` URL so Loader applies `.volatile()` updates in-place with zero plugin restart.
- **Credentials**: `VOYAGE_API_KEY` is resolved/written via `ctx.credentials` and re-synced to the live engine on both `ctx.inject(['credentials'])` and `credentials/reference-updated`.
- **Owner-only Host RPC (`/continuity`, `src/memory/rpc.ts`)**: All endpoints require `peer.principal.kind === 'owner'`: `status.get`, `dream.run` (reserves single Host slot and returns `{ runId }` immediately), `dream.cancel`, `dream.status`, `models.list`, `config.get`, `config.update` (safe even if a non-volatile reload disposes the old engine), `credentials.voyage.set`, `credentials.voyage.clear`, `maintenance.repairIndex`, `maintenance.rebuildHistory`, `maintenance.migrateEmbeddings`.
- **WebUI Client (`src/client/`)**: Emitted to `lib/client.js` as a `window.__ModuleLoader__.load({ id: 'dsh-continuity', ... })` bundle importing only host `react`, styled exclusively with `--dsw-alias-*` CSS tokens and localized via `ctx.locale` (`de`, `en`, `es`, `fr`, `ja`, `pt`, `ru`, `zh`).
- **Unified SQLite (`<rootDir>/continuity.db`)**: Opened with `WAL`, `busy_timeout = 5000`, `synchronous = NORMAL`, `foreign_keys = ON`. Versions live in `schema_meta`; operational state (`last_maintenance_ms`, `last_dream_at`, `last_dream_report`, embedding model identity) lives in `runtime_state`.
- **HMR boundaries**: Host TS (`pnpm run build:ts`) hot-reloads via `dsh-hmr`; WebUI client (`pnpm run build:client`) requires a browser refresh; Rust native addon (`crates/`) requires a process restart.
- **Packaging hygiene**: `test/hygiene/build-hygiene.test.mjs` asserts `pnpm pack --dry-run` contains zero stale artifacts.
