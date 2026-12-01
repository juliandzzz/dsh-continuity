/**
 * TypeScript declarations and loader for the unified native N-API SQLite engine (`crates/continuity`).
 *
 * @module dsh-continuity/native-engine
 */

import { readdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'

export function loadNativeModule(rootDir?: string): NativeContinuityEngineModule | undefined {
  const seen = new Set<string>()
  const errors: NativeModuleLoadError[] = []

  for (const c of nativeModuleCandidates(rootDir)) {
    if (seen.has(c)) continue
    seen.add(c)
    const cached = loadedModules.get(c)
    if (cached) {
      lastLoadErrors = errors
      return cached
    }
    try {
      const mod = require(c) as Partial<NativeContinuityEngineModule> | undefined
      if (mod?.NativeContinuityEngine) {
        const typed = mod as NativeContinuityEngineModule
        loadedModules.set(c, typed)
        lastLoadErrors = errors
        return typed
      }
      errors.push({ path: c, message: 'missing NativeContinuityEngine export' })
    } catch (err) {
      errors.push({ path: c, message: err instanceof Error ? err.message : String(err) })
    }
  }
  lastLoadErrors = errors
  return undefined
}

export function getNativeModuleLoadErrors(): readonly NativeModuleLoadError[] {
  return lastLoadErrors
}

export function resolveNativeModuleCandidates(rootDir?: string): string[] {
  return [...new Set(nativeModuleCandidates(rootDir))]
}

export function platformBinaryNames(
  platform: NodeJS.Platform = process.platform,
  arch: string = process.arch,
): string[] {
  if (platform === 'darwin') {
    return [`continuity.darwin-${arch}.node`, 'continuity.darwin-universal.node']
  }
  if (platform === 'win32') {
    return [`continuity.win32-${arch}-msvc.node`, `continuity.win32-${arch}-gnu.node`]
  }
  if (platform === 'linux') {
    return [`continuity.linux-${arch}-gnu.node`, `continuity.linux-${arch}-musl.node`]
  }
  return [`continuity.${platform}-${arch}.node`]
}

export function findNodeFiles(dir: string): string[] {
  try {
    return readdirSync(dir)
      .filter(f => f.endsWith('.node'))
      .sort()
      .map(f => resolve(dir, f))
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code
    if (code === 'ENOENT' || code === 'ENOTDIR') return []
    throw error
  }
}

export interface NativeModuleLoadError {
  readonly path: string
  readonly message: string
}

export interface NativeHistoryItem {
  readonly item_id: string
  readonly agent_name: string
  readonly role: string
  readonly tool_name?: string | null
  readonly call_id?: string | null
  readonly result_item?: string | null
  readonly content: string
  readonly created_at: number
  readonly item_type: string
  readonly seq: number
  readonly truncated: boolean
  readonly error?: string | null
  readonly source?: string | null
}

export interface NativeHistorySearchMatch extends NativeHistoryItem {
  readonly snippet?: string
  readonly score?: number
}

export interface NativeHistoryLogState {
  readonly path: string
  readonly scanned_bytes: number
}

export interface NativeHistoryFrameRange {
  readonly byte_start: number
  readonly byte_end: number
}

export interface NativeHistoryFrame {
  readonly firstSeq: number
  readonly lastSeq: number
  readonly byteStart: number
  readonly byteEnd: number
}

export interface NativeHistoryRecordEvent {
  readonly seq: number
  readonly createdAt: number
  readonly itemType: 'user/message' | 'assistant/message' | 'tool/call' | 'tool/result' | 'compaction/summary'
  readonly content: string
  readonly toolName?: string | null
  readonly callId?: string | null
  readonly resultItem?: string | null
  readonly error?: string | null
  readonly source?: string | null
}

export interface NativeIndexStatus {
  readonly schema_version: number
  readonly items: number
  readonly prose_items: number
  readonly orphan_calls: number
  readonly dangling_result_seq: number
  readonly orphan_locators: number
}

export interface NativeIndexRepair {
  readonly orphan_calls: number
  readonly dangling_result_seq: number
  readonly orphan_locators: number
}

export interface NativeNoteSummary {
  readonly id: string
  readonly title: string
  readonly category: string
  readonly updated_at: number
}

export interface NativeNoteDetail {
  readonly id: string
  readonly category: string
  readonly title: string
  readonly body: string
  readonly metadata?: string | null
  readonly status: string
  readonly superseded_by?: string | null
  readonly wikilinks?: readonly string[]
  readonly created_at: number
  readonly updated_at: number
}

export interface NativeLinkedNote {
  readonly id: string
  readonly title: string
  readonly category: string
  readonly body: string
}

export interface NativeSearchHit {
  readonly id: string
  readonly title: string
  readonly content: string
  readonly score: number
  readonly source: string
  readonly wikilinks: readonly string[]
  readonly category?: string
  readonly linked_notes: readonly NativeLinkedNote[]
  readonly status: string
  readonly superseded_by?: string
}

export interface NativeSearchResponse {
  readonly hits: readonly NativeSearchHit[]
  readonly linked_notes: readonly NativeLinkedNote[]
}

export interface NativeReflectResponse {
  readonly answer: string
  readonly termination: string
  readonly cited_notes: readonly string[]
  readonly evidence_count: number
  readonly routed_fast_path: boolean
}

export interface NativeViewSummary {
  readonly name: string
  readonly title: string
  readonly description: string
}

export interface NativeViewDetail {
  readonly name: string
  readonly title: string
  readonly markdown: string
  readonly note_count: number
}

export interface NativeAwarenessManifest {
  readonly groups: readonly {
    readonly name: string
    readonly note_count: number
    readonly sample_titles: readonly string[]
  }[]
  readonly total_active_notes: number
  readonly total_digests: number
  readonly markdown: string
}

export interface NativeHealthReport {
  readonly status: string
  readonly dbPath: string
  readonly dbSizeBytes: number
  readonly retrieval: 'hybrid' | 'lexical'
  readonly denseConfigured: boolean
  readonly denseReady: boolean
  readonly activeNotes: number
  readonly dailyNotes: number
  readonly digestNotes: number
  readonly unconsolidatedDailyCount: number
  readonly history: NativeIndexStatus
}

export interface NativeDreamPackage {
  readonly domain: string
  readonly notes: readonly NativeNoteDetail[]
}

export interface NativeDreamPackagesResult {
  readonly scannedDailyCount: number
  readonly totalUnconsolidated: number
  readonly packages: readonly NativeDreamPackage[]
}

export interface NativeDreamAction {
  readonly op: 'create' | 'corroborate' | 'refine' | 'correct'
  readonly target_id: string
  readonly title: string
  readonly category?: string
  readonly summary?: string
  readonly body: string
  readonly rationale?: string
  readonly source_daily_ids: readonly string[]
  readonly supersedes?: readonly string[]
  readonly metadata?: string
}

export interface NativeDreamCommitReport {
  readonly actions_executed: number
  readonly actions_failed: number
  readonly written_note_ids: readonly string[]
  readonly consolidated_daily_ids: readonly string[]
  readonly errors: readonly string[]
}

export interface NativeMigrationStats {
  readonly totalNotes: number
  readonly alreadyStaged: number
  readonly newlyEmbedded: number
  readonly batchesSent: number
  readonly elapsedMs: number
}

export interface NativeEngineOptions {
  readonly voyageApiKey?: string
  readonly directDbPath?: boolean
}

export interface NativeHistoryRenderItem {
  readonly item?: string
  readonly seq?: number
  readonly type?: string
  readonly role?: string
  readonly tool_name?: string
  readonly call_id?: string
  readonly result_item?: string
  readonly text?: string
  readonly truncated?: boolean
  readonly error?: string
  readonly source?: string
  readonly score?: number
}

export interface NativeHistoryEngine {
  recordHistoryItems(
    scope: string,
    maxItemChars: number,
    events: readonly NativeHistoryRecordEvent[],
  ): Promise<void> | void
  listHistoryItems(
    scope: string,
    role: string | null,
    toolName: string | null,
    limit: number,
    recentFirst: boolean,
  ): NativeHistoryItem[]
  getHistoryItem(scope: string, itemId: string): NativeHistoryItem | null
  renderHistoryItems(items: readonly NativeHistoryRenderItem[], maxChars: number): string
  renderHistoryReadItem(item: NativeHistoryRenderItem): string
  historyLogState(scope: string): NativeHistoryLogState | null
  historyFrameRange(scope: string, seq: number): NativeHistoryFrameRange | null
  recordHistoryFrames(
    scope: string,
    path: string,
    scannedBytes: number,
    frames: readonly NativeHistoryFrame[],
    reset: boolean,
  ): void
  searchHistory(
    scope: string,
    query: string,
    role: string | null,
    toolName: string | null,
    limit: number,
    recentFirst: boolean,
  ): NativeHistorySearchMatch[]
  pruneHistory(cutoffTs: number): number
  indexStatus(): NativeIndexStatus
  repairIndex(): NativeIndexRepair
  checkpoint(): void
}

export interface NativeContinuityEngineLike extends NativeHistoryEngine {
  close(): void
  setVoyageApiKey(apiKey?: string | null): void
  getRuntimeState(key: string): string | null
  setRuntimeState(key: string, value: string): void
  health(): NativeHealthReport
  resetHistoryTables(): void
  listNotes(category?: string | null): NativeNoteSummary[]
  getNote(id: string): NativeNoteDetail | null
  putNote(
    id: string,
    title: string | null,
    body: string,
    category: string | null,
    metadata: string | null,
  ): Promise<{ readonly ok: boolean; readonly id: string; readonly wikilinks: readonly string[] }>
  createDigestNote(id: string, title: string | null, body: string): Promise<void>
  editNote(id: string, title: string | null, body: string): Promise<boolean>
  deleteNote(id: string): boolean
  upsertDailyNote(input: {
    readonly date: string
    readonly topic: string
    readonly title: string
    readonly summary: string
    readonly facts: readonly string[]
    readonly wikilinks: readonly string[]
    readonly session_id: string
    readonly turn: number
  }): Promise<{ readonly id: string; readonly title: string; readonly embedded: boolean }>
  searchMemory(params: {
    readonly query: string
    readonly limit?: number
    readonly minScore?: number
    readonly intent?: 'current' | 'historical' | 'both'
    readonly retrieval?: {
      readonly rrf_k?: number
      readonly candidate_limit?: number
      readonly rerank?: boolean
      readonly rerank_candidate_limit?: number
      readonly dense_min_similarity?: number
    }
  }): Promise<NativeSearchResponse>
  reflectMemory(
    query: string,
    retrieval?: Record<string, unknown> | null,
    reflect?: Record<string, unknown> | null,
  ): Promise<NativeReflectResponse>
  listViews(): { readonly views: readonly NativeViewSummary[] }
  getView(name: string): NativeViewDetail | null
  getAwareness(): NativeAwarenessManifest
  selectDreamPackages(params?: {
    readonly forceAll?: boolean
    readonly batchSize?: number
    readonly offset?: number
    readonly maxDomains?: number
    readonly clusterEps?: number
  }): Promise<NativeDreamPackagesResult>
  findDreamTargets(query: string, limit?: number | null): Promise<NativeNoteDetail[]>
  applyDreamCommit(commit: {
    readonly actions: readonly NativeDreamAction[]
    readonly consolidated_source_ids: readonly string[]
  }): Promise<NativeDreamCommitReport>
  migrateEmbeddings(batchSize?: number | null, backupPath?: string | null): Promise<NativeMigrationStats>
}

export interface NativeContinuityEngineModule {
  NativeContinuityEngine: new (rootOrDbPath: string, options?: NativeEngineOptions) => NativeContinuityEngineLike
}

const require = createRequire(import.meta.url)
const loadedModules = new Map<string, NativeContinuityEngineModule>()
let lastLoadErrors: readonly NativeModuleLoadError[] = []

function* nativeModuleCandidates(rootDir?: string): Generator<string> {
  const envEngine = process.env.DSH_CONTINUITY_ENGINE
  const base = import.meta.dirname ?? process.cwd()
  if (envEngine) yield resolve(envEngine)

  for (const name of platformBinaryNames()) {
    yield resolve(base, '../lib', name)
  }
  yield resolve(base, '../lib/continuity.node')
  for (const c of findNodeFiles(resolve(base, '../crates/continuity/'))) {
    yield c
  }

  if (rootDir) yield resolve(rootDir, 'continuity.node')
}
