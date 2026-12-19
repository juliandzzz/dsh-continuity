/**
 * Unified Host memory service: owns `NativeContinuityEngine`, Voyage credential sync,
 * single-call post-turn extraction, Dream orchestration, and daily scheduling.
 *
 * @module dsh-continuity/memory/service
 */

import { credentialRef, type CredentialProvider, type CredentialRef } from '@deepseek-ai/dsh-credentials'
import type { LlmCallConfig } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import type { ModelRouteConfig, ResolvedConfig, RetrievalSettings } from '../config.js'
import type {
  NativeAwarenessManifest,
  NativeContinuityEngineLike,
  NativeHealthReport,
  NativeMigrationStats,
  NativeReflectResponse,
  NativeSearchResponse,
  NativeViewDetail,
  NativeViewSummary,
} from '../native-engine.js'
import {
  DreamRunner,
  RUNTIME_KEY_LAST_DREAM_AT,
  type DreamReport,
  type DreamRunParams,
  type DreamStatusSnapshot,
} from './dream.js'
import { extractDailyCardFromSession, isGeminiModel } from './extractor.js'
import { listSelectableModels, resolveModelRoute, type LlmCatalogLike, type LlmProviderOption } from './llm.js'
import { DreamScheduler, formatLocalDate, type DreamScheduleStatus } from './scheduler.js'

export const VOYAGE_CREDENTIAL_REF: CredentialRef = credentialRef('VOYAGE_API_KEY')

export type CredentialsServiceLike = Pick<CredentialProvider, 'resolve'> &
  Partial<Pick<CredentialProvider, 'describe' | 'set' | 'unset'>>

export interface TurnExtractionContext {
  readonly session: Session
  readonly callConfig?: Readonly<LlmCallConfig>
}

export interface ContinuityMemoryServiceDeps {
  readonly engine: NativeContinuityEngineLike
  readonly getConfig: () => ResolvedConfig
  readonly getLlm: () => LlmCatalogLike | undefined
  readonly getDefaultModel?: () => ModelRouteConfig | undefined
  readonly getCredentials: () => CredentialsServiceLike | undefined
  readonly logger?: { warn(msg: string): void; debug?(msg: string): void; info?(msg: string): void }
}

export class ContinuityMemoryService {
  private readonly deps: ContinuityMemoryServiceDeps
  private readonly dreamRunner: DreamRunner
  private readonly scheduler: DreamScheduler
  private readonly pendingExtractions = new Set<Promise<void>>()
  private readonly extractionControllers = new Set<AbortController>()
  private disposed = false

  constructor(deps: ContinuityMemoryServiceDeps) {
    this.deps = deps
    this.dreamRunner = new DreamRunner({
      engine: deps.engine,
      getLlm: deps.getLlm,
      getDreamSettings: () => deps.getConfig().dream,
      getDreamModel: () => deps.getConfig().dreamModel,
      ...(deps.getDefaultModel ? { getDefaultModel: deps.getDefaultModel } : {}),
      getLanguage: () => deps.getConfig().memoryLanguage,
      ...(deps.logger ? { logger: deps.logger } : {}),
    })
    this.scheduler = new DreamScheduler({
      getSettings: () => deps.getConfig().dream,
      getLastDreamAt: () => deps.engine.getRuntimeState(RUNTIME_KEY_LAST_DREAM_AT),
      getUnconsolidatedCount: () => deps.engine.health().unconsolidatedDailyCount,
      triggerDream: () => {
        if (!this.dreamRunner.isRunning()) {
          this.startDream()
        }
      },
      ...(deps.logger ? { logger: deps.logger } : {}),
    })
  }

  get engine(): NativeContinuityEngineLike {
    return this.deps.engine
  }

  isDisposed(): boolean {
    return this.disposed
  }

  /** Sync initial Voyage API key from DSH credentials (or ambient env) and start daily Dream scheduler. */
  async start(): Promise<void> {
    await this.syncVoyageCredential()
    if (!this.disposed) {
      this.scheduler.start()
    }
  }

  reconfigureSchedule(): void {
    this.scheduler.reconfigure()
  }

  onUserMessage(): boolean {
    if (this.disposed) return false
    if (!this.deps.getConfig().memoryEnabled) return false
    return this.scheduler.onUserMessage()
  }

  async syncVoyageCredential(): Promise<boolean> {
    const key = await this.resolveVoyageKey()
    if (this.disposed) return false
    this.deps.engine.setVoyageApiKey(key ?? null)
    return Boolean(key)
  }

  async describeVoyageCredential(): Promise<{
    readonly configured: boolean
    readonly source?: string
    readonly writable: boolean
  }> {
    const creds = this.deps.getCredentials()
    if (creds?.describe) {
      const info = await creds.describe(VOYAGE_CREDENTIAL_REF)
      return {
        configured: info.configured,
        ...(info.source ? { source: info.source } : {}),
        writable: Boolean(info.writable && creds.set),
      }
    }
    const key = await this.resolveVoyageKey()
    return { configured: Boolean(key), writable: Boolean(creds?.set) }
  }

  async setVoyageApiKey(apiKey: string): Promise<void> {
    const trimmed = apiKey.trim()
    if (!trimmed) throw new Error('Voyage API key cannot be empty')
    if (/[\s\r\n\t]/.test(trimmed)) {
      throw new Error('Voyage API key must not contain whitespace or tab characters (paste only the pa-... token)')
    }
    const creds = this.deps.getCredentials()
    if (!creds?.set) {
      throw new Error('DSH credentials service does not support writing secrets in this profile')
    }
    await creds.set(VOYAGE_CREDENTIAL_REF, trimmed)
    if (!this.disposed) this.deps.engine.setVoyageApiKey(trimmed)
  }

  async clearVoyageApiKey(): Promise<void> {
    const creds = this.deps.getCredentials()
    if (!creds?.unset) {
      throw new Error('DSH credentials service does not support removing secrets in this profile')
    }
    await creds.unset(VOYAGE_CREDENTIAL_REF)
    await this.syncVoyageCredential()
  }

  async search(query: string, limit?: number): Promise<NativeSearchResponse> {
    const cfg = this.deps.getConfig()
    return this.deps.engine.searchMemory({
      query,
      limit: limit ?? cfg.memorySearchLimit,
      minScore: 0,
      retrieval: toNativeRetrievalConfig(cfg.retrieval),
    })
  }

  async reflect(query: string): Promise<NativeReflectResponse> {
    const cfg = this.deps.getConfig()
    return this.deps.engine.reflectMemory(query, toNativeRetrievalConfig(cfg.retrieval), {
      max_expansion_passes: cfg.reflect.maxExpansionPasses,
      initial_search_limit: cfg.reflect.initialSearchLimit,
    })
  }

  listViews(): readonly NativeViewSummary[] {
    return this.deps.engine.listViews().views
  }

  getView(name: string): NativeViewDetail | null {
    return this.deps.engine.getView(name)
  }

  getAwareness(): NativeAwarenessManifest {
    return this.deps.engine.getAwareness()
  }

  async putNote(input: { id: string; title?: string; body: string; category?: string; metadata?: string }) {
    return this.deps.engine.putNote(
      input.id,
      input.title ?? null,
      input.body,
      input.category ?? 'digest',
      input.metadata ?? null,
    )
  }

  onTurnEnd(event: SessionEvent, context: TurnExtractionContext): void {
    if (this.disposed) return
    if (event.type !== 'turn/end') return
    const cfg = this.deps.getConfig()
    if (!cfg.memoryEnabled || !cfg.memoryAutoMemoryEnabled) return
    const { kind } = event.data.reason
    if (kind === 'aborted' || kind === 'error' || kind === 'interrupted' || kind === 'forked') return

    const callConfig = context.callConfig ?? context.session.requestHeader()?.config
    if (!callConfig) return
    if (isGeminiModel(callConfig.model) && !resolveModelRoute(cfg.extractModel)) return

    const turn = event.data.turn
    const controller = new AbortController()
    this.extractionControllers.add(controller)

    const job: Promise<void> = (async () => {
      const llm = this.deps.getLlm()
      if (!llm) return

      const outcome = await extractDailyCardFromSession({
        llm,
        session: context.session,
        callConfig,
        extractModel: cfg.extractModel,
        language: cfg.memoryLanguage,
        signal: controller.signal,
      })
      if (!outcome.ok) {
        if (!controller.signal.aborted) {
          this.deps.logger?.warn(`dsh-continuity: post-turn memory extraction failed: ${outcome.error}`)
        }
        return
      }
      if (!outcome.card || controller.signal.aborted || this.disposed) return

      await this.deps.engine.upsertDailyNote({
        date: formatLocalDate(new Date()),
        topic: outcome.card.topic,
        title: outcome.card.title,
        summary: outcome.card.summary,
        facts: outcome.card.facts,
        wikilinks: outcome.card.wikilinks,
        session_id: context.session.id,
        turn,
      })
    })()
      .catch(error => {
        if (!controller.signal.aborted) {
          this.deps.logger?.warn(`dsh-continuity: post-turn memory save failed: ${String(error)}`)
        }
      })
      .finally(() => {
        this.extractionControllers.delete(controller)
        this.pendingExtractions.delete(job)
      })

    this.pendingExtractions.add(job)
  }

  async waitForPendingExtractions(): Promise<void> {
    await Promise.allSettled(this.pendingExtractions)
  }

  startDream(params: DreamRunParams = {}): { readonly runId: string; readonly promise: Promise<DreamReport> } {
    if (this.disposed) throw new Error('Continuity Memory service is disposed')
    return this.dreamRunner.start(params)
  }

  cancelDream(): boolean {
    return this.dreamRunner.cancel()
  }

  getDreamStatus(): DreamStatusSnapshot {
    return this.dreamRunner.getStatus()
  }

  getScheduleStatus(): DreamScheduleStatus {
    return this.scheduler.getStatus()
  }

  health(): NativeHealthReport {
    return this.deps.engine.health()
  }

  async listSelectableModels(): Promise<readonly LlmProviderOption[]> {
    return listSelectableModels(this.deps.getLlm())
  }

  async migrateEmbeddings(batchSize?: number, backupPath?: string): Promise<NativeMigrationStats> {
    return this.deps.engine.migrateEmbeddings(batchSize ?? 64, backupPath ?? null)
  }

  repairIndex() {
    return this.deps.engine.repairIndex()
  }

  resetHistoryTables(): void {
    this.deps.engine.resetHistoryTables()
  }

  /** Clean shutdown on plugin dispose / HMR reload. */
  async dispose(): Promise<void> {
    if (this.disposed) return
    this.disposed = true
    this.scheduler.stop()
    this.dreamRunner.cancel()
    for (const c of this.extractionControllers) c.abort(new Error('Plugin disposed'))
    await Promise.allSettled([this.dreamRunner.waitForIdle(), this.waitForPendingExtractions()])
    this.deps.engine.close()
  }

  private async resolveVoyageKey(): Promise<string | undefined> {
    const creds = this.deps.getCredentials()
    if (creds) {
      const resolved = await creds.resolve(VOYAGE_CREDENTIAL_REF)
      return resolved?.value.trim() || undefined
    }
    return process.env.VOYAGE_API_KEY?.trim() || undefined
  }
}

function toNativeRetrievalConfig(retrieval: RetrievalSettings): Record<string, unknown> {
  return {
    rrf_k: retrieval.rrfK,
    candidate_limit: retrieval.candidateLimit,
    rerank: retrieval.rerank,
    rerank_candidate_limit: retrieval.rerankCandidateLimit,
    dense_min_similarity: retrieval.denseMinSimilarity,
  }
}
