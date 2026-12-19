/**
 * Entry point for dsh-continuity plugin (V2 unified in-process architecture).
 * @module dsh-continuity
 */

import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/cordis-plugin-loader'
import type {} from '@deepseek-ai/dsh-agent-default-model'
import type {} from '@deepseek-ai/dsh-config-editor'
import type {} from '@deepseek-ai/dsh-credentials'
import type {} from '@deepseek-ai/dsh-llm'
import type { SessionId } from '@deepseek-ai/dsh-session'
import type { SessionHandle, SessionPersistence } from '@deepseek-ai/dsh-session-persistence'
import type {} from '@deepseek-ai/dsh-settings'
import { mountCompaction } from './compaction/compaction.js'
import { compactionProjectionDefinition } from './compaction/compaction-projection.js'
import { pruneExpiredHandoffs } from './compaction/handoff.js'
import { createCompactionBudgetState } from './compaction/state.js'
import { mountTokenBudget } from './compaction/token-budget.js'
import { Config, resolveConfig, resolveRootDir, type PluginConfigInput, type ResolvedConfig } from './config.js'
import './dsh-events.js'
import { registerHistoryTools } from './history/history-tools.js'
import { SessionLogReader } from './history/log-reader.js'
import {
  getNativeModuleLoadErrors,
  loadNativeModule,
  type NativeHistoryEngine,
  type NativeContinuityEngineLike,
} from './native-engine.js'
import { HistoryRecorder } from './history/recorder.js'
import {
  ContinuityMemoryService,
  memoryAwarenessProjectionDefinition,
  registerContinuityRpc,
  registerMemoryAwarenessProjection,
  registerMemoryGuidance,
  registerMemoryTools,
  VOYAGE_CREDENTIAL_REF,
} from './memory/index.js'
import { registerPrivateStatePolicy } from './history/private-state.js'
import { scopeOfSessionId } from './scope.js'
import { registerProjection } from './session-runtime.js'

export * from './config.js'
export * from './memory/index.js'
export * from './source.js'
export { mountCompaction, mountCompactionCommand, compactSession } from './compaction/compaction.js'
export type { CompactionServices, CompactSessionOptions, CompactResult } from './compaction/compaction.js'
export { compactionProjectionDefinition } from './compaction/compaction-projection.js'
export type { CompactionProjectionState } from './compaction/compaction-projection.js'
export {
  PRIVATE_STATE_POLICY,
  PRIVATE_STATE_SECTION_NAME,
  PRIVATE_STATE_SECTION_ORDER,
  registerPrivateStatePolicy,
} from './history/private-state.js'

export const name = 'dsh-continuity'
export const inject = ['tools', 'systemPrompt', 'sessionData', 'sessionProjections'] as const
export { Config }

export async function apply(
  ctx: Context,
  config: PluginConfigInput = {},
  injectedEngine?: NativeContinuityEngineLike,
): Promise<void> {
  const getResolved = (): ResolvedConfig => resolveConfig(config)
  const initial = getResolved()
  const rootDir = resolveRootDir(initial.rootDir)

  const engine = injectedEngine ?? tryLoadNativeEngine(rootDir)
  if (!engine) {
    const errs = getNativeModuleLoadErrors()
      .map(e => `${e.path}: ${e.message}`)
      .join('; ')
    throw new Error(`dsh-continuity: native engine (continuity.node) is required (${errs || 'module not found'})`)
  }

  const compactionProjection = await registerProjection(ctx, compactionProjectionDefinition)

  let disposed = false
  scheduleMaintenance(
    ctx,
    engine,
    rootDir,
    () => getResolved().retentionDays,
    () => disposed,
  )

  const flushHistory = mountHistory(ctx, engine, getResolved)
  const budget = createCompactionBudgetState()
  mountCompaction(ctx, compactionProjection, rootDir, budget)
  if (initial.tokenBudgetEnabled) {
    mountTokenBudget(ctx, compactionProjection, {
      thresholdRatio: initial.tokenBudgetThresholdRatio,
      getThresholdRatio: () => getResolved().tokenBudgetThresholdRatio,
      budget,
      rootDir,
    })
  }

  const memoryService = new ContinuityMemoryService({
    engine,
    getConfig: getResolved,
    getLlm: () => ctx.get('llm'),
    getDefaultModel: () => ctx.get('agentDefaultModel')?.currentSelection(),
    getCredentials: () => ctx.get('credentials'),
    logger: ctx.logger,
  })

  if (initial.memoryEnabled) {
    await mountMemory(ctx, memoryService, getResolved)
  }

  registerContinuityRpc(ctx, {
    service: memoryService,
    getConfig: getResolved,
    updateConfig: patch => updatePluginConfig(ctx, patch, getResolved),
  })

  void memoryService.start().catch(error => {
    ctx.logger.warn(`dsh-continuity: memory service startup warning: ${String(error)}`)
  })
  const syncVoyage = (): void => {
    void memoryService.syncVoyageCredential().catch(error => {
      ctx.logger.warn(`dsh-continuity: Voyage credential sync warning: ${String(error)}`)
    })
  }
  ctx.inject(['credentials'], syncVoyage)
  ctx.on('credentials/reference-updated', ref => {
    if (ref === VOYAGE_CREDENTIAL_REF) syncVoyage()
  })
  ctx.on('loader/volatile-update', () => {
    memoryService.reconfigureSchedule()
  })

  ctx.effect(() => async () => {
    disposed = true
    await flushHistory?.()
    await memoryService.dispose()
  })
}

function tryLoadNativeEngine(rootDir: string): NativeContinuityEngineLike | undefined {
  const mod = loadNativeModule(rootDir)
  if (!mod) return undefined
  return new mod.NativeContinuityEngine(rootDir)
}

const ONE_DAY_MS = 24 * 60 * 60 * 1000
const RUNTIME_KEY_LAST_MAINTENANCE = 'last_maintenance_ms'

function scheduleMaintenance(
  ctx: Context,
  engine: NativeContinuityEngineLike,
  rootDir: string,
  getRetentionDays: () => number,
  isDisposed: () => boolean,
): void {
  const timer = setImmediate(() => {
    if (isDisposed()) return
    const lastRaw = (() => {
      try {
        return engine.getRuntimeState(RUNTIME_KEY_LAST_MAINTENANCE)
      } catch (error) {
        ctx.logger.warn(`dsh-continuity: failed to read maintenance timestamp: ${String(error)}`)
        return null
      }
    })()
    const lastMs = lastRaw ? Number(lastRaw) : 0
    if (Number.isFinite(lastMs) && lastMs > 0 && Date.now() - lastMs < ONE_DAY_MS) return

    let pruneSucceeded = false
    const cutoffMs = Date.now() - getRetentionDays() * ONE_DAY_MS
    try {
      const cutoffSec = Math.floor(cutoffMs / 1000)
      const pruned = engine.pruneHistory(cutoffSec)
      if (pruned > 0) ctx.logger.info(`dsh-continuity: pruned ${pruned} history items`)
      pruneSucceeded = true
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: history prune failed: ${String(error)}`)
    }

    try {
      const prunedHandoffs = pruneExpiredHandoffs(rootDir, cutoffMs)
      if (prunedHandoffs > 0) ctx.logger.info(`dsh-continuity: pruned ${prunedHandoffs} handoffs`)
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: handoff cleanup failed: ${String(error)}`)
    }

    try {
      const status = engine.indexStatus()
      if (status.orphan_calls > 0 || status.dangling_result_seq > 0 || status.orphan_locators > 0) {
        engine.repairIndex()
      }
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: index repair failed: ${String(error)}`)
    }

    if (pruneSucceeded) {
      try {
        engine.setRuntimeState(RUNTIME_KEY_LAST_MAINTENANCE, String(Date.now()))
      } catch (error) {
        ctx.logger.warn(`dsh-continuity: failed to persist maintenance timestamp: ${String(error)}`)
      }
    }
  })
  ctx.effect(() => () => clearImmediate(timer))
}

function mountHistory(
  ctx: Context,
  engine: NativeHistoryEngine,
  getResolved: () => ResolvedConfig,
): (() => Promise<void>) | undefined {
  const initial = getResolved()
  if (!initial.recordEnabled) return undefined

  if (initial.historyEnabled) registerPrivateStatePolicy(ctx.systemPrompt)

  const sessionIds = new Map<string, string>()
  const seenSessions = new WeakSet<object>()
  const logReader = createHistoryLogReader(ctx, engine, sessionIds)

  const recorder = new HistoryRecorder(
    initial.maxItemChars,
    message => ctx.logger.warn(message),
    engine,
    initial.historyItems,
    logReader,
  )

  const remember = (session: { readonly id: unknown }): void => {
    sessionIds.set(scopeOfSessionId(session.id), String(session.id))
  }
  ctx.on('session/created', session => {
    remember(session)
    recorder.backfill(session)
  })
  ctx.on('session/event', (session, event) => {
    if (!seenSessions.has(session)) {
      seenSessions.add(session)
      remember(session)
    }
    recorder.record(session, event)
  })
  ctx.on('session/disposed', async session => {
    sessionIds.delete(scopeOfSessionId(session.id))
    try {
      await recorder.flush()
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: history flush on dispose failed: ${String(error)}`)
    }
    try {
      engine.checkpoint()
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: checkpoint on dispose failed: ${String(error)}`)
    }
  })
  ctx.on('session/flush', async () => {
    try {
      await recorder.flush()
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: history flush failed: ${String(error)}`)
    }
  })

  if (initial.historyEnabled) {
    registerHistoryTools(ctx, recorder, {
      listItems: initial.historyItems,
      maxListItems: initial.maxHistoryItems,
      charsPerItem: initial.historyCharsPerItem,
    })
  }

  return async () => {
    await recorder.flush()
  }
}

function createHistoryLogReader(
  ctx: Context,
  engine: NativeHistoryEngine,
  sessionIds: Map<string, string>,
): SessionLogReader {
  const persistence = (): SessionPersistence | undefined => ctx.get('sessionPersistence')

  const resolveSessionId = async (service: SessionPersistence, scope: string): Promise<string> => {
    const known = sessionIds.get(scope)
    if (known !== undefined) return known
    if (!scope.startsWith('h-')) return scope
    const snapshots = await service.list()
    for (const snapshot of snapshots) {
      const id = snapshot.header?.id
      if (typeof id === 'string' && id.length > 0) {
        sessionIds.set(scopeOfSessionId(id), id)
      }
    }
    return sessionIds.get(scope) ?? scope
  }

  return new SessionLogReader({
    native: engine,
    resolveLocation: async scope => {
      const service = persistence()
      if (!service) return undefined
      const id = await resolveSessionId(service, scope)
      const snapshot = await service.stat(id as SessionId)
      const location = snapshot?.location
      return location?.kind === 'jsonl' ? { path: location.path } : undefined
    },
    readPersistedEvent: async (scope, seq) => {
      const service = persistence()
      if (!service) return undefined
      const id = await resolveSessionId(service, scope)
      let handle: SessionHandle
      try {
        handle = await service.open(id as SessionId, 'read')
      } catch (error) {
        if (isPersistenceNotFoundError(error)) return undefined
        throw error
      }
      try {
        const slice = await handle.read(seq, 1)
        return slice.events.find(event => event.seq === seq)
      } finally {
        await handle.close()
      }
    },
    flush: async () => {
      await persistence()?.flush()
    },
  })
}

function isPersistenceNotFoundError(error: unknown): boolean {
  return error instanceof Error && error.name === 'SessionPersistenceNotFoundError'
}

async function mountMemory(
  ctx: Context,
  service: ContinuityMemoryService,
  getResolved: () => ResolvedConfig,
): Promise<void> {
  const initial = getResolved()
  const awarenessProjection = await registerProjection(ctx, memoryAwarenessProjectionDefinition)
  registerMemoryAwarenessProjection(ctx, {
    projection: awarenessProjection,
    getAwareness: () => service.getAwareness(),
  })

  registerMemoryTools(ctx, {
    backend: service,
    searchLimit: initial.memorySearchLimit,
    getSearchLimit: () => getResolved().memorySearchLimit,
  })

  if (initial.memoryLanguage !== 'none') {
    registerMemoryGuidance(ctx.systemPrompt, initial.memoryLanguage)
  }

  ctx.on('session/event', (session, event) => {
    if ((session.header.delegationDepth ?? 0) > 0) return
    if (event.type === 'user/message') {
      if (event.data.source.kind === 'user') service.onUserMessage()
      return
    }
    if (event.type !== 'turn/end') return
    service.onTurnEnd(event, { session })
  })
}

async function updatePluginConfig(
  ctx: Context,
  patch: Record<string, unknown>,
  getResolved: () => ResolvedConfig,
): Promise<ResolvedConfig> {
  const entry = ctx.fiber.entry
  if (entry === undefined) {
    throw new Error('Configuration cannot be saved in this profile (plugin entry unavailable)')
  }
  const settings = ctx.get('settings')
  if (settings !== undefined) {
    await settings.update(entry.options.id, patch)
    return getResolved()
  }
  const editor = ctx.get('configEditor')
  if (editor === undefined) {
    throw new Error('Configuration cannot be saved in this profile (settings unavailable)')
  }
  let nextResolved: ResolvedConfig | undefined
  await editor.edit(entry, current => {
    const next = deepPatchConfig(current, patch)
    nextResolved = resolveConfig(next)
    return next
  })
  return nextResolved ?? getResolved()
}

function deepPatchConfig(current: Record<string, unknown>, patch: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...current }
  for (const [k, v] of Object.entries(patch)) {
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      const prev = out[k]
      out[k] = deepPatchConfig(
        prev && typeof prev === 'object' && !Array.isArray(prev) ? (prev as Record<string, unknown>) : {},
        v as Record<string, unknown>,
      )
    } else if (v !== undefined) {
      out[k] = v
    }
  }
  return out
}
