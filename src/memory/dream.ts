/**
 * Lightweight TypeScript Dream consolidation orchestrator (`daily` -> `digest`).
 *
 * Uses Rust (`NativeContinuityEngine`) for clustering, target lookup, and atomic commit,
 * and DSH `ctx.llm` directly for unit extraction and integration.
 *
 * @module dsh-continuity/memory/dream
 */

import { randomUUID } from 'node:crypto'
import { setImmediate as nextTurn } from 'node:timers/promises'
import type { ToolSchema } from '@deepseek-ai/dsh-llm'
import type { DreamSettings, MemoryLanguage, ModelRouteConfig } from '../config.js'
import type {
  NativeContinuityEngineLike,
  NativeDreamAction,
  NativeDreamCommitReport,
  NativeDreamPackage,
  NativeNoteDetail,
} from '../native-engine.js'
import { completeWithStructuredTool, resolveModelRoute, SlidingWindowRateLimiter, type LlmCatalogLike } from './llm.js'

export interface DreamRunParams {
  readonly forceAll?: boolean
  readonly batchSize?: number
  readonly offset?: number
  readonly maxDomains?: number
  readonly maxUnits?: number
  readonly hint?: string
}

export interface DreamReport {
  readonly runId: string
  readonly startedAt: string
  readonly finishedAt: string
  readonly model: string
  readonly scannedDailyCount: number
  readonly packagesProcessed: number
  readonly unitsExtracted: number
  readonly actionsExecuted: number
  readonly actionsFailed: number
  readonly writtenNoteIds: readonly string[]
  readonly consolidatedDailyIds: readonly string[]
  readonly errors: readonly string[]
  readonly cancelled: boolean
}

export interface DreamStatusSnapshot {
  readonly running: boolean
  readonly runId?: string
  readonly phase: 'idle' | 'selecting' | 'extracting' | 'integrating' | 'committing'
  readonly completedPackages: number
  readonly totalPackages: number
  readonly actionsPrepared: number
  readonly startedAt?: string
  readonly lastReport?: DreamReport
  readonly lastError?: string
}

export class DreamAlreadyRunningError extends Error {
  constructor() {
    super('Another Dream consolidation cycle is already running')
  }
}

export const RUNTIME_KEY_LAST_DREAM_AT = 'last_dream_at'
export const RUNTIME_KEY_LAST_DREAM_REPORT = 'last_dream_report'

export const SUBMIT_MEMORY_UNITS_TOOL: ToolSchema = {
  name: 'submit_memory_units',
  description: 'Submit the extracted durable cross-session memory units for this domain cluster.',
  parameters: {
    type: 'object',
    additionalProperties: false,
    required: ['units'],
    properties: {
      units: {
        type: 'array',
        description: 'Distinct, reusable durable memory units (empty array if no durable knowledge exists).',
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['name', 'bucket', 'summary', 'source_daily_ids', 'supersedes'],
          properties: {
            name: { type: 'string', description: 'Short ASCII slug identifying this topic.' },
            bucket: { type: 'string', enum: ['wiki', 'procedure', 'personal'] },
            summary: {
              type: 'string',
              description: 'Dense summary of durable facts, invariants, decisions, or procedures.',
            },
            source_daily_ids: {
              type: 'array',
              items: { type: 'string' },
              description: 'Exact source daily note IDs present in the input.',
            },
            supersedes: {
              type: 'array',
              items: { type: 'string' },
              description: 'Optional existing digest IDs superseded by this unit.',
            },
          },
        },
      },
    },
  },
}

export const SUBMIT_DREAM_ACTION_TOOL: ToolSchema = {
  name: 'submit_dream_action',
  description: 'Submit the digest integration action (create, corroborate, refine, or correct) for one memory unit.',
  parameters: {
    type: 'object',
    additionalProperties: false,
    required: ['op', 'target_id', 'title', 'body', 'rationale', 'supersedes'],
    properties: {
      op: { type: 'string', enum: ['create', 'corroborate', 'refine', 'correct'] },
      target_id: { type: 'string', description: 'Target digest note ID (`digest/<ascii-slug>`).' },
      title: { type: 'string', description: 'Concise digest note title.' },
      body: {
        type: 'string',
        description: 'Clean Markdown with ## Summary, ## Invariants & Rules / ## Details, and optional ## Wikilinks.',
      },
      rationale: { type: 'string', description: '1-sentence rationale for this integration operation.' },
      supersedes: {
        type: 'array',
        items: { type: 'string' },
        description: 'Existing digest IDs superseded by this action (empty array if none).',
      },
    },
  },
}

export interface DreamRunnerDeps {
  readonly engine: NativeContinuityEngineLike
  readonly getLlm: () => LlmCatalogLike | undefined
  readonly getDreamSettings: () => DreamSettings
  readonly getDreamModel: () => ModelRouteConfig
  readonly getDefaultModel?: () => ModelRouteConfig | undefined
  readonly getLanguage: () => MemoryLanguage
  readonly logger?: { warn(msg: string): void; info?(msg: string): void }
}

export class DreamRunner {
  private readonly deps: DreamRunnerDeps
  private active: ActiveDream | undefined
  private idleStatus: DreamStatusSnapshot

  constructor(deps: DreamRunnerDeps) {
    this.deps = deps
    const lastReport = this.loadLastReport()
    this.idleStatus = {
      running: false,
      phase: 'idle',
      completedPackages: 0,
      totalPackages: 0,
      actionsPrepared: 0,
      ...(lastReport ? { lastReport } : {}),
    }
  }

  start(params: DreamRunParams = {}): { readonly runId: string; readonly promise: Promise<DreamReport> } {
    if (this.active) throw new DreamAlreadyRunningError()
    const runId = randomUUID()
    const controller = new AbortController()
    const progress: DreamRunProgress = {
      runId,
      phase: 'selecting',
      completedPackages: 0,
      totalPackages: 0,
      actionsPrepared: 0,
      startedAt: new Date().toISOString(),
    }

    // Reserve the host task now; begin work off the RPC admission turn.
    const promise = nextTurn().then(() => this.execute(progress, params, controller.signal))
    this.active = { controller, progress, promise }
    return { runId, promise }
  }

  cancel(): boolean {
    const active = this.active
    if (!active || active.controller.signal.aborted || active.progress.phase === 'committing') return false
    active.controller.abort(new Error('Dream cycle cancelled'))
    return true
  }

  getStatus(): DreamStatusSnapshot {
    if (!this.active) return { ...this.idleStatus }
    const { lastReport } = this.idleStatus
    return { running: true, ...this.active.progress, ...(lastReport ? { lastReport } : {}) }
  }

  isRunning(): boolean {
    return this.active !== undefined
  }

  async waitForIdle(): Promise<void> {
    await this.active?.promise
  }

  private async execute(progress: DreamRunProgress, params: DreamRunParams, signal: AbortSignal): Promise<DreamReport> {
    const errors: string[] = []
    let scannedDailyCount = 0
    let unitsExtracted = 0
    let modelLabel = 'unconfigured'

    try {
      signal.throwIfAborted()
      const settings = this.deps.getDreamSettings()
      const language = this.deps.getLanguage()
      const llm = this.deps.getLlm()
      if (!llm) throw new Error('DSH ctx.llm service is unavailable')
      const route = resolveModelRoute(this.deps.getDreamModel(), this.deps.getDefaultModel?.())
      if (!route) throw new Error('No LLM model configured in DSH for Dream consolidation')
      modelLabel = `${route.provider}:${route.model}`
      signal.throwIfAborted()

      const selected = await this.deps.engine.selectDreamPackages({
        forceAll: params.forceAll ?? false,
        batchSize: params.batchSize ?? settings.defaultBatchSize,
        ...(params.offset !== undefined ? { offset: params.offset } : {}),
        ...(params.maxDomains !== undefined ? { maxDomains: params.maxDomains } : {}),
        clusterEps: settings.clusterEps,
      })
      scannedDailyCount = selected.scannedDailyCount
      const packages = selected.packages
      progress.phase = 'extracting'
      progress.totalPackages = packages.length

      const run: DreamRunContext = {
        llm,
        route,
        language,
        maxUnits: params.maxUnits ?? settings.maxUnits,
        hint: params.hint,
        rateLimiter: new SlidingWindowRateLimiter(settings.requestsPerMinute),
        signal,
        progress,
        actions: [],
        consolidatedSources: new Set<string>(),
        errors,
        unitsExtracted: 0,
        pendingExtractions: packages.length,
        activeIntegrations: 0,
      }

      await runPool(packages, settings.domainConcurrency, pkg => this.processPackage(run, pkg))
      unitsExtracted = run.unitsExtracted

      signal.throwIfAborted()
      progress.phase = 'committing'
      const commit =
        run.actions.length > 0 || run.consolidatedSources.size > 0
          ? await this.deps.engine.applyDreamCommit({
              actions: run.actions,
              consolidated_source_ids: [...run.consolidatedSources],
            })
          : EMPTY_COMMIT_REPORT

      const finishedAt = new Date().toISOString()
      const report = this.buildDreamReport({
        progress,
        finishedAt,
        model: modelLabel,
        scannedDailyCount,
        unitsExtracted,
        commit,
        errors: [...errors, ...commit.errors],
        cancelled: false,
      })
      this.deps.engine.setRuntimeState(RUNTIME_KEY_LAST_DREAM_AT, finishedAt)
      this.deps.engine.setRuntimeState(RUNTIME_KEY_LAST_DREAM_REPORT, JSON.stringify(report))
      return this.finish(progress, report)
    } catch (err) {
      const cancelled = signal.aborted
      const msg = errorMessage(err)
      if (!cancelled) {
        this.deps.logger?.warn(`dsh-continuity: dream run ${progress.runId} failed: ${msg}`)
      }
      const report = this.buildDreamReport({
        progress,
        finishedAt: new Date().toISOString(),
        model: modelLabel,
        scannedDailyCount,
        unitsExtracted,
        commit: EMPTY_COMMIT_REPORT,
        errors: cancelled ? ['Cancelled'] : [...errors, msg],
        cancelled,
      })
      return this.finish(progress, report, cancelled ? undefined : msg)
    }
  }

  private async processPackage(run: DreamRunContext, pkg: NativeDreamPackage): Promise<void> {
    run.signal.throwIfAborted()
    const allowedIds = new Set(pkg.notes.map(n => n.id))
    const notesById = new Map(pkg.notes.map(n => [n.id, n]))
    const { system, user } = buildUnitExtractionPrompts(pkg, run.maxUnits, run.language, run.hint)

    try {
      let units: ExtractedMemoryUnit[]
      try {
        const parsedUnits = await this.callDreamTool(run, SUBMIT_MEMORY_UNITS_TOOL, system, user)
        run.signal.throwIfAborted()
        units = parseMemoryUnits(parsedUnits, allowedIds, run.maxUnits)
      } finally {
        run.pendingExtractions -= 1
        if (run.pendingExtractions === 0 && run.activeIntegrations > 0) {
          run.progress.phase = 'integrating'
        }
      }

      run.unitsExtracted += units.length
      if (units.length === 0) {
        // No durable knowledge in this cluster; mark sources consolidated so queue advances.
        for (const id of allowedIds) run.consolidatedSources.add(id)
        return
      }

      run.activeIntegrations += 1
      if (run.pendingExtractions === 0) {
        run.progress.phase = 'integrating'
      }
      try {
        for (const unit of units) {
          const action = await this.integrateUnitWithRetry(run, pkg.domain, unit, notesById)
          if (action) {
            run.actions.push(action)
            run.progress.actionsPrepared = run.actions.length
          }
        }
      } finally {
        run.activeIntegrations -= 1
      }
    } catch (err) {
      if (run.signal.aborted) throw err
      run.errors.push(`${pkg.domain}: ${errorMessage(err)}`)
    } finally {
      run.progress.completedPackages += 1
    }
  }

  private async integrateUnitWithRetry(
    run: DreamRunContext,
    domain: string,
    unit: ExtractedMemoryUnit,
    notesById: ReadonlyMap<string, NativeNoteDetail>,
  ): Promise<NativeDreamAction | undefined> {
    run.signal.throwIfAborted()
    const targets = await this.deps.engine.findDreamTargets(`${unit.name} ${unit.summary}`, 6)
    const srcNotes = unit.source_daily_ids
      .map(id => notesById.get(id))
      .filter((n): n is NativeNoteDetail => n !== undefined)
    const integ = buildIntegrationPrompts(unit, srcNotes, targets, run.language)
    let currentUser = integ.user

    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const parsedAction = await this.callDreamTool(run, SUBMIT_DREAM_ACTION_TOOL, integ.system, currentUser)
        return parseDreamAction(parsedAction, unit)
      } catch (err) {
        if (run.signal.aborted) throw err
        const msg = errorMessage(err)
        if (attempt === 1) {
          run.errors.push(`${domain}/${unit.name}: ${msg}`)
          return undefined
        }
        currentUser = `${integ.user}\n\n[Validation Error]\nPrevious output was invalid: ${msg}. Call submit_dream_action with valid arguments.`
      }
    }
    return undefined
  }

  private callDreamTool(
    run: DreamRunContext,
    tool: ToolSchema,
    system: string,
    userPrompt: string,
  ): Promise<Record<string, unknown>> {
    return completeWithStructuredTool({
      llm: run.llm,
      provider: run.route.provider,
      model: run.route.model,
      ...(run.route.reasoningEffort ? { reasoningEffort: run.route.reasoningEffort } : {}),
      system,
      userPrompt,
      tool,
      temperature: 0.2,
      purpose: 'memory-dream',
      signal: run.signal,
      rateLimiter: run.rateLimiter,
    })
  }

  private buildDreamReport(input: {
    readonly progress: DreamRunProgress
    readonly finishedAt: string
    readonly model: string
    readonly scannedDailyCount: number
    readonly unitsExtracted: number
    readonly commit: NativeDreamCommitReport
    readonly errors: readonly string[]
    readonly cancelled: boolean
  }): DreamReport {
    return {
      runId: input.progress.runId,
      startedAt: input.progress.startedAt,
      finishedAt: input.finishedAt,
      model: input.model,
      scannedDailyCount: input.scannedDailyCount,
      packagesProcessed: input.progress.completedPackages,
      unitsExtracted: input.unitsExtracted,
      actionsExecuted: input.commit.actions_executed,
      actionsFailed: input.commit.actions_failed,
      writtenNoteIds: input.commit.written_note_ids,
      consolidatedDailyIds: input.commit.consolidated_daily_ids,
      errors: input.errors,
      cancelled: input.cancelled,
    }
  }

  private finish(progress: DreamRunProgress, report: DreamReport, lastError?: string): DreamReport {
    this.idleStatus = {
      running: false,
      phase: 'idle',
      completedPackages: progress.completedPackages,
      totalPackages: progress.totalPackages,
      actionsPrepared: progress.actionsPrepared,
      lastReport: report,
      ...(lastError === undefined ? {} : { lastError }),
    }
    this.active = undefined
    return report
  }

  private loadLastReport(): DreamReport | undefined {
    try {
      const raw = this.deps.engine.getRuntimeState(RUNTIME_KEY_LAST_DREAM_REPORT)
      if (!raw) return undefined
      return JSON.parse(raw) as DreamReport
    } catch (error) {
      this.deps.logger?.warn(`dsh-continuity: failed to load last dream report: ${errorMessage(error)}`)
      return undefined
    }
  }
}

interface DreamRunProgress {
  readonly runId: string
  readonly startedAt: string
  phase: Exclude<DreamStatusSnapshot['phase'], 'idle'>
  completedPackages: number
  totalPackages: number
  actionsPrepared: number
}

interface ActiveDream {
  readonly controller: AbortController
  readonly progress: DreamRunProgress
  readonly promise: Promise<DreamReport>
}

interface ExtractedMemoryUnit {
  readonly name: string
  readonly bucket: 'procedure' | 'personal' | 'wiki'
  readonly summary: string
  readonly source_daily_ids: readonly string[]
  readonly supersedes: readonly string[]
}

interface DreamRunContext {
  readonly llm: LlmCatalogLike
  readonly route: { readonly provider: string; readonly model: string; readonly reasoningEffort?: string }
  readonly language: MemoryLanguage
  readonly maxUnits: number
  readonly hint: string | undefined
  readonly rateLimiter: SlidingWindowRateLimiter
  readonly signal: AbortSignal
  readonly progress: DreamRunProgress
  readonly actions: NativeDreamAction[]
  readonly consolidatedSources: Set<string>
  readonly errors: string[]
  unitsExtracted: number
  pendingExtractions: number
  activeIntegrations: number
}

const EMPTY_COMMIT_REPORT: NativeDreamCommitReport = {
  actions_executed: 0,
  actions_failed: 0,
  written_note_ids: [],
  consolidated_daily_ids: [],
  errors: [],
}

async function runPool<T>(items: readonly T[], concurrency: number, fn: (item: T) => Promise<void>): Promise<void> {
  let index = 0
  const workers = Array.from({ length: Math.min(Math.max(1, concurrency), items.length) }, async () => {
    while (index < items.length) {
      const current = items[index++]!
      await fn(current)
    }
  })
  // Drain all workers before releasing the run or closing the engine on cancellation.
  for (const result of await Promise.allSettled(workers)) {
    if (result.status === 'rejected') throw result.reason
  }
}

function buildUnitExtractionPrompts(
  pkg: NativeDreamPackage,
  maxUnits: number,
  language: MemoryLanguage,
  hint?: string,
): { system: string; user: string } {
  const langRule =
    language === 'zh'
      ? 'Write unit summaries in concise Simplified Chinese.'
      : 'Write unit summaries in concise English.'
  const system = [
    'You consolidate daily engineering memory cards into durable, cross-session knowledge units.',
    `Extract at most ${maxUnits} distinct, reusable memory units from the provided daily notes.`,
    'Call the `submit_memory_units` tool once with the extracted units array (pass `units: []` if nothing durable applies).',
    'Only cite exact `source_daily_ids` present in the input. Omit transient task status or noisy progress.',
    langRule,
  ].join('\n')

  const notesBlock = pkg.notes.map(n => `### ${n.id} — ${n.title}\n${n.body.slice(0, 4000)}`).join('\n\n---\n\n')
  const hintBlock = hint?.trim() ? `\n\nOperator hint: ${hint.trim()}` : ''
  const user = `Domain cluster: ${pkg.domain} (${pkg.notes.length} daily notes)${hintBlock}\n\n${notesBlock}`
  return { system, user }
}

function parseMemoryUnits(
  parsed: Record<string, unknown>,
  allowedIds: ReadonlySet<string>,
  maxUnits: number,
): ExtractedMemoryUnit[] {
  if (!Array.isArray(parsed.units)) return []
  const out: ExtractedMemoryUnit[] = []
  for (const item of parsed.units) {
    if (!item || typeof item !== 'object') continue
    const u = item as Record<string, unknown>
    const name = typeof u.name === 'string' ? u.name.trim() : ''
    const summary = typeof u.summary === 'string' ? u.summary.trim() : ''
    if (!name || !summary) continue
    const rawBucket = typeof u.bucket === 'string' ? u.bucket.toLowerCase() : 'wiki'
    const bucket: 'procedure' | 'personal' | 'wiki' =
      rawBucket === 'procedure' || rawBucket === 'personal' ? rawBucket : 'wiki'
    const sources = trimmedStrings(u.source_daily_ids).filter(id => allowedIds.has(id))
    const supersedes = trimmedStrings(u.supersedes)
    out.push({
      name,
      bucket,
      summary,
      source_daily_ids: sources.length > 0 ? sources : [...allowedIds],
      supersedes,
    })
    if (out.length >= maxUnits) break
  }
  return out
}

function buildIntegrationPrompts(
  unit: ExtractedMemoryUnit,
  sourceNotes: readonly NativeNoteDetail[],
  existingTargets: readonly NativeNoteDetail[],
  language: MemoryLanguage,
): { system: string; user: string } {
  const langRule =
    language === 'zh'
      ? 'Write title and Markdown body in clear Simplified Chinese.'
      : 'Write title and Markdown body in clear English.'
  const system = [
    'You integrate one extracted memory unit into the durable digest knowledge base.',
    'Choose one operation:',
    '- `create`: create a new `digest/<slug>` note when no existing digest covers this topic.',
    '- `corroborate` or `refine`: update an existing digest note in place, merging new facts cleanly without losing still-valid facts.',
    '- `correct`: replace outdated conclusions (specify `supersedes` if creating a new digest that supersedes an old one).',
    'Call the `submit_dream_action` tool once with `op`, `target_id`, `title`, clean Markdown `body`, 1-sentence `rationale`, and `supersedes`.',
    langRule,
  ].join('\n')

  const targetsText =
    existingTargets.length === 0
      ? '(none — create a new digest/<slug>)'
      : existingTargets.map(t => `### ${t.id} — ${t.title}\n${t.body.slice(0, 3000)}`).join('\n\n---\n\n')
  const sourcesText = sourceNotes.map(n => `### ${n.id} — ${n.title}\n${n.body.slice(0, 2500)}`).join('\n\n')

  const user = [
    `Memory Unit: ${unit.name} [${unit.bucket}]`,
    `Summary: ${unit.summary}`,
    `Sources: ${unit.source_daily_ids.join(', ')}`,
    '',
    '## Candidate Existing Digests',
    targetsText,
    '',
    '## Source Daily Notes',
    sourcesText,
  ].join('\n')
  return { system, user }
}

function parseDreamAction(obj: Record<string, unknown>, unit: ExtractedMemoryUnit): NativeDreamAction {
  const rawOp = typeof obj.op === 'string' ? obj.op.toLowerCase().trim() : 'create'
  const op: NativeDreamAction['op'] =
    rawOp === 'corroborate' || rawOp === 'refine' || rawOp === 'correct' ? rawOp : 'create'
  const targetId = typeof obj.target_id === 'string' ? obj.target_id.trim() : ''
  const body = typeof obj.body === 'string' ? obj.body.trim() : ''
  if (!targetId || !body) throw new Error('dream action requires non-empty target_id and body')
  const title = typeof obj.title === 'string' && obj.title.trim() ? obj.title.trim() : unit.name
  const rationale = typeof obj.rationale === 'string' ? obj.rationale.trim() : ''
  const supersedes = Array.isArray(obj.supersedes) ? trimmedStrings(obj.supersedes) : [...unit.supersedes]
  return {
    op,
    target_id: targetId,
    title,
    category: 'digest',
    summary: unit.summary,
    body,
    rationale,
    source_daily_ids: unit.source_daily_ids,
    supersedes,
  }
}

function trimmedStrings(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  const out: string[] = []
  for (const item of value) {
    if (typeof item !== 'string') continue
    const trimmed = item.trim()
    if (trimmed) out.push(trimmed)
  }
  return out
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
