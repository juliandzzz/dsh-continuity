/**
 * Write-then-cut compaction boundary.
 *
 * At `floor(contextWindow * thresholdRatio)` of provider-reported pressure the
 * boundary arms the session and injects one `<system-reminder>`: this step must
 * only write the handoff document, in the main loop, with full prefix cache hits.
 * The following step cuts the window mechanically from the file on disk, so no
 * auxiliary model request is ever issued.
 *
 * Below the threshold the boundary also acts as a passive context gauge: at every
 * 5% bucket from 10% on it appends one informational `<system-reminder>` with the
 * current and threshold token counts, never an instruction. It stays silent while
 * a cycle is armed, when the threshold is reached, or after a compaction before
 * the new window settles its first provider usage sample.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { Agent, ModelSelection } from '@deepseek-ai/dsh-agent'
import { createUserMessage, type UserMessage } from '@deepseek-ai/dsh-llm'
import type { TokenMeter } from '@deepseek-ai/dsh-token-meter'
import { selectedModel, type ProjectionReader } from '../session-runtime.js'
import { CONTINUITY_SOURCE_KIND } from '../source.js'
import { formatTokens } from './checkpoint-history.js'
import { compactSession, resolveCompactionModel } from './compact-engine.js'
import { hasFreshPressureSample, pressureSampleKey, type CompactionProjectionState } from './compaction-projection.js'
import { HANDOFF_UPDATE_SUMMARY, ensureHandoffDir, handoffPathForSession, readHandoff } from './handoff.js'
import type { ArmedState, CompactionBudgetState } from './state.js'

export interface TokenBudgetOptions {
  /** Fraction of the context window that arms the boundary (used when `getThresholdRatio` is omitted). */
  readonly thresholdRatio: number
  /** Optional dynamic reader for `.volatile()` threshold updates. */
  readonly getThresholdRatio?: (() => number) | undefined
  /** Shared with `/compact` so a manual cut clears a pending arm. */
  readonly budget: CompactionBudgetState
  readonly rootDir?: string | undefined
}

export function mountTokenBudget(
  ctx: Context,
  projection: ProjectionReader<CompactionProjectionState>,
  options: TokenBudgetOptions,
): void {
  const { rootDir, budget } = options
  const readThresholdRatio = options.getThresholdRatio ?? (() => options.thresholdRatio)
  // One failure notice per turn and reason; a successful cut clears it.
  const lastFailureNotice = new WeakMap<object, string>()

  ctx.on('session/disposed', session => budget.forget(String(session.id)))
  // A turn that ends while armed means the agent replied instead of writing the
  // file. Dropping the arm keeps the next user message out of the shadowed range.
  // Any committed compaction summary also resets the in-memory arm and gauge.
  ctx.on('session/event', (session, event) => {
    if (event.type === 'turn/end') {
      budget.disarm(String(session.id))
    } else if (event.type === 'compaction/summary') {
      budget.recordCut(String(session.id), undefined, true)
      lastFailureNotice.delete(session)
    }
  })

  ctx.on('agent/pre-step', async ({ agent, turn, signal, modelSelection }, next) => {
    if (signal.aborted) return next()

    let action: PreStepAction | undefined
    try {
      action = await evaluatePreStep({
        ctx,
        projection,
        budget,
        lastFailureNotice,
        readThresholdRatio,
        rootDir,
        agent,
        turn,
        signal,
        modelSelection,
      })
    } catch (error) {
      if (signal.aborted) throw error
      ctx.logger.warn(`dsh-continuity: automatic compaction failed: ${String(error)}`)
    }

    const decision = await next()
    if (decision.kind !== 'enter') return decision
    action?.onEnter?.()
    if (action?.message === undefined) return decision
    return { ...decision, messages: [...decision.messages, action.message] }
  })
}

/** Cut without waiting once this many steps passed and the file was not updated. */
const MAX_ARMED_STEPS = 5
/** Steps after which a still-unwritten cycle gets one fallback reminder. */
const FALLBACK_AFTER_STEPS = 2
/** Cut without waiting at this fraction of the context window, updated or not. */
const HARD_PRESSURE_RATIO = 0.9
/** First gauge bucket: 10% of the window (2 * 5%). */
const GAUGE_START_BUCKET = 2
/** Gauge buckets step by 5% of the window. */
const GAUGE_STEP_PERCENT = 5

interface PreStepAction {
  readonly message?: UserMessage
  readonly onEnter?: () => void
}

interface EvaluatePreStepInput {
  readonly ctx: Context
  readonly projection: ProjectionReader<CompactionProjectionState>
  readonly budget: CompactionBudgetState
  readonly lastFailureNotice: WeakMap<object, string>
  readonly readThresholdRatio: () => number
  readonly rootDir: string | undefined
  readonly agent: Agent
  readonly turn: number | undefined
  readonly signal: AbortSignal
  readonly modelSelection: Readonly<ModelSelection> | undefined
}

interface ResolvedStepContext extends EvaluatePreStepInput {
  readonly tokenMeter: TokenMeter
  readonly resolvedModel: { readonly modelSelection: Readonly<ModelSelection>; readonly contextWindow: number }
  readonly thresholdRatio: number
  readonly threshold: number
  readonly pressureTokens: number
  readonly sampleKey: string
  readonly sessionId: string
  readonly handoffPath: string | undefined
}

async function evaluatePreStep(input: EvaluatePreStepInput): Promise<PreStepAction | undefined> {
  const { ctx, projection, budget, readThresholdRatio, rootDir, agent, signal, modelSelection } = input
  const tokenMeter = ctx.get('tokenMeter')
  const llm = ctx.get('llm')
  if (!tokenMeter || !llm) return undefined

  const sessionId = String(agent.session.id)
  const projectionState = projection.stateOf(agent.session)
  // After any compaction cut, `tokenMeter.contextPressure()` still reports the
  // pre-compaction prompt size until a new assistant settlement reports usage.
  // Ignore that stale sample across both the passive gauge and auto-arm paths.
  if (!hasFreshPressureSample(projectionState)) {
    return budget.getArmed(sessionId) === undefined ? undefined : { onEnter: () => budget.disarm(sessionId) }
  }

  const selection = modelSelection ?? selectedModel(agent, projectionState.modelSelection)
  if (selection === undefined) return undefined
  const model = await resolveCompactionModel(llm, selection, signal)
  if (!model.ok) {
    ctx.logger.warn(`dsh-continuity: automatic compaction skipped: ${model.error}`)
    return undefined
  }

  const thresholdRatio = readThresholdRatio()
  const threshold = Math.floor(model.value.contextWindow * thresholdRatio)
  if (threshold < 1) {
    throw new Error(`automatic compaction threshold resolves to ${threshold}, not a usable token count`)
  }

  // Judge on the prompt size the provider reported for the last completed
  // request. Nothing before the first settled request can be judged, and a
  // heuristic is never substituted for it.
  const pressureTokens = tokenMeter.contextPressure(agent.session).pressureTokens
  if (pressureTokens === undefined) return undefined

  const step: ResolvedStepContext = {
    ...input,
    tokenMeter,
    resolvedModel: model.value,
    thresholdRatio,
    threshold,
    pressureTokens,
    sampleKey: pressureSampleKey(projectionState, pressureTokens),
    sessionId,
    handoffPath: rootDir === undefined ? undefined : handoffPathForSession(rootDir, agent.session.id),
  }

  const armed = budget.getArmed(sessionId)
  if (pressureTokens < threshold) return evaluateBelowThreshold(step, armed !== undefined)
  if (armed !== undefined) return evaluateArmedStep(step, armed)
  return evaluateThresholdArm(step)
}

async function evaluateArmedStep(step: ResolvedStepContext, armed: ArmedState): Promise<PreStepAction | undefined> {
  const {
    ctx,
    projection,
    budget,
    lastFailureNotice,
    rootDir,
    agent,
    turn,
    signal,
    tokenMeter,
    resolvedModel,
    pressureTokens,
    sampleKey,
    sessionId,
    handoffPath,
  } = step
  const file = handoffPath === undefined ? undefined : readHandoff(handoffPath)
  const updated = file !== undefined && file.hasContent && file.mtimeMs > armed.baselineMtimeMs
  const hardPressure = Math.floor(resolvedModel.contextWindow * HARD_PRESSURE_RATIO)
  const forced = !updated && (armed.armedSteps >= MAX_ARMED_STEPS || pressureTokens >= hardPressure)

  if (updated || forced) {
    budget.disarm(sessionId)
    // One cut attempt per settled sample: a failed cut must not retry on
    // every later step of the turn until a new request reports back.
    if (budget.isSampleSpent(sessionId, sampleKey)) return undefined

    // Why before `next()`: downstream `agent/pre-step` listeners inspect the
    // compacted surface to re-inject baseline instructions/runtime/awareness.
    const result = await compactSession(
      projection,
      { tokenMeter, sessionData: ctx.sessionData, sessionProjections: ctx.sessionProjections },
      agent,
      {
        ...resolvedModel,
        signal,
        turn,
        handoffUpdated: updated,
        ...(rootDir === undefined ? {} : { rootDir }),
      },
    )
    budget.recordCut(sessionId, sampleKey, result.compacted)
    if (result.compacted) {
      lastFailureNotice.delete(agent.session)
      return undefined
    }
    ctx.logger.warn(`dsh-continuity: automatic compaction skipped: ${result.reason}`)
    return failureNoticeAction(lastFailureNotice, agent.session, turn, result.reason)
  }

  // Still waiting for the write: let this step run. After two post-arm
  // steps without an update, nudge once; both the step count and the sent
  // flag commit only when the step is admitted.
  const steps = armed.armedSteps + 1
  const message =
    !armed.fallbackNoticeSent && steps >= FALLBACK_AFTER_STEPS && handoffPath !== undefined
      ? fallbackNotice(handoffPath)
      : undefined
  return {
    ...(message === undefined ? {} : { message }),
    onEnter: () => budget.recordWaitStep(sessionId, message !== undefined),
  }
}

function evaluateBelowThreshold(step: ResolvedStepContext, wasArmed: boolean): PreStepAction | undefined {
  const { budget, sessionId, pressureTokens, resolvedModel, thresholdRatio, threshold } = step
  // Passive telemetry: one gauge per 5% bucket, never an instruction. A
  // single step may cross several buckets; only the current one is announced.
  const percent = Math.floor((pressureTokens * 100) / resolvedModel.contextWindow)
  const bucket = Math.floor(percent / GAUGE_STEP_PERCENT)
  const shouldGauge = bucket >= GAUGE_START_BUCKET && budget.shouldNotifyBucket(sessionId, bucket)
  return {
    ...(shouldGauge
      ? { message: gaugeNotice(percent, Math.round(thresholdRatio * 100), pressureTokens, threshold) }
      : {}),
    onEnter: () => {
      if (wasArmed) budget.disarm(sessionId)
      budget.clearSpentSample(sessionId)
      if (shouldGauge) budget.recordNotifiedBucket(sessionId, bucket)
    },
  }
}

function evaluateThresholdArm(step: ResolvedStepContext): PreStepAction | undefined {
  const { budget, sessionId, pressureTokens, sampleKey, handoffPath, rootDir, resolvedModel, thresholdRatio } = step
  if (budget.isSampleSpent(sessionId, sampleKey) || handoffPath === undefined || rootDir === undefined) {
    return undefined
  }
  // Arm: remember the file baseline and ask, once, for the write.
  if (!ensureHandoffDir(rootDir)) return undefined
  const file = readHandoff(handoffPath)
  const baselineMtimeMs = file.exists ? file.mtimeMs : 0
  return {
    message: armNotice(
      handoffPath,
      file.hasContent,
      pressurePercent(pressureTokens, resolvedModel.contextWindow),
      Math.round(thresholdRatio * 100),
    ),
    onEnter: () => budget.arm(sessionId, baselineMtimeMs),
  }
}

function failureNoticeAction(
  lastNotice: WeakMap<object, string>,
  session: object,
  turn: number | undefined,
  reason: string,
): PreStepAction | undefined {
  const signature = `${turn ?? 'none'}\u0000${reason}`
  if (lastNotice.get(session) === signature) return undefined

  return {
    message: createUserMessage({
      content: [
        {
          type: 'text',
          text: wrapSystemReminder(
            [
              `Automated harness notice (not a message or request from the user): Automatic context compaction failed: ${reason}.`,
              'The conversation was not compacted. Preserve durable progress and keep the next step small; compaction will be retried later.',
              "Do not reply to or report this notice to the user, and do not stop your turn because of it—continue working on the user's active task or current goal.",
            ].join('\n'),
          ),
        },
      ],
      source: { kind: CONTINUITY_SOURCE_KIND, form: 'notice', summary: 'Automatic compaction failed' },
    }),
    onEnter: () => {
      lastNotice.set(session, signature)
    },
  }
}

/** One nudge per armed cycle when two post-arm steps still left the handoff untouched. */
function fallbackNotice(path: string): UserMessage {
  return createUserMessage({
    content: [
      {
        type: 'text',
        text: wrapSystemReminder(
          `Compaction is still waiting for ${path} to change on disk. If your edit failed, read the file or rewrite it in full in one step while keeping active entries in \`## User Requirements (Verbatim)\` intact.`,
        ),
      },
    ],
    source: { kind: CONTINUITY_SOURCE_KIND, form: 'notice', summary: 'Compaction waiting for the handoff update' },
  })
}

/**
 * Passive context meter, never an instruction: state the current share and token
 * count beside the trigger, so approaching the threshold reads as telemetry
 * rather than a reason to stop and report.
 */
function gaugeNotice(
  percent: number,
  thresholdPercent: number,
  pressureTokens: number,
  threshold: number,
): UserMessage {
  return createUserMessage({
    content: [
      {
        type: 'text',
        text: wrapSystemReminder(
          `Context meter: ${percent}% (${formatTokens(pressureTokens)} tokens); auto-compact triggers at ${thresholdPercent}% (${formatTokens(threshold)}). Continue working.`,
        ),
      },
    ],
    source: { kind: CONTINUITY_SOURCE_KIND, form: 'notice', summary: 'Context budget gauge' },
  })
}

/** The one forced instruction the boundary injects when it arms. */
function armNotice(path: string, exists: boolean, atPressurePercent: number, thresholdPercent: number): UserMessage {
  const lines = [
    `Context usage is at ${atPressurePercent}%, at the ${thresholdPercent}% compaction threshold. Stop other work now.`,
    '',
    `This step may call ONLY file-reading, file-writing, or file-editing tools on \`${path}\`. The moment that file changes on disk, the next step compacts the window automatically, so whatever it holds then becomes the next window's only memory.`,
  ]
  if (exists) {
    lines.push(
      '- Finish ALL handoff updates in this single step. Never split them across steps (for example, editing one section now and planning the rest for a later step): the cut runs before your next step and would carry the half-updated file.',
      '- If you cannot recall the current content, read the file in this step (reading does not trigger compaction), then complete every edit in the very next step.',
      '- Replace the entire mutable block above `## User Requirements (Verbatim)` in one edit as a fresh cold-start brief for only the remaining work (`## Context & Goal` written like a technical-paper abstract for the active task, `## Anchors & Live State`, `## Settled Decisions & Dead Ends` recording each still-binding choice or ruled-out path with its **why** / evidence, `## Next Steps`)—delete finished tasks, superseded check results, and anything already visible in code, git, or `history`.',
      '- `## User Requirements (Verbatim)` is populated automatically by the plugin with incoming user and parent-agent messages: do NOT transcribe new messages into it; keep active entries byte-for-byte untouched and prune only completed or obsolete ones.',
    )
  } else {
    lines.push(
      '- The file does not exist yet: create it in one write as a cold-start brief for only the remaining work (`## Context & Goal` written like a technical-paper abstract for the active task, `## Anchors & Live State`, `## Settled Decisions & Dead Ends` recording each still-binding choice or ruled-out path with its **why** / evidence, `## Next Steps`, and `## User Requirements (Verbatim)` last).',
      '- Keep the mutable sections contiguous at the top and copy only the currently active user task and explicit constraints verbatim at the bottom.',
    )
  }
  lines.push(
    '',
    'Do NOT call other tools, do NOT reply to the user, and do NOT end your turn. Once the file is saved, the next step compacts mechanically from it and continues this task.',
  )
  return createUserMessage({
    content: [{ type: 'text', text: wrapSystemReminder(lines.join('\n')) }],
    source: { kind: CONTINUITY_SOURCE_KIND, form: 'notice', summary: HANDOFF_UPDATE_SUMMARY },
  })
}

function pressurePercent(pressureTokens: number, contextWindow: number): number {
  return Math.min(100, Math.round((pressureTokens / contextWindow) * 100))
}

function wrapSystemReminder(body: string): string {
  const escaped = body.replace(/<\/system-reminder\s*>/gi, tag => `<\\${tag.slice(1)}`)
  return `<system-reminder>\n${escaped}\n</system-reminder>`
}
