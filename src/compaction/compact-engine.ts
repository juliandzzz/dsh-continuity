/**
 * Mechanical compaction cut: replace the working surface with a checkpoint
 * pointer at `<rootDir>/handoffs/<scope>.md`, record `compaction/start`,
 * `compaction/summary`, and `compaction/end`, and verify token-window fit.
 */

import type { Agent, ModelSelection } from '@deepseek-ai/dsh-agent'
import {
  createUserMessage,
  type ContentBlock,
  type LlmRuntime,
  type Message,
  type UserMessage,
} from '@deepseek-ai/dsh-llm'
import {
  buildSessionHeader,
  checkSessionLog,
  type EpochHeader,
  type Session,
  type SessionEvent,
  type SessionSeq,
  type SurfaceIntent,
} from '@deepseek-ai/dsh-session'
import { ArraySessionData, type SessionDataService } from '@deepseek-ai/dsh-session-data'
import { Session as SessionImpl } from '@deepseek-ai/dsh-session-store'
import type { SessionProjectionMap, SessionProjectionRegistry } from '@deepseek-ai/dsh-session-projection'
import type {} from '../dsh-events.js'
import { buildEntries, surfaceEvents, type ProjectionReader, type SurfaceEntry } from '../session-runtime.js'
import { compactCheckpointSource, type CompactionBlockKind } from '../source.js'
import { renderHistoryWindows } from './checkpoint-history.js'
import type { CompactionProjectionState, CompactionWindow } from './compaction-projection.js'
import { handoffPathForSession, readHandoff } from './handoff.js'

export type CompactResult =
  | {
      readonly compacted: true
      readonly summarySeq: SessionSeq
      readonly shadowedCount: number
      readonly shadowedTokenCount: number
    }
  | { readonly compacted: false; readonly reason: string }

export interface CompactionServices {
  readonly sessionData: SessionDataService
  readonly sessionProjections: Pick<SessionProjectionRegistry, 'getProjections'>
  readonly tokenMeter: {
    measure(
      session: Session,
      requestHeader?: EpochHeader,
    ): {
      readonly totalTokens: number
      readonly surfaceTokens: number
    }
    estimateMessage(message: Message): number
    contextPressure(session: Session): { readonly pressureTokens?: number }
  }
}

export interface CompactSessionOptions {
  readonly modelSelection: Readonly<ModelSelection>
  readonly contextWindow: number
  readonly signal?: AbortSignal | undefined
  readonly turn?: number | undefined
  readonly rootDir?: string | undefined
  readonly sourceCommandId?: string | undefined
  /**
   * True when the handoff was written/updated for this compaction cycle.
   * Forced cuts and `/compact --now` pass false.
   */
  readonly handoffUpdated: boolean
  /** Pre-derived surface entries when the caller already inspected the working surface. */
  readonly entries?: readonly SurfaceEntry[] | undefined
}

export async function resolveCompactionModel(
  llm: Pick<LlmRuntime, 'resolveModelInfo'>,
  selection: Readonly<ModelSelection>,
  signal: AbortSignal,
): Promise<Result<{ readonly modelSelection: Readonly<ModelSelection>; readonly contextWindow: number }>> {
  const modelSelection = { ...selection }
  const contextWindow = (await llm.resolveModelInfo(modelSelection.provider, modelSelection.model, signal)).context
    ?.contextWindow
  if (contextWindow === undefined) return err('the model context capacity is unavailable')
  if (!Number.isSafeInteger(contextWindow) || contextWindow <= 0) {
    return err(`contextWindow (${contextWindow}) must be a positive safe integer`)
  }

  return ok({ modelSelection, contextWindow })
}

/**
 * Cut the working window at the handoff on disk, inside the agent's serialized
 * loop or maintenance phase.
 *
 * The cut is mechanical: it reads `<rootDir>/handoffs/<scope>.md` and never
 * requests a model completion. A missing or empty file still cuts; the pointer
 * then tells the next window to rebuild it from `history`. An oversized
 * pointer window leaves the surface untouched and records the reason.
 */
export async function compactSession(
  projection: ProjectionReader<CompactionProjectionState>,
  services: CompactionServices,
  agent: Agent,
  options: CompactSessionOptions,
): Promise<CompactResult> {
  if (options.rootDir === undefined) {
    return { compacted: false, reason: 'a handoff directory is required to compact' }
  }

  const session = agent.session
  const { windows, loadedSkills } = projection.stateOf(session)
  const entries = options.entries ?? buildEntries(session, surfaceEvents(session))

  const replacementStartIndex = findCompactionReplacementStart(entries)
  if (replacementStartIndex === undefined) {
    return { compacted: false, reason: 'there is no working context to compact' }
  }

  const handoffPath = handoffPathForSession(options.rootDir, session.id)
  const file = readHandoff(handoffPath)
  const handoff: HandoffSnapshot = {
    path: handoffPath,
    content: file.content ?? '',
    present: file.hasContent,
    updated: options.handoffUpdated,
  }

  const compactionId = newCompactionId(session)
  const startedAt = Date.now()
  const startEvent = session.append('compaction/start', {
    compactionId,
    ...(options.sourceCommandId === undefined ? {} : { sourceCommandId: options.sourceCommandId }),
    turn: options.turn ?? null,
  })
  const clock: CompactionClock = { startedAt, commitStartedAt: Date.now() }

  const todoKey = 'todos' as keyof SessionProjectionMap
  const snapshot = services.sessionProjections.getProjections(session, [todoKey]).values as Record<string, unknown>
  const result = commitCompaction(session, entries, { handoff, windows, loadedSkills, compactionId }, startEvent, {
    sessionData: services.sessionData,
    tokenMeter: services.tokenMeter,
    contextWindow: options.contextWindow,
    replacementStartIndex,
    route: options.modelSelection,
    todos: snapshot.todos,
  })

  return finishCompaction(session, startEvent, clock, result)
}

/** Keep a system head, including an empty one, outside the replacement range. */
export function findCompactionReplacementStart(entries: readonly SurfaceEntry[]): number | undefined {
  const replacementStartIndex = entries[0]?.event.type === 'system/message' ? 1 : 0
  return entries.length > replacementStartIndex ? replacementStartIndex : undefined
}

export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export type Result<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly error: string }

export function ok<T>(value: T): Result<T> {
  return { ok: true, value }
}

export function err(error: string): Result<never> {
  return { ok: false, error }
}

interface CompactCommitDetails {
  readonly summarySeq: SessionSeq
  readonly shadowedCount: number
  readonly shadowedTokenCount: number
}

/** What the cut found on disk, which the pointer message reports. */
interface HandoffSnapshot {
  readonly path: string
  readonly content: string
  readonly present: boolean
  readonly updated: boolean
}

interface CompactionInput {
  readonly handoff: HandoffSnapshot
  readonly windows: readonly CompactionWindow[]
  readonly loadedSkills: readonly string[]
  readonly compactionId: string
}

interface CommitOptions {
  readonly sessionData: CompactionServices['sessionData']
  readonly tokenMeter: CompactionServices['tokenMeter']
  readonly contextWindow: number
  readonly replacementStartIndex: number
  readonly route: Readonly<ModelSelection>
  readonly todos: unknown
}

interface CompactionClock {
  readonly startedAt: number
  readonly commitStartedAt: number
}

/** Identity of one compaction transaction and of the summary it commits. */
function newCompactionId(session: Session): string {
  return `compact-${String(session.id).slice(0, 8)}-${Date.now()}-${session.seq}`
}

function commitCompaction(
  session: Session,
  entries: readonly SurfaceEntry[],
  input: CompactionInput,
  startEvent: SessionEvent<'compaction/start'>,
  options: CommitOptions,
): Result<CompactCommitDetails> {
  const { sessionData, tokenMeter, contextWindow, replacementStartIndex, route, todos } = options
  const { handoff, windows, loadedSkills } = input
  const shadowedEntries = entries.slice(replacementStartIndex)

  const message = buildCompactionMessage(
    handoff,
    windows,
    loadedSkills,
    shadowedEntries,
    todos,
    input.compactionId,
    startEvent.data.sourceCommandId,
  )
  if (!message.ok) return message

  const capacity = ensureCheckpointFits(session, entries, message.value, sessionData, tokenMeter, route, contextWindow)
  if (!capacity.ok) return capacity

  const shadowedTokens = estimateMessages(
    tokenMeter,
    shadowedEntries.map(entry => entry.message),
  )
  if (!shadowedTokens.ok) return shadowedTokens

  const { compactionId, sourceCommandId } = startEvent.data
  const shadowedSeqs = shadowedEntries.map(entry => entry.seq)
  const shadowedRange = {
    start: shadowedEntries[0]!.seq,
    end: shadowedEntries[shadowedEntries.length - 1]!.seq,
  }

  const summaryMarkdown = handoff.present
    ? handoff.content
    : `_(No handoff document on disk at \`${handoff.path}\` when this window was compacted.)_`
  const summaryEvent = session.append('compaction/summary', {
    // Generation-owned identity: the harness rejects a summary that cannot
    // name its own compaction when it reloads the log.
    compactionId,
    ...(sourceCommandId === undefined ? {} : { sourceCommandId }),
    summary: [{ type: 'text' as const, text: summaryMarkdown }],
    shadowedRange,
    shadowedSeqs,
    shadowedTokenCount: shadowedTokens.value,
    provider: route.provider,
    model: route.model,
  })

  // The replacement cites its start marker, summary, and every shadowed node.
  const surfaceIntent: SurfaceIntent<'user/message'> = {
    surfaceOp: { op: 'replace', startSeq: shadowedRange.start, endSeq: shadowedRange.end },
    sourceEventSeqs: [startEvent.seq, summaryEvent.seq, ...shadowedSeqs],
  }
  session.append('user/message', message.value, surfaceIntent)
  return ok({
    summarySeq: summaryEvent.seq,
    shadowedCount: shadowedEntries.length,
    shadowedTokenCount: shadowedTokens.value,
  })
}

/** Assemble the pointer message that opens the next window. */
function buildCompactionMessage(
  handoff: HandoffSnapshot,
  windows: readonly CompactionWindow[],
  loadedSkills: readonly string[],
  shadowedEntries: readonly SurfaceEntry[],
  todos: unknown,
  compactionId: string,
  sourceCommandId?: string,
): Result<UserMessage> {
  const start = shadowedEntries[0]!.seq
  const end = shadowedEntries[shadowedEntries.length - 1]!.seq

  const pointer: string[] = [
    '[CONTEXT COMPACTED]',
    '',
    `Previous turns were compacted (seq ${start}..${end}, ${shadowedEntries.length} messages). Full original messages remain accessible via \`history\`.`,
    '',
    '## Required First Step',
    `Before planning, answering, or modifying any files, read \`${handoff.path}\` to restore the active goal, explicit user constraints, and starting anchors.`,
    `Keep maintaining \`${handoff.path}\` as a cold-start brief for only the remaining work: rewrite the mutable block fresh as state shifts and delete finished or superseded details.`,
    ...(loadedSkills.length === 0
      ? []
      : [
          `Reload any previously loaded skills that still match the remaining work (${formatSkillNames(loadedSkills)}) via \`skill\`.`,
        ]),
  ]

  const warning = handoffWarning(handoff, start, end)
  if (warning !== undefined) pointer.push('', warning)

  const historyIndex = renderHistoryWindows(windows)
  const history: string[] = [
    '## History Index',
    historyIndex.length === 0 ? '(no earlier windows)' : historyIndex,
    '',
    'Use `history({ item_id: "i<seq>" })` whenever you need to verify exact past messages, tool outputs, or non-text attachments.',
  ]

  const hostState: string[] = [
    '## Host State',
    `- Todos: ${formatTodos(todos)}`,
    '- Goal: Call `get_goal` if you need to check or update the session goal.',
    loadedSkills.length === 0
      ? '- Skills: Previously loaded skill instructions were compacted; call `skill` for any skill matching the remaining work.'
      : `- Skills: Previously loaded in this session: ${formatSkillNames(loadedSkills)} (instructions compacted). Call \`skill\` to reload any matching the remaining work.`,
  ]

  const blocks: { kind: CompactionBlockKind; content: ContentBlock }[] = [
    { kind: 'handoff-pointer', content: { type: 'text', text: `${pointer.join('\n')}\n\n` } },
    { kind: 'history-index', content: { type: 'text', text: `${history.join('\n')}\n\n` } },
    { kind: 'host-state', content: { type: 'text', text: hostState.join('\n') } },
  ]

  const source = compactCheckpointSource(compactionId, {
    ...(sourceCommandId === undefined ? {} : { sourceCommandId }),
    blockKinds: blocks.map(block => block.kind),
  })
  return captureSyncFailure(() => createUserMessage({ content: blocks.map(block => block.content), source }))
}

/** One loud line when the cut did not wait for, or could not find, the handoff. */
function handoffWarning(handoff: HandoffSnapshot, start: number, end: number): string | undefined {
  if (handoff.present && handoff.updated) return undefined
  if (!handoff.present) {
    return `**WARNING: \`${handoff.path}\` was missing or empty when this window was compacted. Query \`history\` for the tail of the shadowed range (seq ${start}..${end}) and rebuild the file before planning or editing anything else.**`
  }
  return `**WARNING: this window was compacted before \`${handoff.path}\` was updated. The file may be behind the shadowed range (seq ${start}..${end}); verify those events with \`history\` before planning or editing anything else.**`
}

function formatTodos(todos: unknown): string {
  if (todos === undefined || todos === null) return '(none)'
  if (Array.isArray(todos) && todos.length === 0) return '(none)'
  return JSON.stringify(todos)
}

function formatSkillNames(skills: readonly string[]): string {
  return skills.map(name => `\`${name}\``).join(', ')
}

function ensureCheckpointFits(
  session: Session,
  entries: readonly SurfaceEntry[],
  checkpoint: UserMessage,
  sessionData: CompactionServices['sessionData'],
  tokenMeter: CompactionServices['tokenMeter'],
  route: Readonly<ModelSelection>,
  contextWindow: number,
): Result<void> {
  const currentHeader = session.requestHeader()
  const config = { ...currentHeader?.config, ...route }
  if (route.reasoningEffort === undefined) delete config.reasoningEffort
  const requestHeader: EpochHeader = { ...currentHeader, config }

  const before = captureSyncFailure(() => tokenMeter.measure(session, requestHeader))
  if (!before.ok) return before

  // In-memory, unpublished Session: nothing is stored or announced.
  const preview = SessionImpl.fromData(
    new ArraySessionData(
      checkSessionLog(session.id, buildSessionHeader(session.id), undefined, undefined, 'snapshot'),
      sessionData,
    ),
    { mode: 'create' },
  )
  const head = entries[0]?.event
  if (head?.type === 'system/message') {
    preview.append('system/message', head.data, { surfaceOp: 'append' })
  }
  preview.append('user/message', checkpoint, { surfaceOp: 'append' })

  const replacement = captureSyncFailure(() => tokenMeter.measure(preview, requestHeader))
  if (!replacement.ok) return replacement

  const projected = before.value.totalTokens - before.value.surfaceTokens + replacement.value.surfaceTokens
  if (projected > contextWindow) {
    return err(
      `the compacted surface would use about ${projected} tokens, above the ${contextWindow}-token context capacity`,
    )
  }
  return ok(undefined)
}

function estimateMessages(
  tokenMeter: CompactionServices['tokenMeter'],
  messages: readonly (Message | null)[],
): Result<number> {
  let total = 0
  for (const message of messages) {
    if (message === null) continue
    const tokens = captureSyncFailure(() => tokenMeter.estimateMessage(message))
    if (!tokens.ok) return tokens
    total += tokens.value
  }
  return ok(total)
}

function finishCompaction(
  session: Session,
  startEvent: SessionEvent<'compaction/start'>,
  clock: CompactionClock,
  result: Result<CompactCommitDetails>,
): CompactResult {
  if (!result.ok) {
    recordCompactionEnd(session, startEvent, clock, result.error)
    return { compacted: false, reason: result.error }
  }
  recordCompactionEnd(session, startEvent, clock)
  return { compacted: true, ...result.value }
}

function recordCompactionEnd(
  session: Session,
  startEvent: SessionEvent<'compaction/start'>,
  clock: CompactionClock,
  error?: string,
): void {
  session.append('compaction/end', {
    compactionId: startEvent.data.compactionId,
    ...(startEvent.data.sourceCommandId === undefined ? {} : { sourceCommandId: startEvent.data.sourceCommandId }),
    turn: startEvent.data.turn,
    ...(error === undefined ? {} : { error }),
    timing: {
      totalMs: Date.now() - clock.startedAt,
      commitMs: Date.now() - clock.commitStartedAt,
    },
  })
}

function captureSyncFailure<T>(operation: () => T): Result<T> {
  try {
    return ok(operation())
  } catch (error) {
    return err(messageOf(error))
  }
}
