import { Context } from '@deepseek-ai/cordis'
import { type Agent } from '@deepseek-ai/dsh-agent'
import { ToolCallId, createToolResultMessage, createUserMessage, type Message } from '@deepseek-ai/dsh-llm'
import { SessionId, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession, TestSessionDataService } from './test-session.js'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import type { ProjectionHandle } from '@deepseek-ai/dsh-session-projection'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import type { ToolExecutionResult } from '@deepseek-ai/dsh-tools'
import * as HistoryNotes from '../../src/index.js'
import type { CompactionServices } from '../../src/compaction/compaction.js'
import {
  compactionProjectionDefinition,
  type CompactionProjectionState,
} from '../../src/compaction/compaction-projection.js'
import { installSessionLogs, sessionLogRegistry } from './session-log-fixture.js'
import { onTempCleanup, tempRoot } from './temp-root.js'

export const testSignal = new AbortController().signal
export const testModelSelection = { provider: 'test', model: 'test-model' }

export function testTokenMeter(
  totalTokens: () => number,
  estimateMessage: (message: Message) => number,
  pressureTokens?: () => number | undefined,
): CompactionServices['tokenMeter'] & {
  contextPressure(session: Session): { readonly pressureTokens?: number }
} {
  return {
    estimateMessage,
    contextPressure() {
      const pressure = pressureTokens === undefined ? undefined : pressureTokens()
      return pressure === undefined ? {} : { pressureTokens: pressure }
    },
    measure(session) {
      const events = session.snapshotEvents()
      const nodes = session.surface.nodes.map(seq => {
        const message = session.deriveEventMessage(events[Number(seq)]!)
        return { seq, tokens: message === null ? 0 : estimateMessage(message) }
      })
      const surfaceTokens = nodes.reduce((total, node) => total + node.tokens, 0)
      return { totalTokens: totalTokens(), surfaceTokens, nodes }
    },
  }
}

/** Read the compaction services installed by a test harness. */
export function compactionServices(ctx: Context): CompactionServices {
  const tokenMeter = ctx.get('tokenMeter') as CompactionServices['tokenMeter'] | undefined
  if (!tokenMeter) throw new Error('test harness has no compaction services')
  return { tokenMeter, sessionData: ctx.sessionData, sessionProjections: ctx.sessionProjections }
}

export let callSeq = 0

/** Mount SystemPrompt, ToolRuntime, native execution, and the plugin on one context. */
export async function mountPlugins(ctx: Context, dir: string, config: Record<string, unknown> = {}): Promise<void> {
  await ctx.plugin(TestSessionDataService)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(NativeToolRegistry)
  await ctx.plugin(HistoryNotes, { ...config, rootDir: dir })
  onTempCleanup(() => ctx.fiber.dispose())
}

/** A second context over an existing plugin root, as a process restart would build. */
export async function resumeContext(dir: string): Promise<Context> {
  const ctx = new Context()
  installSessionLogs(ctx, dir)
  await mountPlugins(ctx, dir)
  return ctx
}

/** Mount the plugin under a fresh temp root with a fake durable session-log service. */
export async function setup(
  config: Record<string, unknown> = {},
  beforePlugins?: (ctx: Context) => void,
): Promise<{
  ctx: Context
  dir: string
  projection: ProjectionHandle<CompactionProjectionState>
}> {
  const dir = await tempRoot('dsh-continuity-')
  const { rootDir: _, ...restConfig } = config
  const ctx = new Context()
  installSessionLogs(ctx, dir)
  beforePlugins?.(ctx)
  await mountPlugins(ctx, dir, restConfig)
  const projection = await ctx.sessionProjections.register(compactionProjectionDefinition)
  return { ctx, dir, projection }
}

/** A structurally sufficient agent fake carrying the session identity. */
export function fakeAgent(id: string): Agent {
  const sessionId = SessionId(id)
  return { id: sessionId, session: { id: sessionId } } as unknown as Agent
}

/** Dispatch one native tool call, as the agent loop would. */
export async function execute(ctx: Context, name: string, args: unknown, agent?: Agent): Promise<ToolExecutionResult> {
  const callId = ToolCallId(`hn-test-${++callSeq}`)
  const encodedArguments = JSON.stringify(args)
  if (encodedArguments === undefined) throw new TypeError('Native tool fixture arguments must encode as JSON')

  const batch = await ctx.tools.execute({
    calls: [{ type: 'tool-call', id: callId, name, arguments: encodedArguments }],
    signal: testSignal,
    ...(agent !== undefined ? { agent } : {}),
  })
  const outcome = batch.results[0]
  if (outcome === undefined) throw new Error('Native executor omitted the fixture tool result')
  return outcome.result
}

/** The canonical value of a successful result. */
export function valueOf<T>(result: ToolExecutionResult): T {
  if (result.isError) throw new Error(`unexpected tool error: ${result.error.message}`)
  return result.value as T
}

/** The normalized message of a failed result. */
export function errorOf(result: ToolExecutionResult): string {
  if (!result.isError) throw new Error('expected a tool error result')
  return result.error.message
}

/** The rendered model-facing text of a result. */
export function textOf(result: ToolExecutionResult): string {
  return result.content.map(block => (block.type === 'text' ? block.text : '')).join('')
}

/** A live session with the plugin's listeners driven manually. */
export function newSession(id: string): Session {
  return createTestSession(SessionId(id))
}

/** Announce a session to the plugin (backfill) as `session/created` would. */
export function announce(ctx: Context, session: Session): void {
  sessionLogRegistry(ctx)?.register(session)
  ctx.emit('session/created', session)
}

/**
 * Journal seq of the newest published surface message.
 *
 * Test convenience for evidence pointers: a queued model answer is built when
 * the provider call happens, so reading this then names a message the model was
 * actually shown this round.
 */
export let lastSurfaceSeq = 0

/** Publish one appended event to the plugin as the firehose would. */
export function publish(ctx: Context, session: Session, event: SessionEvent): void {
  if (event.surfaceOp !== undefined) lastSurfaceSeq = Number(event.seq)
  ctx.emit('session/event', session, event)
}

/** Publish a `compaction/summary` boundary for a bare session id, as the firehose would. */
export function compaction(ctx: Context, id: string): void {
  ctx.emit(
    'session/event',
    { id: SessionId(id) } as unknown as Session,
    { type: 'compaction/summary' } as unknown as SessionEvent,
  )
}

/** Append a user message and publish it. */
export function say(ctx: Context, session: Session, text: string, sourceKind = 'user'): SessionEvent {
  const event = session.append(
    'user/message',
    createUserMessage({
      content: [{ type: 'text', text }],
      source: { kind: sourceKind } as never,
    }),
    { surfaceOp: 'append' },
  )
  publish(ctx, session, event)
  return event
}

/** Append a tool call and publish it. */
export function callTool(ctx: Context, session: Session, name: string, args: string, call: string): SessionEvent {
  const event = session.append('tool/call', {
    turn: 1,
    step: 1,
    callId: ToolCallId(call),
    name,
    arguments: args,
  })
  publish(ctx, session, event)
  return event
}

/** Append a tool result and publish it; pass `error` for a failed result. */
export function answerTool(
  ctx: Context,
  session: Session,
  call: string,
  text: string,
  error?: { name: string; code?: string },
): SessionEvent {
  const message = createToolResultMessage({
    callId: ToolCallId(call),
    content: [{ type: 'text', text }],
    isError: error !== undefined,
  })
  const event = session.append(
    'tool/result',
    {
      turn: 1,
      step: 1,
      message,
      ...(error !== undefined ? { error } : {}),
    } as never,
    { surfaceOp: 'append' },
  )
  publish(ctx, session, event)
  return event
}

/** Publish a compaction boundary, optionally with a rendered checkpoint. */
export const TEST_HANDOFF = [
  '## Context & Goal',
  '',
  'A focused test fixture for handoff compaction.',
  '',
  '## Anchors & Live State',
  '',
  'wip',
  '',
  '## Settled Decisions & Dead Ends',
  '',
  'none',
  '',
  '## Next Steps',
  '',
  'continue',
  '',
  '## User Requirements (Verbatim)',
  '',
  'Do the thing the user asked for.',
].join('\n')

/** Publish a compaction boundary; `text` becomes both the handoff and the indexed item. */
export function compact(ctx: Context, session: Session, tokens: number, text?: string): void {
  const event = session.append('compaction/summary', {
    compactionId: `fixture-compaction-${String(session.seq)}`,
    summary: [{ type: 'text', text: text ?? '' }],
    shadowedRange: { start: 0, end: 1 },
    shadowedSeqs: [0, 1],
    shadowedTokenCount: tokens,
    provider: 'test',
    model: 'test-model',
  })
  publish(ctx, session, event)
}

/** Wait for the recorder's per-scope write tail to settle (all writes are fire-and-forget). */
export async function settle(): Promise<void> {
  await new Promise(resolve => {
    setTimeout(resolve, 20)
  })
}
