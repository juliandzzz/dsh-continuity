import { describe, expect, it } from 'vitest'
import { existsSync, mkdirSync, readFileSync, unlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import { agentEvents, type Agent } from '@deepseek-ai/dsh-agent'
import {
  createAssistantMessage,
  createSystemMessage,
  createUserMessage,
  type Message,
  type UserMessage,
} from '@deepseek-ai/dsh-llm'
import { SessionId, type SessionEvent, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession } from '../fixtures/test-session.js'
import type { CommandInvocation } from '@deepseek-ai/dsh-commands'
import { handoffPathForSession } from '../../src/compaction/handoff.js'
import * as HistoryNotes from '../../src/index.js'
import { isCompactCheckpointSource } from '../../src/source.js'
import {
  setup,
  fakeAgent,
  announce,
  publish,
  say,
  testModelSelection,
  testTokenMeter,
  testSignal,
} from '../fixtures/fixtures.js'

const contentText = (message: Message): string =>
  (message.content as readonly { type: string; text?: string }[]).map(block => block.text ?? '').join('')

/** Marker that only the agent-written handoff body carries. */
const HANDOFF_MARKER = 'WRITE-THEN-CUT HANDOFF BODY'

/** A structurally valid handoff document. */
function handoffDocument(marker: string): string {
  return [
    '## Context & Goal',
    '',
    `Change compaction behavior and carry the marker ${marker}.`,
    '',
    '## Anchors & Live State',
    '',
    'Editing the compaction engine.',
    '',
    '## Settled Decisions & Dead Ends',
    '',
    'Removed the auxiliary finalization call.',
    '',
    '## Next Steps',
    '',
    'Run the suite.',
    '',
    '## User Requirements (Verbatim)',
    '',
    marker,
  ].join('\n')
}

function summaries(session: Session): SessionEvent<'compaction/summary'>[] {
  return session
    .snapshotEvents()
    .filter((event): event is SessionEvent<'compaction/summary'> => event.type === 'compaction/summary')
}

function lastSummary(session: Session): SessionEvent<'compaction/summary'> {
  const summary = summaries(session).at(-1)
  if (summary === undefined) throw new Error('expected a compaction summary')
  return summary
}

function lastEnd(session: Session): SessionEvent<'compaction/end'> {
  const end = session
    .snapshotEvents()
    .filter((event): event is SessionEvent<'compaction/end'> => event.type === 'compaction/end')
    .at(-1)
  if (end === undefined) throw new Error('expected a compaction end event')
  return end
}

/** Text of the newest surface message, which is the pointer after a cut. */
function pointerText(session: Session): string {
  const pointer = session.deriveMessages().at(-1)
  if (pointer === undefined) throw new Error('expected a surface message')
  return contentText(pointer)
}

interface BudgetHarness {
  readonly ctx: Context
  readonly dir: string
  readonly session: Session
  readonly agent: Agent
  readonly warns: string[]
  readonly streamRequests: number
  readonly handoffPath: string
  /** Settle a new provider usage sample (appends an `assistant/message` carrying `usage`). */
  readonly setUsed: (tokens: number) => void
  /** Update the mocked context window without settling a new usage request. */
  readonly setWindow: (window: number | undefined) => void
  /** Update the volatile `tokenBudget.thresholdRatio` live without restarting the plugin. */
  readonly setThresholdRatio: (ratio: number) => Promise<void>
  readonly runStep: (
    turn?: number,
    step?: number,
    messages?: UserMessage[],
  ) => Promise<{ decision: unknown; messages: UserMessage[] }>
  /** Write the handoff the main-loop agent would write; `skewMs` controls its mtime. */
  readonly writeHandoff: (text: string, skewMs?: number) => void
  /** Run the registered `/compact` command handler. */
  readonly runCompactCommand: (rawInput?: string) => Promise<{ kind: string; text?: string }>
}

function enteredMessages(decision: unknown): UserMessage[] {
  const value = decision as { kind: string; messages?: UserMessage[] }
  if (value.kind !== 'enter' || value.messages === undefined) {
    throw new Error(`expected the pre-step to enter, received ${value.kind}`)
  }
  return value.messages
}

interface BudgetOptions {
  readonly used: number
  readonly providerUsage?: number | undefined
  readonly window?: number | undefined
  readonly thresholdRatio?: number | undefined
  readonly enabled?: boolean
  readonly legacyReminderRatio?: boolean
}

let harnessSeq = 0

/**
 * Mount the write-then-cut boundary over a real session surface.
 *
 * The boundary arms at `floor(contextWindow * thresholdRatio)`, injects one
 * reminder, and cuts mechanically on a later step. `streamRequests` counts every
 * `llm.stream` call so any auxiliary model request fails the test.
 */
async function budgetSetup(options: BudgetOptions): Promise<BudgetHarness> {
  const id = `sess-budget-${++harnessSeq}`
  const state = { used: options.used, window: options.window, thresholdRatio: options.thresholdRatio }
  const reported = 'providerUsage' in options ? { tokens: options.providerUsage } : undefined
  const settle = (): number | undefined => (reported === undefined ? state.used : reported.tokens)
  const streamRequests = { count: 0 }
  const registered: Array<{ name: string; handler: (invocation: CommandInvocation) => unknown }> = []

  const { ctx, dir } = await setup(
    {
      // The boundary is under test: no awareness projection may inject messages.
      memory: { enabled: false },
      tokenBudget: {
        enabled: options.enabled ?? true,
        ...(options.thresholdRatio !== undefined ? { thresholdRatio: options.thresholdRatio } : {}),
      },
    },
    context => {
      context.provide('commands', {
        register(definition: { name: string; handler: (invocation: CommandInvocation) => unknown }) {
          registered.push(definition)
          return () => undefined
        },
      })
      context.provide(
        'tokenMeter',
        testTokenMeter(
          () => state.used,
          (message: Message) => Math.ceil(contentText(message).length / 4) + 8,
          settle,
        ),
      )
      context.provide('llm', {
        resolveModelInfo: async () =>
          state.window === undefined ? { context: {} } : { context: { contextWindow: state.window } },
        stream: async function* () {
          streamRequests.count += 1
          yield { type: 'text-delta' as const, index: 0, text: handoffDocument('SYNTHESIZED') }
          yield { type: 'finish' as const, reason: { kind: 'stop' as const } }
        },
      })
    },
  )

  const warns: string[] = []
  ctx.logger.warn = ((message: unknown) => {
    warns.push(String(message))
  }) as never

  const session = createTestSession(SessionId(id))
  announce(ctx, session)
  session.append('turn/start', { turn: 1 })
  session.append('step/start', { turn: 1, step: 1 })
  const system = session.append(
    'system/message',
    { turn: 1, step: 1, message: createSystemMessage('Keep working.') },
    { surfaceOp: 'append' },
  )
  publish(ctx, session, system)
  say(ctx, session, 'Do the work.')
  const assistant = session.append(
    'assistant/message',
    {
      turn: 1,
      step: 1,
      message: createAssistantMessage({
        source: { provider: 'test', model: 'test-model' },
        content: [{ type: 'text', text: 'Working.' }],
      }),
      stream: [],
      ...(settle() === undefined
        ? {}
        : { usage: { inputTokens: settle()!, outputTokens: 1, totalTokens: settle()! + 1 } }),
    },
    { surfaceOp: 'append' },
  )
  publish(ctx, session, assistant)

  const agent = Object.assign(fakeAgent(id), {
    session,
    options: { provider: 'test', model: 'test-model' },
    ctx,
    runMaintenance: async (task: (signal: AbortSignal) => Promise<unknown>) => task(new AbortController().signal),
  }) as unknown as Agent
  await ctx.serial('agent/created', { agent, source: 'startup' })

  const handoffPath = handoffPathForSession(dir, session.id)
  const writeHandoff = (text: string, skewMs = 10_000): void => {
    mkdirSync(dirname(handoffPath), { recursive: true })
    writeFileSync(handoffPath, text, 'utf8')
    const stamp = (Date.now() + skewMs) / 1000
    utimesSync(handoffPath, stamp, stamp)
  }

  const runStep = async (turn = 2, step = 1, messages?: UserMessage[]) => {
    const input = messages ?? [
      createUserMessage({ content: [{ type: 'text', text: 'Next request.' }], source: { kind: 'user' } }),
    ]
    const decision = await agentEvents(ctx, agent).waterfall(
      'agent/pre-step',
      { agent, messages: input, turn, step, signal: testSignal, modelSelection: testModelSelection } as never,
      async () => ({ kind: 'enter' as const, messages: input }),
    )
    return { decision, messages: input }
  }

  const runCompactCommand = async (rawInput = ''): Promise<{ kind: string; text?: string }> => {
    const compact = registered.find(candidate => candidate.name === 'compact')
    if (compact === undefined) throw new Error('the /compact command was not registered')
    return (await compact.handler({
      agent,
      rawInput,
      attachments: [],
      signal: testSignal,
      commandId: 'cmd-test',
    } as unknown as CommandInvocation)) as { kind: string; text?: string }
  }

  return {
    ctx,
    dir,
    session,
    agent,
    warns,
    get streamRequests() {
      return streamRequests.count
    },
    handoffPath,
    setUsed: tokens => {
      state.used = tokens
      const settled = session.append(
        'assistant/message',
        {
          turn: 2,
          step: 1,
          message: createAssistantMessage({
            source: { provider: 'test', model: 'test-model' },
            content: [{ type: 'text', text: 'Settled.' }],
          }),
          stream: [],
          usage: { inputTokens: tokens, outputTokens: 1, totalTokens: tokens + 1 },
        },
        { surfaceOp: 'append' },
      )
      publish(ctx, session, settled)
    },
    setWindow: window => {
      state.window = window
    },
    setThresholdRatio: async ratio => {
      state.thresholdRatio = ratio
      const [fiber] = ctx.registry.get(HistoryNotes)?.fibers ?? []
      if (!fiber) throw new Error('expected HistoryNotes child fiber')
      const raw = (fiber.rawConfig ?? {}) as Record<string, unknown>
      await fiber.update(
        {
          ...raw,
          tokenBudget: { ...(raw.tokenBudget as Record<string, unknown>), thresholdRatio: ratio },
        },
        true,
      )
    },
    runStep,
    writeHandoff,
    runCompactCommand,
  }
}

describe('write-then-cut compaction boundary', () => {
  it('arms at the threshold and injects one forced write reminder', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    const { decision } = await harness.runStep()

    const entered = enteredMessages(decision)
    expect(entered).toHaveLength(2)
    const reminder = contentText(entered[1]!)
    expect(reminder).toMatch(/^<system-reminder>\n/)
    expect(reminder).toMatch(/\n<\/system-reminder>$/)
    expect(reminder).toContain('Context usage is at 20%')
    expect(reminder).toContain('ONLY file-reading, file-writing, or file-editing tools')
    expect(reminder).toContain(harness.handoffPath)
    expect(reminder).toContain('## Context & Goal')
    expect(reminder).toContain('technical-paper abstract for the active task')
    expect(reminder).toContain('## User Requirements (Verbatim)')
    expect(reminder).toContain('Finish ALL handoff updates in this single step')
    expect(reminder).toContain('populated automatically by the plugin')
    expect(reminder).toContain('compacts the window automatically')
    expect(reminder).toContain('cold-start brief for only the remaining work')
    expect(reminder).toContain('Do NOT call other tools, do NOT reply to the user, and do NOT end your turn')
    expect(entered[1]!.source).toMatchObject({ form: 'notice' })

    // The reminder step never cuts, and the window is untouched.
    expect(summaries(harness.session)).toHaveLength(0)
    expect(harness.session.deriveMessages()).toHaveLength(3)
    expect(harness.streamRequests).toBe(0)
  })

  it('instructs the model to create the handoff when it was removed from disk', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    unlinkSync(harness.handoffPath)
    const { decision } = await harness.runStep()

    const reminder = contentText(enteredMessages(decision)[1]!)
    expect(reminder).toContain('The file does not exist yet')
    // The create list keeps the verbatim block last.
    expect(reminder.indexOf('## Anchors & Live State')).toBeLessThan(
      reminder.indexOf('## User Requirements (Verbatim)'),
    )
  })

  it('does not repeat the reminder while it waits, and cuts once the file is written', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    const first = await harness.runStep()
    publish(
      harness.ctx,
      harness.session,
      harness.session.append('user/message', enteredMessages(first.decision)[1]!, { surfaceOp: 'append' }),
    )

    // A later step in the same window passes without another reminder or a cut.
    const second = await harness.runStep(2, 2)
    expect(enteredMessages(second.decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)

    // The agent writes the file; the next step cuts mechanically, with no LLM.
    harness.writeHandoff(handoffDocument(HANDOFF_MARKER))
    const cut = await harness.runStep(2, 3)
    expect(enteredMessages(cut.decision)).toEqual(cut.messages)

    expect(harness.streamRequests).toBe(0)
    expect(summaries(harness.session)).toHaveLength(1)
    expect(lastSummary(harness.session).data.summary).toEqual([{ type: 'text', text: handoffDocument(HANDOFF_MARKER) }])
    expect(readFileSync(harness.handoffPath, 'utf8')).toBe(handoffDocument(HANDOFF_MARKER))

    const surface = harness.session.deriveMessages()
    expect(surface).toHaveLength(2)
    expect(surface[0]?.role).toBe('system')
    expect(isCompactCheckpointSource(surface[1]?.source)).toBe(true)
    const pointer = pointerText(harness.session)
    expect(pointer).toContain('[CONTEXT COMPACTED]')
    expect(pointer).toContain(`read \`${harness.handoffPath}\``)
    expect(pointer).not.toContain('WARNING')
    expect(pointer).toContain('## History Index')
    expect(pointer).toContain('## Host State')
    expect(pointer).not.toContain(HANDOFF_MARKER)

    const summary = lastSummary(harness.session)
    expect(Object.keys(summary.data).sort()).toEqual([
      'compactionId',
      'model',
      'provider',
      'shadowedRange',
      'shadowedSeqs',
      'shadowedTokenCount',
      'summary',
    ])
    const timing = lastEnd(harness.session).data.timing
    expect(timing).toEqual({ totalMs: expect.any(Number), commitMs: expect.any(Number) })
  })

  it('waits five steps, reminds once after two, then flags the stale handoff', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    harness.writeHandoff(handoffDocument('STALE'), -60_000)
    const first = await harness.runStep()
    expect(enteredMessages(first.decision)).toHaveLength(2)

    // One post-arm step passed: silent wait, no cut.
    expect(enteredMessages((await harness.runStep(2, 2)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)

    // Two post-arm steps passed: one fallback reminder, still no cut.
    const reminded = enteredMessages((await harness.runStep(2, 3)).decision)
    expect(reminded).toHaveLength(2)
    const notice = contentText(reminded[1]!)
    expect(notice).toMatch(/^<system-reminder>\n/)
    expect(notice).toContain(`Compaction is still waiting for ${harness.handoffPath} to change on disk.`)
    expect(notice).toContain('If your edit failed, read the file or rewrite it in full in one step')
    expect(notice).toContain('keeping active entries in `## User Requirements (Verbatim)` intact')
    expect(reminded[1]!.source).toMatchObject({ form: 'notice' })
    expect(summaries(harness.session)).toHaveLength(0)

    // The next steps neither repeat the notice nor force the cut.
    expect(enteredMessages((await harness.runStep(2, 4)).decision)).toHaveLength(1)
    expect(enteredMessages((await harness.runStep(2, 5)).decision)).toHaveLength(1)
    expect(enteredMessages((await harness.runStep(2, 6)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)

    // The fifth post-arm step still ran; the following pre-step forces the cut.
    await harness.runStep(2, 7)
    expect(summaries(harness.session)).toHaveLength(1)
    expect(lastSummary(harness.session).data.summary).toEqual([{ type: 'text', text: handoffDocument('STALE') }])
    const pointer = pointerText(harness.session)
    expect(pointer).toContain('WARNING')
    expect(pointer).toContain('compacted before')
    expect(pointer).toContain('history')
  })

  it('cuts normally when the handoff lands during the later wait', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    await harness.runStep()
    expect(enteredMessages((await harness.runStep(2, 2)).decision)).toHaveLength(1)
    expect(enteredMessages((await harness.runStep(2, 3)).decision)).toHaveLength(2)
    expect(enteredMessages((await harness.runStep(2, 4)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)

    harness.writeHandoff(handoffDocument('LATE'))
    await harness.runStep(2, 5)

    expect(summaries(harness.session)).toHaveLength(1)
    expect(lastSummary(harness.session).data.summary).toEqual([{ type: 'text', text: handoffDocument('LATE') }])
    expect(pointerText(harness.session)).not.toContain('WARNING')
  })

  it('does not spend the fallback reminder on a rejected step', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    await harness.runStep()
    expect(enteredMessages((await harness.runStep(2, 2)).decision)).toHaveLength(1)

    const input = [createUserMessage({ content: [{ type: 'text', text: 'Next request.' }], source: { kind: 'user' } })]
    const rejected = await agentEvents(harness.ctx, harness.agent).waterfall(
      'agent/pre-step',
      {
        agent: harness.agent,
        messages: input,
        turn: 2,
        step: 3,
        signal: testSignal,
        modelSelection: testModelSelection,
      } as never,
      async () => ({ kind: 'reject' as const }),
    )
    expect(rejected.kind).toBe('reject')

    const reminded = enteredMessages((await harness.runStep(2, 3)).decision)
    expect(reminded).toHaveLength(2)
    expect(contentText(reminded[1]!)).toContain('Compaction is still waiting for')
  })

  it('cuts immediately at the hard pressure ceiling before the step limit', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    unlinkSync(harness.handoffPath)
    await harness.runStep()

    // 185,000 of 200,000 is above the 0.9 ceiling.
    harness.setUsed(185_000)
    await harness.runStep(2, 2)

    expect(summaries(harness.session)).toHaveLength(1)
    const pointer = pointerText(harness.session)
    expect(pointer).toContain('WARNING')
    expect(pointer).toContain('missing or empty')
    expect(existsSync(harness.handoffPath)).toBe(false)
    expect(lastSummary(harness.session).data.summary).toEqual([
      {
        type: 'text',
        text: `_(No handoff document on disk at \`${harness.handoffPath}\` when this window was compacted.)_`,
      },
    ])
  })

  it('drops the arm at turn end so a new user message is never swallowed', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    await harness.runStep()

    const end = harness.session.append('turn/end', { turn: 2, reason: { kind: 'stop' } } as never)
    publish(harness.ctx, harness.session, end)

    const next = createUserMessage({
      content: [{ type: 'text', text: 'Brand new request.' }],
      source: { kind: 'user' },
    })
    const decision = await harness.runStep(3, 1, [next])
    expect(harness.warns).toEqual([])

    // The new message survives and the boundary re-arms instead of cutting it away.
    const entered = enteredMessages(decision.decision)
    expect(entered[0]).toBe(next)
    expect(summaries(harness.session)).toHaveLength(0)
    expect(entered).toHaveLength(2)
    expect(contentText(entered[1]!)).toContain('ONLY file-reading, file-writing, or file-editing tools')
  })

  it('does not falsely trigger an armed compaction cut when the plugin appends a mid-turn steer message', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    // Make the initial file clearly older than now so a plugin append visibly advances mtime.
    const past = (Date.now() - 60_000) / 1000
    utimesSync(harness.handoffPath, past, past)

    // Step 1 arms the boundary.
    expect(enteredMessages((await harness.runStep()).decision)).toHaveLength(2)
    expect(summaries(harness.session)).toHaveLength(0)

    // A mid-turn steer message arrives and is appended verbatim by the plugin.
    say(harness.ctx, harness.session, 'Also preserve the CLI flags.')
    expect(readFileSync(harness.handoffPath, 'utf8')).toContain('- Also preserve the CLI flags.')

    // Next step must STILL wait for the model to update the mutable sections instead of cutting early.
    expect(enteredMessages((await harness.runStep(2, 2)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)

    // Once the model writes the handoff, the following step cuts normally.
    harness.writeHandoff(handoffDocument('AFTER-STEER'))
    await harness.runStep(2, 3)
    expect(summaries(harness.session)).toHaveLength(1)
  })

  it('preserves a completed model handoff edit when a steer message arrives before the cut step', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    expect(enteredMessages((await harness.runStep()).decision)).toHaveLength(2)

    // Model writes its updated handoff first (advancing mtime past baseline).
    harness.writeHandoff(handoffDocument('MODEL-UPDATED'), 5_000)
    // Before the next pre-step runs, a steer message arrives and is appended by the plugin.
    say(harness.ctx, harness.session, 'Late steer constraint.')

    // Next pre-step must still cut with handoffUpdated: true and include BOTH the model edit and the steer.
    await harness.runStep(2, 2)
    expect(summaries(harness.session)).toHaveLength(1)
    const snapshot = readFileSync(harness.handoffPath, 'utf8')
    expect(snapshot).toContain('MODEL-UPDATED')
    expect(snapshot).toContain('- Late steer constraint.')
    expect(pointerText(harness.session)).not.toContain('WARNING')
  })

  it('judges the threshold on provider usage, never on the meter estimate', async () => {
    const estimated = await budgetSetup({ used: 40_000, providerUsage: 12_000, window: 200_000, thresholdRatio: 0.2 })
    expect(enteredMessages((await estimated.runStep()).decision)).toHaveLength(1)

    const used = await budgetSetup({ used: 3_000, providerUsage: 40_000, window: 200_000, thresholdRatio: 0.2 })
    expect(enteredMessages((await used.runStep()).decision)).toHaveLength(2)
  })

  it('stays inert until a request has reported usage', async () => {
    const harness = await budgetSetup({ used: 199_999, providerUsage: undefined, window: 200_000, thresholdRatio: 0.2 })
    const { decision } = await harness.runStep()
    expect(enteredMessages(decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)
    expect(harness.session.deriveMessages()).toHaveLength(3)
  })

  it('triggers at floor(contextWindow * thresholdRatio) and not one token below', async () => {
    // floor(200,003 * 0.20) is 40,000.
    const below = await budgetSetup({ used: 39_999, window: 200_003, thresholdRatio: 0.2 })
    const belowMessages = enteredMessages((await below.runStep()).decision)
    // Still below the threshold, so no arm: only the passive gauge speaks.
    expect(belowMessages).toHaveLength(2)
    expect(contentText(belowMessages[1]!)).toContain('Continue working.')
    expect(contentText(belowMessages[1]!)).not.toContain('ONLY file-reading, file-writing, or file-editing tools')

    const at = await budgetSetup({ used: 40_000, window: 200_003, thresholdRatio: 0.2 })
    expect(enteredMessages((await at.runStep()).decision)).toHaveLength(2)
  })

  it('arms once per settled sample and again only after a new sample', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    await harness.runStep()
    harness.writeHandoff(handoffDocument(HANDOFF_MARKER))
    await harness.runStep(2, 2)
    expect(summaries(harness.session)).toHaveLength(1)

    // The same provider number produced the cut, so it must not cut again.
    expect(enteredMessages((await harness.runStep(2, 3)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(1)

    // A new sample at the threshold arms a new cycle.
    harness.setUsed(41_000)
    const rearm = enteredMessages((await harness.runStep(2, 4)).decision)
    expect(rearm).toHaveLength(2)
    expect(summaries(harness.session)).toHaveLength(1)
    // The file exists now, so the reminder asks to rewrite the mutable block fresh and leave verbatim wording alone.
    const reminder = contentText(rearm[1]!)
    expect(reminder).toContain('Finish ALL handoff updates in this single step')
    expect(reminder).toContain('Never split them across steps')
    expect(reminder).toContain('reading does not trigger compaction')
    expect(reminder).toContain('Replace the entire mutable block above `## User Requirements (Verbatim)` in one edit')
    expect(reminder).toContain(
      '`## Settled Decisions & Dead Ends` recording each still-binding choice or ruled-out path with its **why** / evidence',
    )
    expect(reminder).toContain('delete finished tasks, superseded check results')
    expect(reminder).toContain('byte-for-byte untouched')
    expect(reminder).toContain('compacts the window automatically')
    expect(reminder).not.toContain('The file does not exist yet')
  })

  it('clears the arm and notifies once when the cut cannot fit the window', async () => {
    // A 1,000-token window cannot hold even the pointer surface.
    const harness = await budgetSetup({ used: 40_000, window: 1_000, thresholdRatio: 0.2 })
    harness.writeHandoff(handoffDocument('CAPACITY'))
    const surfaceBefore = [...harness.session.surface.nodes]

    await harness.runStep()
    const cut = await harness.runStep(2, 2)

    const entered = enteredMessages(cut.decision)
    expect(entered).toHaveLength(2)
    const notice = contentText(entered[1]!)
    expect(notice).toContain('Automatic context compaction failed')
    expect(notice).toContain('above the 1000-token context capacity')
    expect(notice).toContain('The conversation was not compacted')
    expect(entered[1]!.source).toMatchObject({ form: 'notice', summary: 'Automatic compaction failed' })
    expect(harness.warns.some(line => line.includes('automatic compaction skipped'))).toBe(true)

    // Failure never mutates the surface and is recorded as an errored end.
    expect(summaries(harness.session)).toHaveLength(0)
    expect(harness.session.surface.nodes).toEqual(surfaceBefore)
    expect(lastEnd(harness.session).data.error).toContain('above the 1000-token context capacity')

    // The spent sample does not retry, and does not repeat the notice.
    expect(enteredMessages((await harness.runStep(2, 3)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(0)
  })

  it('stays inert when the routed model reports no context window', async () => {
    const harness = await budgetSetup({ used: 999_999, window: undefined })
    const { decision } = await harness.runStep()
    expect(enteredMessages(decision)).toHaveLength(1)
    expect(harness.session.deriveMessages()).toHaveLength(3)
  })

  it('warns and continues when the reported context window is unusable', async () => {
    const harness = await budgetSetup({ used: 999, window: 0 })
    const { decision } = await harness.runStep()
    expect(enteredMessages(decision)).toHaveLength(1)
    expect(harness.warns.some(line => line.includes('contextWindow (0) must be a positive safe integer'))).toBe(true)
  })

  it('is disabled by tokenBudget.enabled: false', async () => {
    const harness = await budgetSetup({ used: 999_999, window: 200_000, thresholdRatio: 0.2, enabled: false })
    const { decision } = await harness.runStep()
    expect(enteredMessages(decision)).toHaveLength(1)
    expect(harness.session.deriveMessages()).toHaveLength(3)
  })
})

describe('passive context gauge', () => {
  /** Assert the exact single-line telemetry body and its notice source. */
  const expectGauge = (message: UserMessage, percent: number, pressureTokens: string): void => {
    expect(contentText(message)).toBe(
      [
        '<system-reminder>',
        `Context meter: ${percent}% (${pressureTokens} tokens); auto-compact triggers at 80% (160k). Continue working.`,
        '</system-reminder>',
      ].join('\n'),
    )
    expect(message.source).toMatchObject({ form: 'notice', summary: 'Context budget gauge' })
  }

  it('stays silent below 10%', async () => {
    const harness = await budgetSetup({ used: 18_000, window: 200_000 })
    expect(enteredMessages((await harness.runStep()).decision)).toHaveLength(1)
  })

  it('notifies once at 10%, 15%, and 20% and never twice within a bucket', async () => {
    const harness = await budgetSetup({ used: 20_000, window: 200_000 })
    const ten = enteredMessages((await harness.runStep()).decision)
    expect(ten).toHaveLength(2)
    expectGauge(ten[1]!, 10, '20k')

    // 10% <= usage < 15% is the same bucket: no second gauge.
    harness.setUsed(21_000)
    expect(enteredMessages((await harness.runStep(2, 2)).decision)).toHaveLength(1)

    harness.setUsed(30_000)
    const fifteen = enteredMessages((await harness.runStep(2, 3)).decision)
    expect(fifteen).toHaveLength(2)
    expectGauge(fifteen[1]!, 15, '30k')

    harness.setUsed(40_000)
    const twenty = enteredMessages((await harness.runStep(2, 4)).decision)
    expect(twenty).toHaveLength(2)
    expectGauge(twenty[1]!, 20, '40k')
  })

  it('announces only the current bucket after a jump across several of them', async () => {
    const harness = await budgetSetup({ used: 24_000, window: 200_000 })
    expectGauge(enteredMessages((await harness.runStep()).decision)[1]!, 12, '24k')

    // 12% -> 27% skips 15%, 20%, and 25%: only the landing bucket is announced.
    harness.setUsed(54_000)
    const jumped = enteredMessages((await harness.runStep(2, 2)).decision)
    expect(jumped).toHaveLength(2)
    expectGauge(jumped[1]!, 27, '54k')
  })

  it('does not overlap the compaction reminder at the threshold or while armed', async () => {
    const atThreshold = await budgetSetup({ used: 160_000, window: 200_000 })
    const arm = enteredMessages((await atThreshold.runStep()).decision)
    expect(arm).toHaveLength(2)
    expect(contentText(arm[1]!)).toContain('Context usage is at 80%')
    expect(contentText(arm[1]!)).not.toContain('Context meter:')
    expect(contentText(arm[1]!)).not.toContain('auto-compact triggers at')

    // While armed at the threshold, waiting steps stay silent on the passive gauge.
    const armed = await budgetSetup({ used: 160_000, window: 200_000 })
    await armed.runStep()
    armed.setUsed(165_000)
    const waiting = enteredMessages((await armed.runStep(2, 2)).decision)
    expect(waiting).toHaveLength(1)

    // If fresh pressure genuinely drops below the threshold (e.g. model window grew),
    // the pending arm disarms instead of cutting a low-usage window.
    armed.setUsed(15_000)
    armed.writeHandoff(handoffDocument('LOW-AFTER-ARM'))
    const disarmed = enteredMessages((await armed.runStep(2, 3)).decision)
    expect(disarmed).toHaveLength(1)
    expect(summaries(armed.session)).toHaveLength(0)
  })

  it('resets after an automatic cut so the new window notifies again', async () => {
    const harness = await budgetSetup({ used: 20_000, window: 200_000 })
    expect(enteredMessages((await harness.runStep()).decision)).toHaveLength(2)

    harness.setUsed(160_000)
    expect(enteredMessages((await harness.runStep(2, 2)).decision)).toHaveLength(2)
    harness.writeHandoff(handoffDocument('GAUGE-CUT'))
    await harness.runStep(2, 3)
    expect(summaries(harness.session)).toHaveLength(1)

    harness.setUsed(22_000)
    const renewed = enteredMessages((await harness.runStep(2, 4)).decision)
    expect(renewed).toHaveLength(2)
    expectGauge(renewed[1]!, 11, '22k')
  })

  it('suppresses stale pre-compaction pressure after manual /compact --now and notifies once fresh usage settles', async () => {
    const harness = await budgetSetup({ used: 26_000, window: 200_000 })
    expectGauge(enteredMessages((await harness.runStep()).decision)[1]!, 13, '26k')

    harness.writeHandoff(handoffDocument('MANUAL-GAUGE'))
    expect((await harness.runCompactCommand(' --now')).kind).toBe('success')

    // Step 1 of the new window: no new LLM request has settled yet, so
    // tokenMeter.contextPressure() still returns the stale 26k (13%).
    // The gauge MUST stay silent and MUST NOT poison bucket 2.
    expect(enteredMessages((await harness.runStep(3, 1)).decision)).toHaveLength(1)

    // Once a post-compaction request settles at 2% (4k), stay silent.
    harness.setUsed(4_000)
    expect(enteredMessages((await harness.runStep(3, 2)).decision)).toHaveLength(1)

    // Once the new window legitimately reaches 11% (22k), bucket 2 notifies cleanly.
    harness.setUsed(22_000)
    const renewed = enteredMessages((await harness.runStep(3, 3)).decision)
    expect(renewed).toHaveLength(2)
    expectGauge(renewed[1]!, 11, '22k')
  })

  it('applies .volatile() tokenBudget.thresholdRatio updates live without reloading', async () => {
    const harness = await budgetSetup({ used: 80_000, window: 200_000, thresholdRatio: 0.8 })
    const below = enteredMessages((await harness.runStep()).decision)
    expect(below).toHaveLength(2)
    expect(contentText(below[1]!)).toContain('Context meter: 40%')

    await harness.setThresholdRatio(0.4)
    const armed = enteredMessages((await harness.runStep(2, 2)).decision)
    expect(armed).toHaveLength(2)
    expect(contentText(armed[1]!)).toContain('Context usage is at 40%, at the 40% compaction threshold')
  })

  it('forgets the gauge bucket when the session is disposed', async () => {
    const harness = await budgetSetup({ used: 20_000, window: 200_000 })
    expect(enteredMessages((await harness.runStep()).decision)).toHaveLength(2)

    harness.ctx.emit('session/disposed', harness.session)
    const renewed = enteredMessages((await harness.runStep(2, 2)).decision)
    expect(renewed).toHaveLength(2)
    expectGauge(renewed[1]!, 10, '20k')
  })

  it('does not spend a bucket on a rejected step', async () => {
    const harness = await budgetSetup({ used: 20_000, window: 200_000 })
    const input = [createUserMessage({ content: [{ type: 'text', text: 'Next request.' }], source: { kind: 'user' } })]
    const rejected = await agentEvents(harness.ctx, harness.agent).waterfall(
      'agent/pre-step',
      {
        agent: harness.agent,
        messages: input,
        turn: 2,
        step: 1,
        signal: testSignal,
        modelSelection: testModelSelection,
      } as never,
      async () => ({ kind: 'reject' as const }),
    )
    expect(rejected.kind).toBe('reject')

    const renewed = enteredMessages((await harness.runStep(2, 2)).decision)
    expect(renewed).toHaveLength(2)
    expectGauge(renewed[1]!, 10, '20k')
  })
})

describe('manual /compact', () => {
  it('synthesizes an updated handoff via one prefix-cached stream request and cuts without warnings', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })

    const result = await harness.runCompactCommand()

    expect(result.kind).toBe('success')
    expect(harness.streamRequests).toBe(1)
    expect(summaries(harness.session)).toHaveLength(1)
    expect(lastSummary(harness.session).data.summary).toEqual([
      { type: 'text', text: `${handoffDocument('SYNTHESIZED')}\n` },
    ])
    expect(readFileSync(harness.handoffPath, 'utf8')).toBe(`${handoffDocument('SYNTHESIZED')}\n`)
    const pointer = pointerText(harness.session)
    expect(pointer).toContain('[CONTEXT COMPACTED]')
    expect(pointer).not.toContain('WARNING')
  })

  it('cuts mechanically from the handoff on disk with no model request when given --now', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    harness.writeHandoff(handoffDocument('MANUAL'))

    const result = await harness.runCompactCommand(' --now')

    expect(result.kind).toBe('success')
    expect(harness.streamRequests).toBe(0)
    expect(summaries(harness.session)).toHaveLength(1)
    expect(lastSummary(harness.session).data.summary).toEqual([{ type: 'text', text: handoffDocument('MANUAL') }])
    expect(readFileSync(harness.handoffPath, 'utf8')).toBe(handoffDocument('MANUAL'))
    const pointer = pointerText(harness.session)
    expect(pointer).toContain('[CONTEXT COMPACTED]')
    expect(pointer).toContain('WARNING')
    expect(pointer).toContain('compacted before')
  })

  it('tells the next window to rebuild a missing handoff when given --now', async () => {
    const harness = await budgetSetup({ used: 0, window: 200_000, thresholdRatio: 0.2 })
    unlinkSync(harness.handoffPath)

    const result = await harness.runCompactCommand(' --now')

    expect(result.kind).toBe('success')
    expect(summaries(harness.session)).toHaveLength(1)
    expect(lastSummary(harness.session).data.summary).toEqual([
      {
        type: 'text',
        text: `_(No handoff document on disk at \`${harness.handoffPath}\` when this window was compacted.)_`,
      },
    ])
    const pointer = pointerText(harness.session)
    expect(pointer).toContain('WARNING')
    expect(pointer).toContain('missing or empty')
    expect(pointer).toContain('history')
    expect(existsSync(harness.handoffPath)).toBe(false)
  })

  it('clears a pending arm and spends the sample so nothing cuts twice', async () => {
    const harness = await budgetSetup({ used: 40_000, window: 200_000, thresholdRatio: 0.2 })
    expect(enteredMessages((await harness.runStep()).decision)).toHaveLength(2)

    harness.writeHandoff(handoffDocument('MANUAL-AFTER-ARM'))
    await harness.runCompactCommand()
    expect(summaries(harness.session)).toHaveLength(1)

    // The same settled sample must not arm or cut again.
    expect(enteredMessages((await harness.runStep(3, 1)).decision)).toHaveLength(1)
    expect(summaries(harness.session)).toHaveLength(1)
  })
})
