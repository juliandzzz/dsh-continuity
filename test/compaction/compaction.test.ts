import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import CommandRuntime, { CommandId, type CommandDefinition } from '@deepseek-ai/dsh-commands'
import {
  createAssistantMessage,
  createSystemMessage,
  createUserMessage,
  type GenerateOptions,
  type Message,
  type StreamChunk,
  type ToolCallId,
  type UserMessage,
} from '@deepseek-ai/dsh-llm'
import { SessionId, type SessionEvent, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession } from '../fixtures/test-session.js'
import type { ProjectionHandle } from '@deepseek-ai/dsh-session-projection'
import {
  compactSession,
  mountCompactionCommand,
  registerCompactionCommand,
  type CompactResult,
} from '../../src/compaction/compaction.js'
import {
  compactionProjectionDefinition,
  type CompactionProjectionState,
} from '../../src/compaction/compaction-projection.js'
import { handoffPathForSession } from '../../src/compaction/handoff.js'
import { HANDOFF_SECTION_NAME } from '../../src/compaction/handoff-prompt.js'
import { COMPACTION_BLOCK_KINDS, isCompactCheckpointSource } from '../../src/source.js'
import {
  announce,
  compactionServices,
  fakeAgent,
  publish,
  say,
  setup,
  testModelSelection,
  testSignal,
  testTokenMeter,
} from '../fixtures/fixtures.js'

interface TextBearing {
  readonly content: readonly { readonly type: string; readonly text?: string }[]
}

const contentText = (message: TextBearing): string => message.content.map(block => block.text ?? '').join('')

const estimate = (message: Message): number => Math.ceil(contentText(message).length / 4) + 8

/** A handoff document carrying a test-specific marker. */
function handoffDoc(tag: string): string {
  return [
    '## Context & Goal',
    '',
    `Change the parser setup for ${tag} and verify parser tests pass.`,
    '',
    '## Anchors & Live State',
    '',
    `Editing src/parser.ts (${tag}).`,
    '',
    '## Settled Decisions & Dead Ends',
    '',
    'Rejected the streaming rewrite.',
    '',
    '## Next Steps',
    '',
    'Run the parser tests.',
    '',
    '## User Requirements (Verbatim)',
    '',
    `Build the parser for ${tag}.`,
  ].join('\n')
}

function writeHandoff(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, text, 'utf8')
}

function appendSystem(ctx: Context, session: Session, text = 'Follow the user request.'): void {
  const event = session.append(
    'system/message',
    { turn: 1, step: 1, message: createSystemMessage(text) },
    { surfaceOp: 'append' },
  )
  publish(ctx, session, event)
}

function appendAssistant(ctx: Context, session: Session, text: string): void {
  const event = session.append(
    'assistant/message',
    {
      turn: 1,
      step: 1,
      message: createAssistantMessage({
        source: { provider: 'test', model: 'test-model' },
        content: [{ type: 'text', text }],
      }),
      stream: [],
    },
    { surfaceOp: 'append' },
  )
  publish(ctx, session, event)
}

/** A live session with one system head, one user turn, and one assistant reply. */
function workingSession(ctx: Context, id: string, options: { system?: boolean } = {}): Session {
  const session = createTestSession(SessionId(id))
  announce(ctx, session)
  if (options.system ?? true) appendSystem(ctx, session)
  say(ctx, session, 'Build the parser and keep the handoff current.')
  appendAssistant(ctx, session, 'I inspected the parser and started the edit.')
  return session
}

interface CompactOverrides {
  readonly turn?: number
  readonly contextWindow?: number
  readonly signal?: AbortSignal
  readonly handoffUpdated?: boolean
}

interface Harness {
  readonly ctx: Context
  readonly dir: string
  readonly session: Session
  readonly agent: Agent
  readonly projection: ProjectionHandle<CompactionProjectionState>
  readonly handoffPath: string
  compact(overrides?: CompactOverrides): Promise<CompactResult>
}

interface HarnessOptions {
  readonly id: string
  readonly totalTokens?: number
  readonly system?: boolean
  /** Omit `rootDir` from compactSession, modeling a host without a plugin root. */
  readonly withRootDir?: boolean
}

async function compactionHarness(options: HarnessOptions): Promise<Harness> {
  const totalTokens = options.totalTokens ?? 100_000

  const { ctx, dir, projection } = await setup({ tokenBudget: { enabled: false } }, context => {
    context.provide(
      'tokenMeter',
      testTokenMeter(() => totalTokens, estimate),
    )
  })

  const session = workingSession(ctx, options.id, options.system === undefined ? {} : { system: options.system })
  const agent = Object.assign(fakeAgent(String(session.id)), {
    session,
    options: testModelSelection,
  }) as Agent
  const handoffPath = handoffPathForSession(dir, session.id)

  const withRootDir = options.withRootDir ?? true
  const compact = (overrides: CompactOverrides = {}) =>
    compactSession(projection, compactionServices(ctx), agent, {
      modelSelection: testModelSelection,
      contextWindow: overrides.contextWindow ?? 200_000,
      ...(withRootDir ? { rootDir: dir } : {}),
      turn: overrides.turn ?? 2,
      signal: overrides.signal ?? testSignal,
      handoffUpdated: overrides.handoffUpdated ?? true,
    })

  return { ctx, dir, session, agent, projection, handoffPath, compact }
}

function summaryEvents(session: Session): SessionEvent<'compaction/summary'>[] {
  return session
    .snapshotEvents()
    .filter((event): event is SessionEvent<'compaction/summary'> => event.type === 'compaction/summary')
}

function summaryOf(session: Session): SessionEvent<'compaction/summary'> {
  const event = summaryEvents(session).at(-1)
  if (event === undefined) throw new Error('expected a compaction/summary event')
  return event
}

function endOf(session: Session): SessionEvent<'compaction/end'> {
  const event = session
    .snapshotEvents()
    .filter((candidate): candidate is SessionEvent<'compaction/end'> => candidate.type === 'compaction/end')
    .at(-1)
  if (event === undefined) throw new Error('expected a compaction/end event')
  return event
}

/** The rendered replacement message, recognized by its producer-owned source. */
function checkpointMessage(session: Session): Message {
  const message = session.deriveMessages().find(candidate => isCompactCheckpointSource(candidate.source))
  if (message === undefined) throw new Error('expected a rendered compaction replacement message')
  return message
}

describe('handoff cut', () => {
  it('reads the handoff the agent wrote and leaves the file untouched', async () => {
    const harness = await compactionHarness({ id: 'cut-read' })
    const doc = handoffDoc('on disk')
    writeHandoff(harness.handoffPath, doc)

    const result = await harness.compact()

    expect(result).toEqual({
      compacted: true,
      summarySeq: summaryOf(harness.session).seq,
      shadowedCount: 2,
      shadowedTokenCount: summaryOf(harness.session).data.shadowedTokenCount,
    })
    expect(summaryOf(harness.session).data.summary).toEqual([{ type: 'text', text: doc }])
    expect(readFileSync(harness.handoffPath, 'utf8')).toBe(doc)
    const end = endOf(harness.session).data
    expect(end.turn).toBe(2)
    expect(end.error).toBeUndefined()
    expect(end.timing).toEqual({ totalMs: expect.any(Number), commitMs: expect.any(Number) })
  })

  it('accepts a freeform document without structure validation', async () => {
    const harness = await compactionHarness({ id: 'cut-freeform' })
    writeHandoff(harness.handoffPath, 'A short freeform handoff.')

    const result = await harness.compact()

    expect(result.compacted).toBe(true)
    expect(summaryOf(harness.session).data.summary).toEqual([{ type: 'text', text: 'A short freeform handoff.' }])
  })

  it('still cuts when the handoff is missing and warns the next window', async () => {
    const harness = await compactionHarness({ id: 'cut-missing' })
    unlinkSync(harness.handoffPath)
    const before = harness.session.deriveMessages()

    const result = await harness.compact({ handoffUpdated: false })

    expect(result.compacted).toBe(true)
    expect(summaryOf(harness.session).data.summary).toEqual([
      {
        type: 'text',
        text: `_(No handoff document on disk at \`${harness.handoffPath}\` when this window was compacted.)_`,
      },
    ])
    expect(harness.session.deriveMessages()).not.toEqual(before)
    const pointer = contentText(checkpointMessage(harness.session))
    expect(pointer).toContain('WARNING')
    expect(pointer).toContain('missing or empty')
    expect(pointer).toContain('history')
    expect(existsSync(harness.handoffPath)).toBe(false)
  })

  it('warns when the cut did not wait for an updated handoff', async () => {
    const harness = await compactionHarness({ id: 'cut-stale' })
    const doc = handoffDoc('stale')
    writeHandoff(harness.handoffPath, doc)

    await harness.compact({ handoffUpdated: false })

    expect(summaryOf(harness.session).data.summary).toEqual([{ type: 'text', text: doc }])
    const pointer = contentText(checkpointMessage(harness.session))
    expect(pointer).toContain('WARNING')
    expect(pointer).toContain('before')
    expect(pointer).toContain('history')
    expect(pointer).not.toContain('missing or empty')
  })

  it('fails without a handoff directory and leaves the session untouched', async () => {
    const harness = await compactionHarness({ id: 'cut-no-root', withRootDir: false })
    const before = harness.session.deriveMessages()

    const result = await harness.compact()

    expect(result).toEqual({ compacted: false, reason: 'a handoff directory is required to compact' })
    expect(summaryEvents(harness.session)).toHaveLength(0)
    expect(harness.session.deriveMessages()).toEqual(before)
  })

  it('records the slim summary deletes nothing from disk', async () => {
    const harness = await compactionHarness({ id: 'cut-summary' })
    const doc = handoffDoc('summary')
    writeHandoff(harness.handoffPath, doc)
    const surfaceSeqs = harness.session.surface.nodes.map(seq => Number(seq))
    const eventsBySeq = new Map(harness.session.snapshotEvents().map(event => [Number(event.seq), event]))
    const shadowedSeqs = surfaceSeqs.slice(1)
    const shadowedTokens = shadowedSeqs.reduce((total, seq) => {
      const message = harness.session.deriveEventMessage(eventsBySeq.get(seq)!)
      return total + (message === null ? 0 : estimate(message))
    }, 0)

    await harness.compact()

    const summaryEvent = summaryOf(harness.session)
    expect(summaryEvent.data).toEqual({
      compactionId: expect.any(String),
      summary: [{ type: 'text', text: doc }],
      shadowedRange: { start: shadowedSeqs[0]!, end: shadowedSeqs.at(-1)! },
      shadowedSeqs,
      shadowedTokenCount: shadowedTokens,
      provider: 'test',
      model: 'test-model',
    })
    expect(Object.keys(summaryEvent.data).sort()).toEqual([
      'compactionId',
      'model',
      'provider',
      'shadowedRange',
      'shadowedSeqs',
      'shadowedTokenCount',
      'summary',
    ])
    expect(readFileSync(harness.handoffPath, 'utf8')).toBe(doc)
  })

  it('orders the transaction and replaces exactly the shadowed range', async () => {
    const harness = await compactionHarness({ id: 'cut-order' })

    await harness.compact()

    const all = harness.session.snapshotEvents()
    expect(all.slice(-4).map(event => event.type)).toEqual([
      'compaction/start',
      'compaction/summary',
      'user/message',
      'compaction/end',
    ])
    const startEvent = all
      .filter((event): event is SessionEvent<'compaction/start'> => event.type === 'compaction/start')
      .at(-1)!
    const replacement = all.at(-2) as SessionEvent<'user/message'>
    const summaryEvent = summaryOf(harness.session)
    expect(replacement.surfaceOp).toEqual({
      op: 'replace',
      startSeq: summaryEvent.data.shadowedRange.start,
      endSeq: summaryEvent.data.shadowedRange.end,
    })
    expect(replacement.sourceEventSeqs).toEqual([startEvent.seq, summaryEvent.seq, ...summaryEvent.data.shadowedSeqs])
    // The harness rejects a reloaded log whose summary does not name its own compaction.
    expect(summaryEvent.data.compactionId).toBe(startEvent.data.compactionId)
    expect(endOf(harness.session).data.compactionId).toBe(startEvent.data.compactionId)
  })

  it('points the next window at the handoff file without inlining its body', async () => {
    const harness = await compactionHarness({ id: 'cut-replacement' })
    const doc = handoffDoc('replacement-marker')
    writeHandoff(harness.handoffPath, doc)

    await harness.compact()

    const replacement = checkpointMessage(harness.session)
    const text = contentText(replacement)
    expect(text).toContain('[CONTEXT COMPACTED]')
    expect(text).toContain('## Required First Step')
    expect(text).toContain(harness.handoffPath)
    expect(text).toContain('read `' + harness.handoffPath + '`')
    expect(text).not.toContain('WARNING')
    expect(text).toContain('\n\n## History Index')
    expect(text).toContain('\n\n## Host State')
    expect(text).toContain(
      '- Skills: Previously loaded skill instructions were compacted; call `skill` for any skill matching the remaining work.',
    )
    expect(text).not.toContain('Build the parser for replacement-marker.')
    expect(replacement.content).toHaveLength(COMPACTION_BLOCK_KINDS.length)
    expect((replacement.source as { blockKinds?: readonly string[] }).blockKinds).toEqual(COMPACTION_BLOCK_KINDS)
  })

  it('lists previously loaded skills from user invocations, direct tool results, and PTC dispatches', async () => {
    const harness = await compactionHarness({ id: 'cut-loaded-skills' })
    writeHandoff(harness.handoffPath, handoffDoc('skills-marker'))

    harness.session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: '<skill_content name="agent-coordination">...</skill_content>' }],
        source: { kind: 'skill-invocation', name: 'agent-coordination', form: 'instructions' } as never,
      }),
      { surfaceOp: 'append' },
    )
    harness.session.append(
      'tool/result',
      {
        turn: 1,
        step: 1,
        message: {
          role: 'tool',
          id: 'tr-skill-ok' as never,
          toolCallId: 'tc-skill-ok' as never,
          source: { kind: 'tool' } as never,
          content: [{ type: 'text', text: '<skill_content name="research">\nbody\n</skill_content>' }],
        },
      } as never,
      { surfaceOp: 'append' },
    )
    harness.session.append(
      'tool/result',
      {
        turn: 1,
        step: 1,
        message: {
          role: 'tool',
          id: 'tr-skill-err' as never,
          toolCallId: 'tc-skill-err' as never,
          isError: true,
          source: { kind: 'tool' } as never,
          content: [{ type: 'text', text: '<skill_content name="failed-skill">err</skill_content>' }],
        },
      } as never,
      { surfaceOp: 'append' },
    )
    const appendRaw = harness.session.append.bind(harness.session) as (type: string, data: unknown) => void
    appendRaw('tool/ptc-dispatch', {
      parentCallId: 'ptc-1',
      subCallId: 'sub-1',
      name: 'skill',
      arguments: { name: 'rust-skills' },
      isError: false,
      content: [],
    })
    appendRaw('tool/ptc-dispatch', {
      parentCallId: 'ptc-1',
      subCallId: 'sub-2',
      name: 'skill',
      arguments: { name: 'agent-coordination' },
      isError: false,
      content: [],
    })
    appendRaw('tool/ptc-dispatch', {
      parentCallId: 'ptc-1',
      subCallId: 'sub-3',
      name: 'skill',
      arguments: { name: 'bad-ptc-skill' },
      isError: true,
      content: [],
    })

    await harness.compact()

    const state = harness.projection.stateOf(harness.session)
    expect(state.loadedSkills).toEqual(['agent-coordination', 'research', 'rust-skills'])
    const text = contentText(checkpointMessage(harness.session))
    expect(text).toContain(
      'Reload any previously loaded skills that still match the remaining work (`agent-coordination`, `research`, `rust-skills`) via `skill`.',
    )
    expect(text).toContain(
      '- Skills: Previously loaded in this session: `agent-coordination`, `research`, `rust-skills` (instructions compacted). Call `skill` to reload any matching the remaining work.',
    )
    expect(text).not.toContain('failed-skill')
    expect(text).not.toContain('bad-ptc-skill')
  })

  it('refuses to commit when the compacted surface exceeds the context window', async () => {
    const harness = await compactionHarness({ id: 'cut-capacity' })
    writeHandoff(harness.handoffPath, handoffDoc('capacity'))
    const before = harness.session.deriveMessages()

    const result = await harness.compact({ contextWindow: 1_000 })

    expect(result.compacted).toBe(false)
    if (result.compacted) throw new Error('expected the capacity check to fail compaction')
    expect(result.reason).toContain('context capacity')
    const end = endOf(harness.session).data
    expect(end.error).toBe(result.reason)
    expect(summaryEvents(harness.session)).toHaveLength(0)
    expect(harness.session.deriveMessages()).toEqual(before)
    expect(existsSync(harness.handoffPath)).toBe(true)
  })

  it('delivers only window metadata to the compaction projection', async () => {
    const harness = await compactionHarness({ id: 'cut-projection' })

    await harness.compact()

    const summaryEvent = summaryOf(harness.session)
    const state = harness.projection.stateOf(harness.session)
    expect(compactionProjectionDefinition.stateVersion).toBe(11)
    expect(state.windows).toEqual([
      {
        seq: summaryEvent.seq,
        time: summaryEvent.time,
        data: {
          shadowedRange: summaryEvent.data.shadowedRange,
          shadowedTokenCount: summaryEvent.data.shadowedTokenCount,
        },
      },
    ])
    expect(state).not.toHaveProperty('pending')
    expect(state).not.toHaveProperty('openTurn')
    expect(state).not.toHaveProperty('previousCheckpoint')
    expect(state.lastCompactionSeq).toBe(Number(summaryEvent.seq))
    expect(state.lastUsageSeq).toBeNull()
  })

  it('formats an empty todos array as (none) and non-empty todos as JSON in host state', async () => {
    const harness = await compactionHarness({ id: 'cut-empty-todos' })
    const baseServices = compactionServices(harness.ctx)
    const emptySnapshotServices = {
      ...baseServices,
      sessionProjections: {
        getProjections: () => ({ asOfSeq: 0 as never, values: { todos: [] } as never, meta: {} }),
      },
    }

    const result = await compactSession(harness.projection, emptySnapshotServices, harness.agent, {
      modelSelection: testModelSelection,
      contextWindow: 200_000,
      rootDir: harness.dir,
      turn: 2,
      signal: testSignal,
      handoffUpdated: true,
    })
    expect(result.compacted).toBe(true)
    expect(contentText(checkpointMessage(harness.session))).toContain('- Todos: (none)')

    say(harness.ctx, harness.session, 'Second turn after empty todos')
    const populatedSnapshotServices = {
      ...baseServices,
      sessionProjections: {
        getProjections: () => ({
          asOfSeq: 0 as never,
          values: { todos: [{ content: 'Ship fix', status: 'in_progress' }] } as never,
          meta: {},
        }),
      },
    }
    const second = await compactSession(harness.projection, populatedSnapshotServices, harness.agent, {
      modelSelection: testModelSelection,
      contextWindow: 200_000,
      rootDir: harness.dir,
      turn: 3,
      signal: testSignal,
      handoffUpdated: true,
    })
    expect(second.compacted).toBe(true)
    expect(contentText(checkpointMessage(harness.session))).toContain(
      `- Todos: [{"content":"Ship fix","status":"in_progress"}]`,
    )
  })

  it('validates compaction projection state strictly with zod object schemas', () => {
    const valid = compactionProjectionDefinition.stateSchema.parse({
      modelSelection: { provider: 'openai', model: 'gpt-5', reasoningEffort: 'high' },
      windows: [
        {
          seq: 5,
          time: 1_700_000_000_000,
          data: { shadowedRange: { start: 1, end: 4 }, shadowedTokenCount: 1200 },
        },
      ],
      lastCompactionSeq: 5,
      lastUsageSeq: 7,
      loadedSkills: ['agent-coordination'],
    })
    expect(valid.modelSelection).toEqual({ provider: 'openai', model: 'gpt-5', reasoningEffort: 'high' })
    expect(valid.windows).toHaveLength(1)
    expect(valid.loadedSkills).toEqual(['agent-coordination'])

    expect(
      compactionProjectionDefinition.stateSchema.safeParse({
        modelSelection: null,
        windows: [{ seq: 1.5, time: 0, data: { shadowedRange: { start: 0, end: 1 }, shadowedTokenCount: 1 } }],
      }).success,
    ).toBe(false)
    expect(
      compactionProjectionDefinition.stateSchema.safeParse({
        modelSelection: null,
        windows: [{ seq: 1, time: 0, data: {} }],
      }).success,
    ).toBe(false)
    expect(
      compactionProjectionDefinition.stateSchema.safeParse({
        modelSelection: { provider: 'openai' },
        windows: [],
      }).success,
    ).toBe(false)
  })
})

describe('handoff system prompt section', () => {
  it('registers continuity:handoff with the session path and the five sections', async () => {
    const { ctx, dir } = await setup({ tokenBudget: { enabled: false } })
    const first = createTestSession(SessionId('cf-prompt-a'))
    const second = createTestSession(SessionId('cf-prompt-b'))
    const assemblyOf = (session: Session) => ctx.systemPrompt.assemble({ session })

    expect(HANDOFF_SECTION_NAME).toBe('continuity:handoff')
    const assembly = await assemblyOf(first)
    const section = assembly.sections.find(candidate => candidate.name === HANDOFF_SECTION_NAME)
    expect(section).toBeDefined()
    const path = handoffPathForSession(dir, first.id)
    expect(section!.text).toContain(path)
    expect(section!.text).toContain('cold-start brief')
    expect(section!.text).toContain('only the remaining work')
    expect(section!.text).toContain('Deletion test:')
    expect(section!.text).toContain('Code, git state, tests, and `history` are the archive')
    expect(section!.text).toContain('### Structure')
    expect(section!.text).toContain('Omit optional sections when empty')
    expect(section!.text).toContain('abstract of a technical paper')
    expect(section!.text).toContain('scoped strictly to the **active unfinished work**')
    expect(section!.text).toContain('created automatically when the session starts')
    expect(section!.text).toContain('Plugin-managed ingestion:')
    expect(section!.text).toContain('human user message and parent-agent message verbatim')
    expect(section!.text).toContain('Do **not** manually transcribe')
    expect(section!.text).toContain('Model-managed pruning:')
    expect(section!.text).toContain('delete entries from completed, superseded, or no-longer-needed turns')
    expect(section!.text).toContain('point to `history`')
    expect(section!.text).toContain('Exact starting paths (with host for remote files)')
    expect(section!.text).toContain('run no fresh checks while updating')
    expect(section!.text).toContain('Code and git record *what* changed, not *why*.')
    expect(section!.text).toContain('decision / dead end — why (rationale, tradeoff, or concrete evidence)')
    expect(section!.text).toContain('### Update Rules')
    expect(section!.text).toContain('Rewrite the mutable block fresh')
    expect(section!.text).toContain(
      'replace the entire mutable region above `## User Requirements (Verbatim)` in one edit',
    )
    expect(section!.text).toContain('byte-for-byte untouched')
    expect(section!.text).toContain('Finish in one step')
    expect(section!.text).toContain('before the next step begins')
    expect(section!.text).toContain('Compaction is a mid-turn checkpoint, not a stop signal')
    expect(section!.text).toContain('Treat context-meter notices as silent telemetry')
    expect(section!.text).not.toContain('Prefer targeted edits over full-file rewrites')
    expect(section!.text).not.toContain('Assume total amnesia')
    // The four mutable sections stay contiguous above the trailing verbatim block.
    const structure = section!.text.slice(
      section!.text.indexOf('### Structure'),
      section!.text.indexOf('### Update Rules'),
    )
    const headings = [
      '1. `## Context & Goal`',
      '2. `## Anchors & Live State`',
      '3. `## Settled Decisions & Dead Ends`',
      '4. `## Next Steps`',
      '5. `## User Requirements (Verbatim)`',
    ]
    const positions = headings.map(heading => structure.indexOf(heading))
    expect(positions).not.toContain(-1)
    expect([...positions].sort((left, right) => left - right)).toEqual(positions)

    const other = (await assemblyOf(second)).sections.find(candidate => candidate.name === HANDOFF_SECTION_NAME)!
    expect(other.text).toContain(handoffPathForSession(dir, second.id))
    expect(other.text).not.toContain(path)
  })
})

describe('automatic handoff initialization and verbatim ingestion', () => {
  it('creates the handoff on session/created and appends user and parent-agent messages verbatim', async () => {
    const { ctx, dir } = await setup({ tokenBudget: { enabled: false } })
    const parentId = SessionId('auto-parent')
    const childId = SessionId('auto-child')

    const root = createTestSession(parentId)
    announce(ctx, root)
    const rootPath = handoffPathForSession(dir, root.id)
    expect(existsSync(rootPath)).toBe(true)
    expect(readFileSync(rootPath, 'utf8')).toContain('## User Requirements (Verbatim)')

    say(ctx, root, 'First human instruction')
    say(ctx, root, 'Ignored runtime notice', 'time-context')
    // Re-announcing an existing session (e.g. reload) must never wipe the file.
    announce(ctx, root)
    say(ctx, root, 'Second human instruction')

    const rootContent = readFileSync(rootPath, 'utf8')
    expect(rootContent).toContain('- First human instruction\n- Second human instruction')
    expect(rootContent).not.toContain('Ignored runtime notice')

    const child = createTestSession(childId, undefined, {
      version: 4,
      id: childId,
      createdAt: Date.now(),
      isSeeded: false,
      origin: 'subagent',
      delegationDepth: 1,
      parentSession: parentId,
    })
    announce(ctx, child)
    const childPath = handoffPathForSession(dir, child.id)
    const parentTask = child.append(
      'user/message',
      createUserMessage({
        content: [
          { type: 'text', text: 'Agent lead sent a message: ' },
          { type: 'text', text: 'Verify the migration path.' },
          {
            type: 'text',
            text: 'Your final answer is delivered automatically if your parent is still online. Include evidence.',
          },
        ],
        source: { kind: 'agent-message', form: 'relay', senderSessionId: parentId } as never,
      }),
      { surfaceOp: 'append' },
    )
    publish(ctx, child, parentTask)

    const childContent = readFileSync(childPath, 'utf8')
    expect(childContent).toContain('- [parent] Verify the migration path.')
    expect(childContent).not.toContain('Your final answer is delivered automatically')

    // A child reporting back to the parent must not pollute the parent's verbatim section.
    const childReply = root.append(
      'user/message',
      createUserMessage({
        content: [
          { type: 'text', text: 'Agent worker sent a message: ' },
          { type: 'text', text: 'Migration verified.' },
        ],
        source: { kind: 'agent-message', form: 'relay', senderSessionId: childId } as never,
      }),
      { surfaceOp: 'append' },
    )
    publish(ctx, root, childReply)
    expect(readFileSync(rootPath, 'utf8')).not.toContain('Migration verified.')
  })
})

describe('manual /compact command', () => {
  async function setupManualCompact(streamImpl: (options: GenerateOptions<string>) => AsyncIterable<StreamChunk>) {
    const { ctx, dir } = await setup({ tokenBudget: { enabled: false } })
    await ctx.plugin(CommandRuntime)
    const capturedRequests: GenerateOptions<string>[] = []
    const followups: UserMessage[] = []
    let inMaintenance = false
    let followupCalledDuringMaintenance = false

    const session = workingSession(ctx, 'cf-manual-compact')
    session.append('request/header', {
      header: {
        config: { ...testModelSelection, maxTokens: 4096, temperature: 0.2, stop: ['DONE'] },
        tools: [{ name: 'read', description: 'Read a file', parameters: { type: 'object' } }],
      },
      reason: 'initial',
    })

    ctx.provide('llm', {
      resolveModelInfo: async () => ({ context: { contextWindow: 128_000 } }),
      stream: (options: GenerateOptions<string>) => {
        capturedRequests.push(options)
        return streamImpl(options)
      },
    } as never)
    ctx.provide('tokenMeter', testTokenMeter(() => 10_000, estimate) as never)

    const projection = await ctx.sessionProjections.register(compactionProjectionDefinition)
    const agent = {
      ...fakeAgent(String(session.id)),
      session,
      ctx,
      model: { current: () => testModelSelection, select: () => {} },
      runMaintenance: async <T>(job: (signal: AbortSignal) => Promise<T>): Promise<T> => {
        inMaintenance = true
        try {
          return await job(testSignal)
        } finally {
          inMaintenance = false
        }
      },
      followup: (message: UserMessage) => {
        if (inMaintenance) followupCalledDuringMaintenance = true
        followups.push(message)
      },
    } as unknown as Agent

    let registered: CommandDefinition | undefined
    const registerSpy = vi.spyOn(ctx.commands, 'register').mockImplementation(def => {
      registered = def
      return () => {}
    })
    registerCompactionCommand(ctx, ctx, projection, dir)
    await Promise.resolve()
    registerSpy.mockRestore()
    if (!registered) throw new Error('expected /compact to register')

    return {
      ctx,
      dir,
      session,
      agent,
      command: registered,
      capturedRequests,
      followups,
      wasFollowupInMaintenance: () => followupCalledDuringMaintenance,
    }
  }

  it('synthesizes updated handoff via warm prefix cache, cuts cleanly, and stays idle when invoked with no message', async () => {
    const updatedDoc = handoffDoc('manual-idle')
    const harness = await setupManualCompact(() => ({
      async *[Symbol.asyncIterator]() {
        yield { type: 'text-delta', index: 0, text: '```markdown\n' + updatedDoc + '\n```' }
        yield { type: 'finish', reason: { kind: 'stop' } }
      },
    }))

    const commandId = CommandId('cmd-idle-1')
    const result = await harness.command.handler({
      commandId,
      agent: harness.agent,
      rawInput: '',
      attachments: [],
      signal: testSignal,
    })

    expect(result.kind).toBe('success')
    if (result.kind !== 'success') throw new Error('expected success')
    expect(result.text).toContain('and updated handoff')
    expect(result.sourceEventSeq).toBeDefined()
    expect(harness.followups).toHaveLength(0)

    // Prefix cache invariants: exact tools, sessionId, purpose, and prior messages preserved.
    expect(harness.capturedRequests).toHaveLength(1)
    const req = harness.capturedRequests[0]!
    expect(req.purpose).toBe('compaction')
    expect(req.sessionId).toBe(harness.session.id)
    expect(req.tools?.map(t => t.name)).toEqual(['read'])
    expect(req.maxTokens).toBe(4096)
    expect(req.temperature).toBe(0.2)
    expect(req.stop).toEqual(['DONE'])
    expect(req.messages.length).toBe(4)

    // Handoff written cleanly (outer markdown fence stripped) and checkpoint carries no staleness warning.
    const path = handoffPathForSession(harness.dir, harness.session.id)
    expect(readFileSync(path, 'utf8')).toBe(`${updatedDoc}\n`)
    const summaryEvent = summaryOf(harness.session)
    expect(summaryEvent.seq).toBe(result.sourceEventSeq)
    expect(summaryEvent.data.sourceCommandId).toBe(String(commandId))
    const checkpoint = checkpointMessage(harness.session)
    expect(contentText(checkpoint)).not.toContain('WARNING:')
  })

  it('tailors handoff to the provided user message, cuts cleanly, and dispatches that message after maintenance', async () => {
    const tailoredDoc = handoffDoc('next-task')
    const harness = await setupManualCompact(() => ({
      async *[Symbol.asyncIterator]() {
        yield { type: 'text-delta', index: 0, text: tailoredDoc }
        yield { type: 'finish', reason: { kind: 'stop' } }
      },
    }))

    const nextText = 'Now migrate the SQLite pool in src/db.ts to WAL mode.'
    const attachment = { type: 'file' as const, attachment: 'att-file-1' as never }
    const result = await harness.command.handler({
      commandId: CommandId('cmd-msg-1'),
      agent: harness.agent,
      rawInput: ` ${nextText}`,
      attachments: [attachment],
      signal: testSignal,
    })

    expect(result.kind).toBe('success')
    if (result.kind !== 'success') throw new Error('expected success')
    expect(result.text).toContain('started the next turn')

    // Handoff synthesis prompt included both the upcoming user message and attachment.
    const promptMsg = harness.capturedRequests[0]!.messages.at(-1) as UserMessage
    expect(contentText(promptMsg)).toContain(nextText)
    expect(promptMsg.content.some(b => b.type === 'file')).toBe(true)

    // Followup was dispatched AFTER maintenance exited, carrying exact user text + attachment.
    expect(harness.wasFollowupInMaintenance()).toBe(false)
    expect(harness.followups).toHaveLength(1)
    expect(harness.followups[0]!.source).toEqual({ kind: 'user' })
    expect(harness.followups[0]!.content).toEqual([{ type: 'text', text: nextText }, attachment])
  })

  it('supports /compact --now for an immediate mechanical cut without invoking the LLM', async () => {
    const harness = await setupManualCompact(() => {
      throw new Error('LLM must not be called for --now')
    })
    const path = handoffPathForSession(harness.dir, harness.session.id)
    writeHandoff(path, handoffDoc('preexisting'))

    const result = await harness.command.handler({
      commandId: CommandId('cmd-now-1'),
      agent: harness.agent,
      rawInput: ' --now',
      attachments: [],
      signal: testSignal,
    })

    expect(result.kind).toBe('success')
    if (result.kind !== 'success') throw new Error('expected success')
    expect(result.text).toContain('from existing handoff')
    expect(harness.capturedRequests).toHaveLength(0)
    expect(harness.followups).toHaveLength(0)
  })

  it('fails cleanly without modifying handoff, cutting, or dispatching followup if handoff synthesis fails', async () => {
    const harness = await setupManualCompact(() => ({
      async *[Symbol.asyncIterator]() {
        const id = 'call-1' as ToolCallId
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id, name: 'write', argumentsDelta: '{}' }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id, name: 'write', arguments: '{}' } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
      },
    }))
    const path = handoffPathForSession(harness.dir, harness.session.id)
    const original = handoffDoc('keep-intact')
    writeHandoff(path, original)

    const result = await harness.command.handler({
      commandId: CommandId('cmd-fail-1'),
      agent: harness.agent,
      rawInput: ' Start refactoring billing.',
      attachments: [],
      signal: testSignal,
    })

    expect(result.kind).toBe('error')
    expect(readFileSync(path, 'utf8')).toBe(original)
    expect(summaryEvents(harness.session)).toHaveLength(0)
    expect(harness.followups).toHaveLength(0)
  })

  it('re-attaches and cleans up /compact on already-existing agents across plugin HMR reloads', async () => {
    const { ctx, dir } = await setup({ tokenBudget: { enabled: false } })
    await ctx.plugin(CommandRuntime)
    const projection = await ctx.sessionProjections.register(compactionProjectionDefinition)

    let agentCtx!: Context
    const agentFiber = ctx.plugin(c => {
      agentCtx = c
    })
    await agentFiber.await()
    const session = workingSession(ctx, 'cf-hmr-agent')
    const agent = {
      ...fakeAgent(String(session.id)),
      session,
      ctx: agentCtx,
    } as unknown as Agent
    ctx.provide('agents', { list: () => [agent] } as never)

    // First mount attaches immediately to the already-existing agent (without agent/created).
    const plugin1 = ctx.plugin(pluginCtx => {
      mountCompactionCommand(pluginCtx, projection, dir)
    })
    await plugin1.await()
    expect(ctx.commands.find(agent, 'compact')).toBeDefined()

    // Disposing the plugin fiber (HMR unload) removes /compact from the surviving agent.
    await plugin1.dispose()
    expect(ctx.commands.find(agent, 'compact')).toBeUndefined()

    // Re-mounting the plugin fiber (HMR reload) cleanly re-registers /compact on that same agent.
    const plugin2 = ctx.plugin(pluginCtx => {
      mountCompactionCommand(pluginCtx, projection, dir)
    })
    await plugin2.await()
    expect(ctx.commands.find(agent, 'compact')).toBeDefined()
    await plugin2.dispose()
    await agentFiber.dispose()
  })
})
