import { describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { SessionId } from '@deepseek-ai/dsh-session'
import { createTestSession, forkTestSession, TestSessionDataService } from '../fixtures/test-session.js'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import {
  MEMORY_AWARENESS_SECTION,
  memoryAwarenessProjectionDefinition,
  registerMemoryAwarenessProjection,
  withAwarenessContext,
} from '../../src/memory/awareness.js'

describe('memory awareness session projection', () => {
  it('retains prior injection after replacement, restore, and fork', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    const projection = await ctx.sessionProjections.register(memoryAwarenessProjectionDefinition)
    const session = createTestSession(SessionId('memory-awareness-parent'))
    expect(projection.stateOf(session).injected).toBe(false)

    const awareness = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'memory awareness' }],
        source: {
          kind: 'runtime-context',
          form: 'snapshot',
          sections: [{ name: MEMORY_AWARENESS_SECTION, text: 'memory awareness' }],
        },
      }),
      { surfaceOp: 'append' },
    )
    expect(projection.stateOf(session).injected).toBe(true)

    session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'checkpoint' }],
        source: { kind: 'user' },
      }),
      {
        surfaceOp: { op: 'replace', startSeq: awareness.seq, endSeq: awareness.seq },
        sourceEventSeqs: [awareness.seq],
      },
    )
    expect(projection.stateOf(session).injected).toBe(true)

    const restored = createTestSession(SessionId('memory-awareness-restored'), session.snapshotEvents())
    expect(projection.stateOf(restored).injected).toBe(true)
    const fork = forkTestSession(session, SessionId('memory-awareness-fork'))
    expect(projection.stateOf(fork).injected).toBe(true)
  })

  it('resets after a compaction that shadows the awareness message', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    const projection = await ctx.sessionProjections.register(memoryAwarenessProjectionDefinition)
    const session = createTestSession(SessionId('awareness-shadowed'))
    const awareness = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'memory awareness' }],
        source: {
          kind: 'runtime-context',
          form: 'snapshot',
          sections: [{ name: MEMORY_AWARENESS_SECTION, text: 'memory awareness' }],
        },
      }),
      { surfaceOp: 'append' },
    )
    expect(projection.stateOf(session).injected).toBe(true)

    session.append('compaction/summary', {
      compactionId: 'test-compaction',
      summary: [{ type: 'text', text: '# Handoff' }],
      shadowedRange: { start: Number(awareness.seq), end: Number(awareness.seq) },
      shadowedSeqs: [Number(awareness.seq)],
      shadowedTokenCount: 3,
      provider: 'test',
      model: 'test-model',
    })
    expect(projection.stateOf(session).injected).toBe(false)
  })

  it('keeps an awareness message that the compaction does not shadow', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    const projection = await ctx.sessionProjections.register(memoryAwarenessProjectionDefinition)
    const session = createTestSession(SessionId('awareness-unshadowed'))
    const awareness = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'memory awareness' }],
        source: {
          kind: 'runtime-context',
          form: 'snapshot',
          sections: [{ name: MEMORY_AWARENESS_SECTION, text: 'memory awareness' }],
        },
      }),
      { surfaceOp: 'append' },
    )
    session.append('compaction/summary', {
      compactionId: 'test-compaction',
      summary: [{ type: 'text', text: '# Handoff' }],
      shadowedRange: { start: Number(awareness.seq) + 1, end: Number(awareness.seq) + 2 },
      shadowedSeqs: [Number(awareness.seq) + 1, Number(awareness.seq) + 2],
      shadowedTokenCount: 3,
      provider: 'test',
      model: 'test-model',
    })
    expect(projection.stateOf(session).injected).toBe(true)
  })
  it('reinjects once in the window a compaction opened', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    const projection = await ctx.sessionProjections.register(memoryAwarenessProjectionDefinition)
    const session = createTestSession(SessionId('awareness-reinject'))

    let preStep: ((payload: unknown, next: () => Promise<unknown>) => Promise<unknown>) | undefined
    const hookCtx = {
      on: (event: string, handler: typeof preStep) => {
        if (event === 'agent/pre-step') preStep = handler
      },
      logger: { debug: () => {} },
    } as unknown as Context
    const getAwareness = vi.fn(() => ({ markdown: 'memory directory' }))
    registerMemoryAwarenessProjection(hookCtx, { projection, getAwareness })
    const payload = { agent: { session }, turn: 1, step: 1, signal: new AbortController().signal }
    const entered = async () => ({ kind: 'enter', messages: [] as unknown[] })

    const first = await preStep!(payload, entered)
    expect(getAwareness).toHaveBeenCalledTimes(1)
    expect(JSON.stringify(first)).toContain('memory directory')

    // One attempt per window: a later step in the same window stays quiet.
    const repeat = await preStep!(payload, entered)
    expect(getAwareness).toHaveBeenCalledTimes(1)
    expect(JSON.stringify(repeat)).not.toContain('memory directory')

    // The harness commits the injected message; the projection now records it.
    const awareness = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'memory directory' }],
        source: {
          kind: 'runtime-context',
          form: 'snapshot',
          sections: [{ name: MEMORY_AWARENESS_SECTION, text: 'memory directory' }],
        },
      }),
      { surfaceOp: 'append' },
    )
    expect(projection.stateOf(session).injected).toBe(true)

    // The compaction shadows the injected message, so the next window injects once.
    session.append('compaction/summary', {
      compactionId: 'test-compaction',
      summary: [{ type: 'text', text: '# Handoff' }],
      shadowedRange: { start: Number(awareness.seq), end: Number(awareness.seq) },
      shadowedSeqs: [Number(awareness.seq)],
      shadowedTokenCount: 3,
      provider: 'test',
      model: 'test-model',
    })
    expect(projection.stateOf(session).injected).toBe(false)
    const second = await preStep!(payload, entered)
    expect(getAwareness).toHaveBeenCalledTimes(2)
    expect(JSON.stringify(second)).toContain('memory directory')
  })

  it('does not request awareness again after restoring a session', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    const projection = await ctx.sessionProjections.register(memoryAwarenessProjectionDefinition)
    const original = createTestSession(SessionId('awareness-before-restore'))
    original.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'memory awareness' }],
        source: {
          kind: 'runtime-context',
          form: 'snapshot',
          sections: [{ name: MEMORY_AWARENESS_SECTION, text: 'memory awareness' }],
        },
      }),
      { surfaceOp: 'append' },
    )
    const restored = createTestSession(SessionId('awareness-after-restore'), original.snapshotEvents())

    let preStep: ((payload: unknown, next: () => Promise<unknown>) => Promise<unknown>) | undefined
    const hookCtx = {
      on: (event: string, handler: typeof preStep) => {
        if (event === 'agent/pre-step') preStep = handler
      },
    } as unknown as Context
    const getAwareness = vi.fn(() => ({ markdown: 'memory directory' }))
    registerMemoryAwarenessProjection(hookCtx, { projection, getAwareness })
    const decision = { kind: 'enter', messages: [] }
    expect(
      await preStep!(
        { agent: { session: restored }, turn: 1, step: 1, signal: new AbortController().signal },
        async () => decision,
      ),
    ).toBe(decision)
    expect(getAwareness).not.toHaveBeenCalled()
  })

  it('augments an existing snapshot runtime-context and preserves a non-snapshot runtime-context', () => {
    const existingSnapshot = createUserMessage({
      content: [{ type: 'text', text: 'base' }],
      source: { kind: 'runtime-context', form: 'snapshot', sections: [{ name: 'time', text: 'now' }] },
    })
    const augmented = withAwarenessContext({ kind: 'enter', messages: [existingSnapshot] }, 'memory directory')
    expect(augmented.kind).toBe('enter')
    if (augmented.kind === 'enter') {
      expect(augmented.messages).toHaveLength(1)
      const src = augmented.messages[0]!.source
      expect(src.kind === 'runtime-context' && src.form === 'snapshot' ? src.sections.map(s => s.name) : []).toEqual([
        'time',
        MEMORY_AWARENESS_SECTION,
      ])
    }

    const nonSnapshot = createUserMessage({
      content: [{ type: 'text', text: 'cleared' }],
      source: { kind: 'runtime-context', form: 'notice', summary: 'cleared' },
    })
    const appended = withAwarenessContext({ kind: 'enter', messages: [nonSnapshot] }, 'memory directory')
    expect(appended.kind).toBe('enter')
    if (appended.kind === 'enter') {
      expect(appended.messages).toHaveLength(2)
      expect(appended.messages[0]).toBe(nonSnapshot)
      const src = appended.messages[1]!.source
      expect(src.kind === 'runtime-context' && src.form === 'snapshot' ? src.sections.map(s => s.name) : []).toEqual([
        MEMORY_AWARENESS_SECTION,
      ])
    }
  })
})
