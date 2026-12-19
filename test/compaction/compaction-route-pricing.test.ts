import { expect, it } from 'vitest'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { createMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import { SessionId, type SessionEvent, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession } from '../fixtures/test-session.js'
import TokenMeter from '@deepseek-ai/dsh-token-meter'
import { compactSession } from '../../src/compaction/compaction.js'
import { handoffPathForSession } from '../../src/compaction/handoff.js'
import { announce, fakeAgent, publish, setup, testModelSelection } from '../fixtures/fixtures.js'

const HANDOFF_MARKER = 'ROUTE PRICED HANDOFF'

/** A structurally valid handoff document. */
function handoffDocument(marker = HANDOFF_MARKER): string {
  return [
    '## Context & Goal',
    '',
    `Price the compacted surface for ${marker}.`,
    '',
    '## Anchors & Live State',
    '',
    'Pricing the compacted surface.',
    '',
    '## Settled Decisions & Dead Ends',
    '',
    'Removed the checkpoint tree.',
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

function lastSummary(session: Session): SessionEvent<'compaction/summary'> {
  const summary = session
    .snapshotEvents()
    .filter((event): event is SessionEvent<'compaction/summary'> => event.type === 'compaction/summary')
    .at(-1)
  if (summary === undefined) throw new Error('expected a compaction summary')
  return summary
}

function writeHandoff(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, text, 'utf8')
}

function image(name: string) {
  return {
    type: 'image' as const,
    attachment: {
      attachmentId: `sha256:${name.padEnd(64, '0')}` as never,
      mediaType: 'image/png' as const,
      bytes: 2048,
      width: 800,
      height: 800,
    },
  }
}

it('accepts a pointer window after removing an image priced under the current route', async () => {
  const { ctx, dir, projection } = await setup({ tokenBudget: { enabled: false } }, context => {
    context.provide('llm', {
      imageRequestPricing: () => ({
        priceImages: (images: readonly unknown[]) => images.map(() => ({ visualTokens: 40_000, text: 'image' })),
      }),
      fileRequestText: () => 'file',
    })
  })
  await ctx.plugin(TokenMeter)
  const meter = ctx.get('tokenMeter') as TokenMeter
  const session = createTestSession(SessionId('audit-real-image-meter'))
  announce(ctx, session)
  session.append('request/header', { reason: 'initial', header: { config: testModelSelection } })
  const first = session.append(
    'user/message',
    createUserMessage({
      content: [{ type: 'text', text: 'The task document' }, image('first')],
      source: { kind: 'user' },
    }),
    { surfaceOp: 'append' },
  )
  publish(ctx, session, first)
  const second = session.append(
    'user/message',
    createUserMessage({
      content: [{ type: 'text', text: 'Old screenshot' }, image('second')],
      source: { kind: 'user' },
    }),
    { surfaceOp: 'append' },
  )
  publish(ctx, session, second)
  const agent = Object.assign(fakeAgent(String(session.id)), { session })
  const before = meter.measure(session)
  expect(before.totalTokens).toBeGreaterThan(80_000)

  const handoffPath = handoffPathForSession(dir, session.id)
  writeHandoff(handoffPath, handoffDocument())
  const result = await compactSession(
    projection,
    { tokenMeter: meter, sessionData: ctx.sessionData, sessionProjections: ctx.sessionProjections },
    agent,
    {
      modelSelection: testModelSelection,
      contextWindow: 50_000,
      rootDir: dir,
      handoffUpdated: true,
    },
  )
  expect(result.compacted).toBe(true)
  expect(meter.measure(session).totalTokens).toBeLessThan(50_000)
  expect(session.surface.nodes).toHaveLength(1)

  const summary = lastSummary(session)
  expect(summary.data.summary).toEqual([{ type: 'text', text: handoffDocument() }])
  expect(summary.data.shadowedSeqs).toEqual([first.seq, second.seq])
  expect(summary.data.shadowedRange).toEqual({ start: first.seq, end: second.seq })
})

it('rejects a pointer window that exceeds the newly selected model capacity', async () => {
  const { ctx, dir, projection } = await setup({ tokenBudget: { enabled: false } }, context => {
    context.provide('llm', {
      imageRequestPricing: (_provider: string, model: string) => ({
        priceImages: (images: readonly unknown[]) =>
          images.map(() => ({ visualTokens: model === 'new-model' ? 40_000 : 10, text: 'image' })),
      }),
      fileRequestText: () => 'file',
    })
  })
  await ctx.plugin(TokenMeter)
  const meter = ctx.get('tokenMeter') as TokenMeter
  const session = createTestSession(SessionId('audit-switched-image-meter'))
  announce(ctx, session)
  session.append('request/header', { reason: 'initial', header: { config: { provider: 'test', model: 'old-model' } } })
  const head = session.append(
    'system/message',
    {
      turn: 1,
      step: 1,
      message: createMessage({
        role: 'system',
        content: [{ type: 'text', text: 'System head' }, image('a')],
        source: { kind: 'system-prompt' },
      }),
    },
    { surfaceOp: 'append' },
  )
  publish(ctx, session, head)
  const source = session.append(
    'user/message',
    createUserMessage({
      content: [{ type: 'text', text: 'The task document' }],
      source: { kind: 'user' },
    }),
    { surfaceOp: 'append' },
  )
  publish(ctx, session, source)
  const nextModel = { provider: 'test', model: 'new-model' }
  const agent = Object.assign(fakeAgent(String(session.id)), { session })
  const surfaceBefore = [...session.surface.nodes]

  const result = await compactSession(
    projection,
    { tokenMeter: meter, sessionData: ctx.sessionData, sessionProjections: ctx.sessionProjections },
    agent,
    {
      modelSelection: nextModel,
      contextWindow: 5_000,
      rootDir: dir,
      handoffUpdated: true,
    },
  )

  expect(result.compacted).toBe(false)
  if (result.compacted) throw new Error('expected a capacity refusal')
  expect(result.reason).toContain('above the 5000-token context capacity')
  expect(session.snapshotEvents().some(event => event.type === 'compaction/summary')).toBe(false)
  expect(session.surface.nodes).toEqual(surfaceBefore)
  expect(
    session
      .snapshotEvents()
      .some(
        event =>
          event.type === 'compaction/end' &&
          event.data.error?.includes('above the 5000-token context capacity') === true,
      ),
  ).toBe(true)
  expect(meter.measure(session, { config: nextModel }).totalTokens).toBeGreaterThan(5_000)
})
