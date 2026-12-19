import { describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { SessionId, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession, TestSessionDataService } from './fixtures/test-session.js'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { z } from 'zod'
import { registerProjection, selectedModel, surfaceEvents } from '../src/session-runtime.js'

const definition = {
  key: 'test-runtime-compatibility',
  stateVersion: 1,
  stateSchema: z.boolean(),
  init: () => false,
  apply: (state: boolean) => state,
}

describe('Session runtime compatibility', () => {
  it('prefers the durable selection over an older request header on Desktop', () => {
    const session = createTestSession(SessionId('desktop-model'))
    session.append('request/header', { reason: 'initial', header: { config: { provider: 'old', model: 'old' } } })
    const agent = { session, options: { provider: 'fallback', model: 'fallback' } } as unknown as Agent
    const recorded = { provider: 'selected', model: 'selected' }
    expect(selectedModel(agent, recorded)).toEqual(recorded)
    expect(selectedModel(agent, null)).toMatchObject({ provider: 'old', model: 'old' })
  })

  it('reads the handle returned by a current host', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    const projection = await registerProjection(ctx, definition)
    expect(projection.stateOf(createTestSession(SessionId('current-runtime')))).toBe(false)
    await ctx.fiber.dispose()
  })

  it('reads a Desktop host registration through its registry', async () => {
    const stateOf = vi.fn(() => false)
    const registry = { register: vi.fn(() => () => {}), stateOf }
    const ctx = { sessionProjections: registry } as unknown as Context
    const session = createTestSession(SessionId('desktop-runtime'))
    const projection = await registerProjection(ctx, definition)
    expect(projection.stateOf(session)).toBe(false)
    expect(stateOf).toHaveBeenCalledWith(session, definition.key)
  })

  it('reads legacy surface nodes when the host has no surface event accessor', () => {
    const session = createTestSession(SessionId('desktop-surface'))
    const event = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'visible' }],
        source: { kind: 'user' },
      }),
      { surfaceOp: 'append' },
    )
    const legacy = {
      surface: { nodes: [event.seq] },
      eventAt: (seq: number) => (seq === event.seq ? event : undefined),
    } as unknown as Session
    expect(surfaceEvents(legacy)).toEqual([event])
    expect(surfaceEvents(session)).toEqual([event])
  })
})
