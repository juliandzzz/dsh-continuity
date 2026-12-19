import { describe, expect, it } from 'vitest'
import { existsSync } from 'node:fs'
import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { SessionId, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession, TestSessionDataService } from '../fixtures/test-session.js'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import * as HistoryNotes from '../../src/index.js'
import {
  INDEXED_USER_SOURCES,
  historyEventOf,
  isIndexedUserSource,
  sliceCodePoints,
} from '../../src/history/history-event.js'

import {
  setup,
  resumeContext,
  fakeAgent,
  execute,
  valueOf,
  errorOf,
  textOf,
  newSession,
  announce,
  say,
  callTool,
  answerTool,
  compact,
  settle,
} from '../fixtures/fixtures.js'
import { onTempCleanup, tempRoot } from '../fixtures/temp-root.js'

describe('history recording and tools', () => {
  it('decides indexability from the source allowlist alone', () => {
    // The allowlist is the whole rule: no text heuristics, no length thresholds.
    expect(isIndexedUserSource(undefined)).toBe(true)
    expect(isIndexedUserSource('user')).toBe(true)
    for (const expected of ['goal', 'team-message', 'user-approval']) {
      expect(INDEXED_USER_SOURCES.has(expected)).toBe(true)
    }

    // Per-turn context the host and plugins regenerate.
    for (const injected of [
      'time-context',
      'agent-instructions',
      'runtime-context',
      'skill-catalog',
      'tool-jobs',
      'model-selection',
      'plugin:dsh-continuity',
      'plugin:anything-else',
    ])
      expect(isIndexedUserSource(injected)).toBe(false)

    // An unknown new source stays out until someone adds it deliberately.
    expect(isIndexedUserSource('some-future-injection')).toBe(false)
  })

  it('guards untrusted logged event boundaries in historyEventOf', () => {
    expect(historyEventOf({ type: 'user/message', seq: 0, time: Number.NaN, data: { content: [] } })).toBeUndefined()
    expect(
      historyEventOf({ type: 'user/message', seq: 0, time: Number.POSITIVE_INFINITY, data: { content: [] } }),
    ).toBeUndefined()
    expect(historyEventOf({ type: 'user/message', seq: 0, time: 1 })).toBeUndefined()
    expect(historyEventOf({ type: 'assistant/message', seq: 1, time: 1, data: {} })).toBeUndefined()
    expect(historyEventOf({ type: 'tool/call', seq: 2, time: 1, data: { name: 'read' } })).toBeUndefined()
    expect(historyEventOf({ type: 'tool/result', seq: 3, time: 1, data: { message: {} } })).toBeUndefined()
    expect(
      historyEventOf({
        type: 'tool/call',
        seq: 4,
        time: 100,
        data: { name: 'read', arguments: '{"path":"a.ts"}', callId: 'c1' },
      }),
    ).toEqual({
      seq: 4,
      time: 100,
      type: 'tool/call',
      text: 'read({"path":"a.ts"})',
      indexedText: 'read(path=a.ts)',
      tool_name: 'read',
      call_id: 'c1',
    })
  })

  it('slices text accurately by Unicode code points', () => {
    expect(sliceCodePoints('A😀文BC', 0, 3)).toEqual({ text: 'A😀文', truncated: true })
    expect(sliceCodePoints('A😀文BC', 1, 2)).toEqual({ text: '😀文', truncated: true })
    expect(sliceCodePoints('A😀文BC', 2)).toEqual({ text: '文BC', truncated: false })
    expect(sliceCodePoints('A😀文BC', 0, 5)).toEqual({ text: 'A😀文BC', truncated: false })
    expect(sliceCodePoints('A😀文BC', 10, 5)).toEqual({ text: '', truncated: false })
  })

  it('records surface events and serves them back', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-hist-1')
    const session = newSession('sess-hist-1')
    announce(ctx, session)
    say(ctx, session, 'Remember the deployment key is haybale-7.')
    callTool(ctx, session, 'read', '{"path":"notes.txt"}', 'c1')
    answerTool(ctx, session, 'c1', 'the file says hello')
    await settle()

    const list = textOf(await execute(ctx, 'history', { request: { type: 'items', recent_first: true } }, agent))
    expect(list).toContain('[id: i2]')
    expect(list).toContain('assistant/read')
    expect(list).toContain('Remember the deployment key')
    // The indexed tool-call description is listed; the result payload is not stored.
    expect(list).toContain('read(path=notes.txt)')

    // Read the tool result item (i2): its payload comes from the session log.
    const toolRead = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i2' } }, agent),
    )
    expect(toolRead.text).toBe('the file says hello')

    const read = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0' } }, agent),
    )
    expect(read.text).toBe('Remember the deployment key is haybale-7.')

    const search = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'haybale-7' } }, agent),
    )
    expect(search.items.map(match => match.item)).toEqual(['i0'])

    // Tool-call descriptions are searchable; tool-result payloads are not.
    const callSearch = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'notes.txt' } }, agent),
    )
    expect(callSearch.items.map(match => match.item)).toEqual(['i1'])
    const payloadSearch = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'the file says hello' } }, agent),
    )
    expect(payloadSearch.items).toHaveLength(0)
  })

  it('surfaces tool failures and message origins in the rendered output', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-render-tags')
    const session = newSession('sess-render-tags')
    announce(ctx, session)
    say(ctx, session, 'a human turn')
    say(ctx, session, 'Objective: keep the build green.', 'goal')
    callTool(ctx, session, 'read', '{"path":"missing.txt"}', 'c1')
    answerTool(ctx, session, 'c1', 'read failed', { name: 'ENOENT', code: 'no-such-file' })
    await settle()

    const list = textOf(await execute(ctx, 'history', { request: { type: 'items' } }, agent))
    expect(list).toContain('error: ENOENT')
    expect(list).toContain('source: goal')
    // `user` is the ordinary origin, so it stays untagged.
    expect(list).not.toContain('source: user')

    const read = textOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i3' } }, agent))
    expect(read).toContain('error: ENOENT')
  })

  it('keeps injected context out of the index while a real message stays addressable', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-injected')
    const session = newSession('sess-injected')
    announce(ctx, session)
    const humanSeq = Number(say(ctx, session, 'the real instruction is copper-3').seq)
    // The host writes these around every turn; none of them is conversation.
    say(ctx, session, 'Time sampled while preparing step 1: 12:00', 'time-context')
    say(ctx, session, 'You are an agent. Follow the repository rules.', 'agent-instructions')
    say(ctx, session, '- skill: safety', 'skill-catalog')
    say(ctx, session, 'Injected background.', 'runtime-context')
    say(ctx, session, 'background job finished', 'tool-jobs')
    say(ctx, session, 'Context is approaching the automatic compaction threshold.', 'plugin:dsh-continuity')
    say(ctx, session, '[model changed: session continues with another model]', 'model-selection')
    await settle()

    const all = textOf(await execute(ctx, 'history', { request: { type: 'items' } }, agent))
    expect(all).toContain('copper-3')
    for (const boilerplate of [
      'Time sampled',
      'Follow the repository rules',
      'skill: safety',
      'Injected background',
      'background job finished',
      'approaching the automatic compaction',
      'model changed',
    ])
      expect(all).not.toContain(boilerplate)

    // The log keeps the events; only the index drops them, so the real message
    // keeps the address it was appended with.
    const read = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: `i${humanSeq}` } }, agent),
    )
    expect(read.text).toBe('the real instruction is copper-3')
  })

  it('indexes supplied skill instructions, so a search still finds them', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-skill-source')
    const session = newSession('sess-skill-source')
    announce(ctx, session)
    say(ctx, session, '# Skill: rust-skills\nPrefer owned values over clones.', 'skill-invocation')
    await settle()

    const list = textOf(await execute(ctx, 'history', { request: { type: 'items' } }, agent))
    expect(list).toContain('Prefer owned values over clones')
    expect(list).toContain('source: skill-invocation')
    const search = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'owned values' } }, agent),
    )
    expect(search.items.map(match => match.item)).toEqual(['i0'])
  })

  it('reads a character range and rejects bad ids', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-hist-2')
    const session = newSession('sess-hist-2')
    announce(ctx, session)
    say(ctx, session, 'abcdef')
    await settle()

    const sliced = valueOf<{ text: string; truncated?: boolean }>(
      await execute(
        ctx,
        'history',
        { request: { type: 'item', item_id: 'i0', offset_chars: 2, limit_chars: 3 } },
        agent,
      ),
    )
    expect(sliced.text).toBe('cde')
    expect(sliced.truncated).toBe(true)

    expect(errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'nope' } }, agent))).toMatch(
      /invalid item_id/,
    )
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i9' } }, agent))).toMatch(
      /no history item/,
    )
  })

  it('records semantic compaction while retaining history around the summary', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-hist-3')
    const session = newSession('sess-hist-3')
    announce(ctx, session)
    say(ctx, session, 'before compaction')
    compact(ctx, session, 1234)
    say(ctx, session, 'after compaction')
    await settle()

    // The boundary keeps its item identity and system role, with no indexed text.
    const boundaries = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', role: 'system' } }, agent),
    )
    expect(boundaries.items.map(item => item.item)).toEqual(['i1'])
    expect(boundaries.items[0]?.text).toBe('')

    const all = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, agent),
    )
    expect(all.items.map(item => [item.item, item.text])).toEqual([
      ['i0', 'before compaction'],
      ['i1', ''],
      ['i2', 'after compaction'],
    ])
  })

  it('keeps an identity row for every compaction boundary even without orientation', async () => {
    // Regression: the recorder used to return 'undefined' for 'compaction/summary'
    // whenever the optional orientation prose was absent, so no item row existed and
    // its iN address could not be read back from the log.
    const { ctx } = await setup()
    const agent = fakeAgent('sess-hist-frozen')
    const session = newSession('sess-hist-frozen')
    announce(ctx, session)
    say(ctx, session, 'era zero')
    compact(ctx, session, 10)
    say(ctx, session, 'era one')
    compact(ctx, session, 20)
    say(ctx, session, 'era two')
    await settle()

    const boundaries = valueOf<{ items: Array<{ item: string; type: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', role: 'system' } }, agent),
    )
    expect(boundaries.items.map(item => [item.item, item.type])).toEqual([
      ['i1', 'compaction/summary'],
      ['i3', 'compaction/summary'],
    ])

    // Each boundary address resolves to the logged event (empty payload, still identity-stable).
    for (const itemId of ['i1', 'i3']) {
      const read = valueOf<{ item: string; text: string }>(
        await execute(ctx, 'history', { request: { type: 'item', item_id: itemId } }, agent),
      )
      expect(read.item).toBe(itemId)
      expect(read.text).toBe('')
    }
  })

  it('keeps compaction checkpoint prose out of the index but readable from the log', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-hist-orientation')
    const session = newSession('sess-hist-orientation')
    announce(ctx, session)
    say(ctx, session, 'prose marker only')
    compact(ctx, session, 42, 'checkpoint summary marker text')
    await settle()

    // The checkpoint is not searchable: compaction content is never persisted.
    expect(
      valueOf<{ items: unknown[] }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'checkpoint summary marker' } }, agent),
      ).items,
    ).toHaveLength(0)

    // The list shows the handoff snapshot as the boundary preview.
    const preview = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', role: 'system' } }, agent),
    )
    expect(preview.items.map(item => [item.item, item.text])).toEqual([['i1', 'checkpoint summary marker text']])

    // Its item address still resolves to the logged checkpoint payload.
    const read = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i1' } }, agent),
    )
    expect(read.text).toBe('checkpoint summary marker text')
  })

  it('dedupes backfill and restart, seeding the watermark from the store', async () => {
    const { ctx, dir } = await setup()
    const session = newSession('sess-hist-4')
    announce(ctx, session)
    announce(ctx, session)
    say(ctx, session, 'only once')
    await settle()

    // SQLite is the sole store: no JSONL file is created, and the item is
    // stored exactly once.
    expect(existsSync(join(dir, 'sess-hist-4', 'history.jsonl'))).toBe(false)

    // A restart reseeds the session from storage and republishes nothing:
    // a new plugin over the same root must not duplicate the old items, and
    // must continue the window counter from the store.
    const second = new Context()
    onTempCleanup(() => second.fiber.dispose())
    await second.plugin(TestSessionDataService)
    await second.plugin(SessionProjectionRegistry)
    await second.plugin(SystemPrompt)
    await second.plugin(ToolRuntime)
    await second.plugin(NativeToolRegistry)
    await second.plugin(HistoryNotes, { rootDir: dir })
    const resumed = createTestSession(SessionId('sess-hist-4'), session.snapshotEvents())
    announce(second, resumed)
    say(second, resumed, 'after restart')
    await settle()

    const agent = fakeAgent('sess-hist-4')
    const list = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(second, 'history', { request: { type: 'items' } }, agent),
    )
    expect(list.items.map(item => item.text)).toEqual(['only once', 'after restart'])
  })

  it('resumes a restarted session from the store watermark', async () => {
    const { ctx, dir } = await setup()
    const session = newSession('sess-hist-resume')
    announce(ctx, session)
    say(ctx, session, 'before the boundary')
    compact(ctx, session, 77)
    await settle()

    // A restart reseeds from the store: the boundary item keeps its identity and
    // post-restart events continue the same sequence.
    const second = await resumeContext(dir)
    const resumed = createTestSession(SessionId('sess-hist-resume'), session.snapshotEvents())
    announce(second, resumed)
    say(second, resumed, 'after the boundary')
    await settle()

    const agent = fakeAgent('sess-hist-resume')
    const list = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(second, 'history', { request: { type: 'items' } }, agent),
    )
    expect(list.items.map(item => [item.item, item.text])).toEqual([
      ['i0', 'before the boundary'],
      ['i1', ''],
      // The restored seed carries a synthetic session/end-seed event, so the next
      // history event keeps its own log seq (i3) rather than filling an i2 slot.
      ['i3', 'after the boundary'],
    ])
    // The compaction boundary read resolves through the restarted plugin's log reader.
    const read = valueOf<{ text: string }>(
      await execute(second, 'history', { request: { type: 'item', item_id: 'i1' } }, agent),
    )
    expect(read.text).toBe('')
  })

  it('resolves item payloads across a backfill batch boundary', async () => {
    const { ctx } = await setup()
    const silent = new Context()
    const session = newSession('sess-batched-backfill')
    for (let index = 0; index < 499; index++) say(silent, session, `message ${index}`)
    compact(silent, session, 77)
    say(silent, session, 'after the boundary')
    announce(ctx, session)

    const agent = fakeAgent('sess-batched-backfill')
    const newest = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', recent_first: true, limit: 3 } }, agent),
    )
    expect(newest.items.map(item => item.item)).toEqual(['i500', 'i499', 'i498'])

    // The payload of the newest item is resolved from the log after a multi-batch backfill.
    const read = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i500' } }, agent),
    )
    expect(read.text).toBe('after the boundary')
  })

  it('stores item text within the configured cap and flags truncation', async () => {
    const { ctx } = await setup({ record: { maxItemChars: 10 } })
    const agent = fakeAgent('sess-hist-5')
    const session = newSession('sess-hist-5')
    announce(ctx, session)
    say(ctx, session, '0123456789ABCDEF')
    await settle()

    const read = valueOf<{ text: string; truncated?: boolean }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0' } }, agent),
    )
    expect(read.text).toBe('0123456789')
    expect(read.truncated).toBe(true)
  })

  it('preserves Unicode character limits and truncation flags when queuing history', async () => {
    const { ctx } = await setup({ record: { maxItemChars: 3 } })
    const agent = fakeAgent('sess-unicode-limit')
    const session = newSession('sess-unicode-limit')
    announce(ctx, session)
    say(ctx, session, 'A😀文')
    say(ctx, session, 'A😀文BCDE')
    await settle()

    const exact = valueOf<{ text: string; truncated?: boolean }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0' } }, agent),
    )
    const longer = valueOf<{ text: string; truncated?: boolean }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i1' } }, agent),
    )
    expect(exact.text).toBe('A😀文')
    expect(exact.truncated).not.toBe(true)
    expect(longer.text).toBe('A😀文')
    expect(longer.truncated).toBe(true)
  })

  it('keeps other sessions isolated and requires a session for reads', async () => {
    const { ctx } = await setup()
    const sessionA = newSession('sess-iso-a')
    announce(ctx, sessionA)
    say(ctx, sessionA, 'alpha only')
    const sessionB = newSession('sess-iso-b')
    announce(ctx, sessionB)
    say(ctx, sessionB, 'beta only')
    await settle()

    const listA = valueOf<{ items: Array<{ text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, fakeAgent('sess-iso-a')),
    )
    expect(listA.items.map(item => item.text)).toEqual(['alpha only'])

    const scopes = (await readdir((await setup()).dir)).filter(
      name =>
        name !== 'session-logs' &&
        !name.startsWith('continuity.db') &&
        !name.startsWith('bandit.') &&
        !name.startsWith('trajectories.') &&
        !name.startsWith('.'),
    )
    expect(scopes).toEqual([])
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items' } }))).toMatch(/require a session/)
  })

  it('caps list sizes and validates bounds', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-cap-1')
    const session = newSession('sess-cap-1')
    announce(ctx, session)
    for (let index = 0; index < 8; index += 1) say(ctx, session, `message ${index}`)
    await settle()

    const limited = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', limit: 3, recent_first: true } }, agent),
    )
    expect(limited.items).toHaveLength(3)

    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', limit: 0 } }, agent))).toMatch(
      /positive integer/,
    )
    const largeLimitResult = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', limit: 10 ** 9 } }, agent),
    )
    expect(largeLimitResult.items).toHaveLength(8)
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', query: '' } }, agent))).toMatch(/query/)
  })
})

describe('history search modes', () => {
  it('searches only indexed text and never tool-result payloads', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-search-modes')
    const session = newSession('sess-search-modes')
    announce(ctx, session)
    for (let i = 0; i < 12; i += 1) {
      say(ctx, session, `We discussed the migration strategy for the plan, note ${i}.`)
    }
    callTool(ctx, session, 'read', '{"path":"plan.md"}', 'c9')
    answerTool(ctx, session, 'c9', 'the migration plan is due Friday')
    await settle()

    // The tool-result payload is not indexed, so the literal scan cannot find it...
    const resultHit = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'migration plan' } }, agent),
    )
    expect(resultHit.items).toHaveLength(0)
    // ...but the item read resolves it from the session log.
    const read = valueOf<{ text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i13' } }, agent),
    )
    expect(read.text).toBe('the migration plan is due Friday')

    // Default order is the persisted ordinal, never a similarity score.
    const oldest = valueOf<{ items: Array<{ seq: number }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'migration strategy' } }, agent),
    )
    const seqs = oldest.items.map(match => match.seq)
    expect(seqs.length).toBe(12)
    expect(seqs).toEqual([...seqs].sort((a, b) => a - b))

    const newest = valueOf<{ items: Array<{ seq: number }> }>(
      await execute(
        ctx,
        'history',
        { request: { type: 'items', query: 'migration strategy', recent_first: true } },
        agent,
      ),
    )
    expect(newest.items.map(match => match.seq)).toEqual([...seqs].reverse())
  })

  it('searches messages and tool-call descriptions, not tool results or compaction prose', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-search-literal')
    const session = newSession('sess-search-literal')
    announce(ctx, session)
    say(ctx, session, 'prose marker only')
    callTool(ctx, session, 'read', '{"path":"needle.txt"}', 'c1')
    answerTool(ctx, session, 'c1', 'tool result marker')
    compact(ctx, session, 42, 'summary marker text')
    await settle()

    // User message (i0)
    expect(
      valueOf<{ items: Array<{ item: string }> }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'prose marker' } }, agent),
      ).items.map(m => m.item),
    ).toEqual(['i0'])

    // Tool-call description (i1)
    expect(
      valueOf<{ items: Array<{ item: string }> }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'needle.txt' } }, agent),
      ).items.map(m => m.item),
    ).toEqual(['i1'])

    // Tool-result payload (i2) and compaction checkpoint prose (i3) are read from the log, never indexed.
    expect(
      valueOf<{ items: unknown[] }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'tool result marker' } }, agent),
      ).items,
    ).toHaveLength(0)
    expect(
      valueOf<{ items: unknown[] }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'summary marker text' } }, agent),
      ).items,
    ).toHaveLength(0)

    const toolResult = valueOf<{ text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i2' } }, agent),
    )
    expect(toolResult.text).toBe('tool result marker')
    const checkpoint = valueOf<{ text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i3' } }, agent),
    )
    expect(checkpoint.text).toBe('summary marker text')
  })

  it('reads full item payloads from sessionPersistence.open when snapshot omits location (SQLite backend)', async () => {
    const dir = await tempRoot('dsh-continuity-sqlite-read-')
    const ctx = new Context()
    const sessions = new Map<string, Session>()
    let closedHandles = 0
    const sqliteLikePersistence = {
      async stat(id: unknown) {
        const session = sessions.get(String(id))
        return session ? { header: session.header, formatStatus: 'current', eventCount: session.seq } : undefined
      },
      async open(id: unknown, access: string) {
        expect(access).toBe('read')
        const session = sessions.get(String(id))
        if (!session) {
          const error = new Error(`session "${String(id)}" not found`)
          error.name = 'SessionPersistenceNotFoundError'
          throw error
        }
        return {
          async read(offset = 0, length = Number.MAX_SAFE_INTEGER) {
            const events = session.snapshotEvents()
            return { eventState: 'detached', events: events.slice(offset, offset + length) }
          },
          async close() {
            closedHandles++
          },
        }
      },
      async flush() {},
    }
    ctx.provide('sessionPersistence', sqliteLikePersistence as never)
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)
    await ctx.plugin(HistoryNotes, { rootDir: dir })

    const session = newSession('sess:colon:sqlite')
    sessions.set(String(session.id), session)
    ctx.emit('session/created', session)
    callTool(ctx, session, 'read', '{"path":"sqlite.txt"}', 'c-sqlite')
    answerTool(ctx, session, 'c-sqlite', 'payload from sqlite read handle')
    await settle()

    const agent = fakeAgent('sess:colon:sqlite')
    const item = valueOf<{ text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i1' } }, agent),
    )
    expect(item.text).toBe('payload from sqlite read handle')
    expect(closedHandles).toBe(1)
    await ctx.fiber.dispose()
  })

  it('drains queued history writes when session/flush is dispatched', async () => {
    const { ctx } = await setup()
    const session = newSession('sess-flush-event')
    announce(ctx, session)
    say(ctx, session, 'flushed via session/flush')
    await ctx.parallel('session/flush' as never, session)

    const agent = fakeAgent('sess-flush-event')
    const list = valueOf<{ items: Array<{ text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, agent),
    )
    expect(list.items.map(item => item.text)).toEqual(['flushed via session/flush'])
  })
})
