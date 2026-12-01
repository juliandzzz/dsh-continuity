import { describe, expect, it, vi } from 'vitest'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { HistoryRecorder, type HistoryStoreEngine } from '../../src/history/recorder.js'
import type { NativeHistoryRecordEvent } from '../../src/native-engine.js'
import {
  setup,
  fakeAgent,
  execute,
  valueOf,
  newSession,
  announce,
  say,
  callTool,
  answerTool,
  compact,
} from '../fixtures/fixtures.js'

function makeEngine(recordHistoryItems: HistoryStoreEngine['recordHistoryItems']): HistoryStoreEngine {
  return {
    recordHistoryItems,
    listHistoryItems: () => [],
    getHistoryItem: () => null,
    searchHistory: () => [],
    renderHistoryItems: () => '',
    renderHistoryReadItem: () => '',
  }
}

describe('HistoryRecorder queue and consistency barriers', () => {
  it('bounds queued text by Unicode characters while preserving a truncation sentinel', async () => {
    const recordHistoryItems = vi.fn()
    const recorder = new HistoryRecorder(3, () => {}, makeEngine(recordHistoryItems), 50)
    const session = newSession('bounded-record')
    const event = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'A😀文BCDE' }],
        source: { kind: 'user' },
      }),
      { surfaceOp: 'append' },
    )

    recorder.record(session, event)
    await recorder.flush()
    expect(recordHistoryItems).toHaveBeenCalledWith('bounded-record', 3, [
      expect.objectContaining({ content: 'A😀文B' }),
    ])
  })

  it('skips reading history for an empty session and backfills once it has events', async () => {
    const recordHistoryItems = vi.fn()
    const recorder = new HistoryRecorder(4000, () => {}, makeEngine(recordHistoryItems), 50)
    const session = newSession('empty-backfill')
    const snapshot = vi.spyOn(session, 'snapshotEvents')

    recorder.backfill(session)
    expect(snapshot).not.toHaveBeenCalled()

    session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'Restored work' }],
        source: { kind: 'user' },
      }),
      { surfaceOp: 'append' },
    )
    recorder.backfill(session)
    await recorder.flush()
    expect(snapshot).toHaveBeenCalledOnce()
    expect(recordHistoryItems).toHaveBeenCalledWith('empty-backfill', 4000, [
      expect.objectContaining({ itemType: 'user/message', content: 'Restored work' }),
    ])
  })

  it('backfills in bounded batches before recording newer events', async () => {
    const batches: NativeHistoryRecordEvent[][] = []
    const recorder = new HistoryRecorder(
      20,
      () => {},
      makeEngine((_scope, _maxChars, items) => {
        batches.push([...items])
      }),
      50,
    )
    const session = newSession('batched-backfill')
    for (let index = 0; index < 1_200; index++) {
      session.append(
        'user/message',
        createUserMessage({
          content: [{ type: 'text', text: `old-${index}` }],
          source: { kind: 'user' },
        }),
        { surfaceOp: 'append' },
      )
    }
    recorder.backfill(session)
    const latest = session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'new' }],
        source: { kind: 'user' },
      }),
      { surfaceOp: 'append' },
    )
    recorder.record(session, latest)
    expect((recorder as unknown as { queue: unknown[] }).queue).toHaveLength(2)

    await recorder.flush()
    expect(batches.map(batch => batch.length)).toEqual([500, 500, 200, 1])
    expect(batches.flat().map(item => item.seq)).toEqual(Array.from({ length: 1_201 }, (_, index) => index))
    expect(batches.at(-1)?.[0]?.content).toBe('new')
  })

  it('retries a failed backfill batch without losing its position', async () => {
    const batches: NativeHistoryRecordEvent[][] = []
    let fail = true
    const recorder = new HistoryRecorder(
      20,
      () => {},
      makeEngine((_scope, _maxChars, items) => {
        if (items[0]?.seq === 500 && fail) {
          fail = false
          throw new Error('backfill failed')
        }
        batches.push([...items])
      }),
      50,
    )
    const session = newSession('retry-backfill')
    for (let index = 0; index < 510; index++) {
      session.append(
        'user/message',
        createUserMessage({
          content: [{ type: 'text', text: `old-${index}` }],
          source: { kind: 'user' },
        }),
        { surfaceOp: 'append' },
      )
    }
    recorder.backfill(session)

    await expect(recorder.flush()).rejects.toThrow('backfill failed')
    await recorder.flush()
    expect(batches.map(batch => batch.length)).toEqual([500, 10])
    expect(batches.flat().map(item => item.seq)).toEqual(Array.from({ length: 510 }, (_, index) => index))
  })

  it('records events without blocking and flushes cleanly at consistency barrier', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-queue-1')
    const session = newSession('sess-queue-1')
    announce(ctx, session)

    // Enqueue multiple events in rapid succession
    say(ctx, session, 'Message one')
    callTool(ctx, session, 'bash', '{"cmd":"ls"}', 'c1')
    answerTool(ctx, session, 'c1', 'file1.txt\nfile2.txt')
    say(ctx, session, 'Message two')

    // Immediately call a history tool with NO settle() sleep!
    // The consistency barrier inside listItems / readItem guarantees freshness.
    const listResult = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', recent_first: true } }, agent),
    )

    expect(listResult.items.map(item => item.item)).toEqual(['i3', 'i2', 'i1', 'i0'])
    expect(listResult.items.map(item => item.text)).toEqual([
      'Message two',
      '', // tool results keep identity only; their payload is read on demand
      'bash', // the tool-call description is indexed, not its arguments
      'Message one',
    ])

    // The tool result payload comes back from the session log on demand.
    const toolResult = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i2' } }, agent),
    )
    expect(toolResult.text).toBe('file1.txt\nfile2.txt')

    // Search barrier test immediately without sleep: only indexed text is searchable.
    const resultSearch = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'file1.txt' } }, agent),
    )
    expect(resultSearch.items).toHaveLength(0)
    const proseSearch = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'Message' } }, agent),
    )
    expect(proseSearch.items.map(item => item.item)).toEqual(['i0', 'i3'])
  })

  it('batches naturally and retains ordering across compaction boundaries', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-queue-compact')
    const session = newSession('sess-queue-compact')
    announce(ctx, session)

    say(ctx, session, 'pre-compact user')
    callTool(ctx, session, 'read', '{"path":"a.txt"}', 'c1')
    answerTool(ctx, session, 'c1', 'content a')
    compact(ctx, session, 500)
    say(ctx, session, 'post-compact user')

    const list = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, agent),
    )
    expect(list.items.map(item => item.item)).toEqual(['i0', 'i1', 'i2', 'i3', 'i4'])
    expect(list.items.map(item => item.text)).toEqual([
      'pre-compact user',
      'read(path=a.txt)',
      '',
      '', // a compaction boundary keeps item identity, never searchable text
      'post-compact user',
    ])

    // The boundary keeps its identity and role but contributes no searchable text.
    const boundaries = valueOf<{ items: Array<{ item: string; type: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', role: 'system' } }, agent),
    )
    expect(boundaries.items.map(item => [item.item, item.type])).toEqual([['i3', 'compaction/summary']])
  })

  it('retains background persistence error and surfaces it at barrier', async () => {
    let callCount = 0
    const mockEngine = makeEngine(() => {
      callCount++
      throw new Error('Simulated SQLite disk I/O error')
    })

    const warnings: string[] = []
    const recorder = new HistoryRecorder(4000, msg => warnings.push(msg), mockEngine, 50)

    const session = newSession('sess-err')
    const message = createUserMessage({
      content: [{ type: 'text', text: 'Hello' }],
      source: { kind: 'user' },
    })
    const event = session.append('user/message', message, { surfaceOp: 'append' })
    // record() returns synchronously and does not throw
    expect(() => {
      recorder.record(session, event)
    }).not.toThrow()

    // Calling flush() must surface the retained error
    await expect(recorder.flush()).rejects.toThrow('Simulated SQLite disk I/O error')
    expect(warnings.some(w => w.includes('history recording failed'))).toBe(true)

    // The failed batch is retained (not falsely committed or lost), so a
    // retry without recovery must fail again rather than falsely succeed.
    await expect(recorder.flush()).rejects.toThrow('Simulated SQLite disk I/O error')
    expect(callCount).toBe(2)
    // Private bookkeeping: the failed batch must be retained for retry, not committed.
    const internals = recorder as unknown as { committedSeq: number; queue: readonly unknown[] }
    expect(internals.committedSeq).toBe(-1)
    expect(internals.queue.length).toBe(1)
  })

  it('flushes queued events on session disposal barrier', async () => {
    const { ctx } = await setup()
    const session = newSession('sess-dispose')
    announce(ctx, session)

    say(ctx, session, 'final event before close')

    // Dispose session
    ctx.emit('session/disposed', session)

    // Wait a brief tick for async disposal listeners to settle
    await new Promise(resolve => setTimeout(resolve, 30))

    const agent = fakeAgent('sess-dispose')
    const listResult = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, agent),
    )
    expect(listResult.items.length).toBe(1)
    expect(listResult.items[0]?.text).toBe('final event before close')
  })
})
