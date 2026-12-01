import { describe, expect, it } from 'vitest'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { HistoryRecorder, type HistoryStoreEngine } from '../../src/history/recorder.js'
import { newSession } from '../fixtures/fixtures.js'

function userEvent(session: Session, text: string) {
  return session.append(
    'user/message',
    createUserMessage({
      content: [{ type: 'text', text }],
      source: { kind: 'user' },
    }),
    { surfaceOp: 'append' },
  )
}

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

describe('HistoryRecorder persistence failure semantics', () => {
  it('does not advance durability or lose the batch when persistence fails', async () => {
    let shouldFail = true
    let persistCalls = 0
    const persistedBatches: unknown[][] = []
    const mockEngine = makeEngine((_scope, _maxChars, items) => {
      persistCalls++
      if (shouldFail) throw new Error('Simulated persistence failure')
      persistedBatches.push([...items])
    })

    const warnings: string[] = []
    const recorder = new HistoryRecorder(4000, msg => warnings.push(msg), mockEngine, 50)
    const session = newSession('sess-persist-fail')

    recorder.record(session, userEvent(session, 'first'))
    recorder.record(session, userEvent(session, 'second'))

    // Persistence fails: flush must reject, not report success.
    await expect(recorder.flush()).rejects.toThrow('Simulated persistence failure')
    expect(persistCalls).toBe(1)

    // Invariant: committedSeq must not advance past unpersisted data.
    const internals = recorder as unknown as { committedSeq: number; queue: readonly { seq: number }[] }
    expect(internals.committedSeq).toBe(-1)
    // Batch must not be lost and ordering preserved for retry.
    expect(internals.queue.length).toBe(2)
    expect(internals.queue[0]?.seq).toBe(0)
    expect(internals.queue[1]?.seq).toBe(1)

    // A second flush without recovery must still fail, not falsely succeed.
    await expect(recorder.flush()).rejects.toThrow('Simulated persistence failure')
    expect(persistCalls).toBe(2)
    expect(internals.committedSeq).toBe(-1)
    expect(internals.queue.length).toBe(2)

    // Recover and prove the retained batch is retried in order.
    shouldFail = false
    await expect(recorder.flush()).resolves.toBeUndefined()
    expect(persistCalls).toBe(3)
    expect(persistedBatches.length).toBe(1)
    expect(persistedBatches[0]?.length).toBe(2)
    expect(internals.committedSeq).toBe(1)
    expect(internals.queue.length).toBe(0)
    // Exactly one warning per failed drain (no duplicate persistence/drain logging).
    expect(warnings).toHaveLength(2)
    expect(warnings.every(w => w.includes('history recording failed'))).toBe(true)
  })

  it('preserves ordering when new events arrive after a failure', async () => {
    let shouldFail = true
    const seen: string[] = []
    const mockEngine = makeEngine((_scope, _maxChars, items) => {
      if (shouldFail) throw new Error('boom')
      for (const item of items) seen.push(item.content)
    })

    const recorder = new HistoryRecorder(4000, () => {}, mockEngine, 50)
    const session = newSession('sess-persist-order')

    recorder.record(session, userEvent(session, 'a'))
    await expect(recorder.flush()).rejects.toThrow('boom')

    // Enqueue after the failure; retry must persist [a, b] in order.
    recorder.record(session, userEvent(session, 'b'))
    shouldFail = false
    await expect(recorder.flush()).resolves.toBeUndefined()
    expect(seen).toEqual(['a', 'b'])
  })

  it('rejects concurrent flush callers once per failed drain and keeps retainedError until a batch succeeds', async () => {
    let shouldFail = true
    let failCalls = 0
    const warnings: string[] = []
    const engine = makeEngine(async () => {
      await Promise.resolve()
      if (shouldFail) {
        failCalls++
        throw new Error('disk full')
      }
    })
    const recorder = new HistoryRecorder(4000, msg => warnings.push(msg), engine, 50)
    const session = newSession('sess-concurrent-fail')
    recorder.record(session, userEvent(session, 'pending'))

    const [first, second] = await Promise.allSettled([recorder.flush(), recorder.flush()])
    expect(first.status).toBe('rejected')
    expect(second.status).toBe('rejected')
    expect(failCalls).toBe(1)
    expect(warnings).toHaveLength(1)

    const internals = recorder as unknown as { retainedError: Error | null }
    expect(internals.retainedError?.message).toBe('disk full')

    shouldFail = false
    await expect(recorder.flush()).resolves.toBeUndefined()
    expect(internals.retainedError).toBeNull()
  })

  it('resolves flushThrough for already-committed seq even when a later batch fails', async () => {
    const engine = makeEngine(scope => {
      if (scope === 'sess-scope-b') throw new Error('scope-b write failed')
    })
    const recorder = new HistoryRecorder(4000, () => {}, engine, 50)
    const sessionA = newSession('sess-scope-a')
    const sessionB = newSession('sess-scope-b')

    recorder.record(sessionA, userEvent(sessionA, 'ok'))
    recorder.record(sessionB, userEvent(sessionB, 'fail'))

    const [aResult, bResult] = await Promise.allSettled([recorder.flushThrough(0), recorder.flush()])
    expect(aResult.status).toBe('fulfilled')
    expect(bResult.status).toBe('rejected')
    await expect(recorder.flushThrough(0)).resolves.toBeUndefined()
  })
})
