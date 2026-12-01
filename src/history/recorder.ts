/**
 * History recorder: direct event normalizer and SQLite caller.
 *
 * Recording indexes searchable text only (user messages, assistant replies, and
 * compact tool-call descriptions). Item payloads are read back from the DSH V4
 * session log through {@link SessionLogReader}; SQLite keeps identity,
 * metadata, the searchable text, and the log-frame locators.
 *
 * @module dsh-continuity/recorder
 */

import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import type {} from '../dsh-events.js'
import { historyEventOf, sliceCodePoints } from './history-event.js'
import type { SessionLogReader } from './log-reader.js'
import type { NativeHistoryEngine, NativeHistoryItem, NativeHistoryRecordEvent } from '../native-engine.js'
import { scopeOfSessionId } from '../scope.js'

export const HISTORY_ROLES = ['user', 'assistant', 'tool', 'system'] as const
export type HistoryRole = (typeof HISTORY_ROLES)[number]

export type HistoryStoreEngine = Pick<
  NativeHistoryEngine,
  | 'recordHistoryItems'
  | 'listHistoryItems'
  | 'getHistoryItem'
  | 'searchHistory'
  | 'renderHistoryItems'
  | 'renderHistoryReadItem'
>

export interface HistoryItem {
  readonly item: string
  readonly seq: number
  readonly time: number
  readonly type: string
  readonly text: string
  readonly role?: HistoryRole | undefined
  readonly tool_name?: string | undefined
  readonly call_id?: string | undefined
  readonly truncated?: boolean | undefined
  readonly error?: string | undefined
  readonly source?: string | undefined
  readonly result_item?: string | undefined
  readonly score?: number | undefined
}

export interface HistoryFilter {
  readonly role?: string | undefined
  readonly tool_name?: string | undefined
  readonly limit?: number | undefined
  readonly recent_first?: boolean | undefined
}

export class HistoryRecorder {
  private readonly queue: QueuedHistoryWork[] = []
  private nextSeq = 0
  private committedSeq = -1
  private retainedError: Error | null = null
  private drainPromise: Promise<void> | null = null
  private drainScheduled = false
  private waiters: DrainWaiter[] = []

  constructor(
    private readonly maxItemChars: number,
    private readonly warn: (message: string) => void,
    readonly nativeEngine: HistoryStoreEngine,
    private readonly defaultListItems: number,
    private readonly log?: SessionLogReader,
  ) {}

  record(session: Session, event: SessionEvent): void {
    const item = this.eventInput(event)
    if (!item) return
    this.enqueue(scopeOfSessionId(session.id), item)
  }

  backfill(session: Session): void {
    if (session.seq === 0) return
    this.queue.push({
      kind: 'backfill',
      scope: scopeOfSessionId(session.id),
      events: session.snapshotEvents(),
      seq: this.nextSeq++,
      offset: 0,
    })
    this.scheduleDrain()
  }

  /**
   * Explicit consistency barrier: ensure all queued history events up to
   * `targetSeq` (defaults to latest enqueued item) are persisted before proceeding.
   */
  async flushThrough(targetSeq: number = this.nextSeq - 1): Promise<void> {
    const target = Math.min(targetSeq, this.nextSeq - 1)
    if (this.committedSeq >= target) return

    void this.startDrain()

    if (this.committedSeq < target && (this.queue.length > 0 || this.drainPromise)) {
      await new Promise<void>((resolve, reject) => {
        this.waiters.push({ targetSeq: target, resolve, reject })
      })
    }

    if (this.committedSeq < target && this.retainedError) {
      throw this.retainedError
    }
  }

  /** Flush all currently queued history events to SQLite. */
  async flush(): Promise<void> {
    return this.flushThrough(this.nextSeq - 1)
  }

  async listItems(scope: string, filter: HistoryFilter = {}): Promise<HistoryItem[]> {
    await this.flush()
    const rows = this.nativeEngine.listHistoryItems(
      scope,
      filter.role ?? null,
      filter.tool_name ?? null,
      filter.limit ?? this.defaultListItems,
      filter.recent_first === true,
    )
    return rows.map(nativeToItem)
  }

  /**
   * Read one item: identity and metadata come from the index, the payload from
   * the session log. The configured `maxItemChars` cap and the caller's
   * character window apply exactly as they did when payloads were stored.
   */
  async readItem(
    scope: string,
    itemId: string,
    offsetChars?: number,
    limitChars?: number,
  ): Promise<HistoryItem | undefined> {
    await this.flush()
    if (!/^i\d+$/.test(itemId))
      throw new Error(
        `invalid item_id: ${JSON.stringify(itemId)} (expected "i<seq>", as shown in the trailing [id: …] marker)`,
      )
    const row = this.nativeEngine.getHistoryItem(scope, itemId)
    if (!row) return undefined
    const payload = await this.readPayload(scope, row)
    const slice = sliceCodePoints(payload.text, offsetChars, limitChars)
    return {
      ...nativeToItem(row),
      text: slice.text,
      ...(payload.truncated || slice.truncated ? { truncated: true } : {}),
    }
  }

  async search(scope: string, query: string, filter: HistoryFilter = {}): Promise<HistoryItem[]> {
    await this.flush()
    if (query.length === 0) throw new Error('query is empty')
    const hits = this.nativeEngine.searchHistory(
      scope,
      query,
      filter.role ?? null,
      filter.tool_name ?? null,
      filter.limit ?? this.defaultListItems,
      filter.recent_first === true,
    )
    return hits.map(row => {
      const item = nativeToItem(row)
      return typeof row.score === 'number' ? { ...item, score: row.score } : item
    })
  }

  private enqueue(scope: string, item: NativeHistoryRecordEvent): number {
    const seq = this.nextSeq++
    this.queue.push({ kind: 'record', scope, item, seq })
    this.scheduleDrain()
    return seq
  }

  private scheduleDrain(): void {
    if (this.drainScheduled || this.drainPromise) return
    this.drainScheduled = true
    setImmediate(() => {
      this.drainScheduled = false
      void this.startDrain()
    })
  }

  private startDrain(): Promise<void> {
    if (this.drainPromise) return this.drainPromise
    let drainFailed = false
    this.drainPromise = this.runDrainLoop()
      .catch(err => {
        drainFailed = true
        const error = err instanceof Error ? err : new Error(String(err))
        this.retainedError = error
        this.warn(`dsh-continuity: history recording failed: ${error.message}`)
        this.notifyWaiters(error)
      })
      .finally(() => {
        this.drainPromise = null
        if (!drainFailed && this.queue.length > 0) {
          this.scheduleDrain()
        }
      })
    return this.drainPromise
  }

  private async runDrainLoop(): Promise<void> {
    while (this.queue.length > 0) {
      const first = this.queue[0]
      if (!first) break
      if (first.kind === 'backfill') {
        await this.drainBackfill(first)
        continue
      }
      const firstScope = first.scope
      const items: NativeHistoryRecordEvent[] = [first.item]
      let targetSeq = first.seq
      while (items.length < MAX_BATCH_SIZE) {
        const next = this.queue[items.length]
        if (next?.kind !== 'record' || next.scope !== firstScope) break
        items.push(next.item)
        targetSeq = next.seq
      }

      await this.persistBatch(firstScope, items, targetSeq)
      // Remove only after successful persistence so a failure retains the
      // batch at the head for a later retry and preserves ordering.
      this.queue.splice(0, items.length)
      this.notifyWaiters()
    }
    this.notifyWaiters()
  }

  private async drainBackfill(work: QueuedHistoryBackfill): Promise<void> {
    const end = Math.min(work.offset + MAX_BATCH_SIZE, work.events.length)
    const items: NativeHistoryRecordEvent[] = []
    for (let index = work.offset; index < end; index++) {
      const event = work.events[index]
      if (!event) continue
      const item = this.eventInput(event)
      if (item) items.push(item)
    }
    const finished = end === work.events.length
    if (items.length > 0) {
      await this.persistBatch(work.scope, items, finished ? work.seq : undefined)
    } else if (finished) {
      this.committedSeq = work.seq
    }
    work.offset = end
    if (finished) this.queue.shift()
    this.notifyWaiters()
  }

  private async persistBatch(scope: string, items: NativeHistoryRecordEvent[], targetSeq?: number): Promise<void> {
    await this.nativeEngine.recordHistoryItems(scope, this.maxItemChars, items)
    if (targetSeq !== undefined) this.committedSeq = targetSeq
    this.retainedError = null
  }

  private notifyWaiters(drainError?: Error): void {
    if (this.waiters.length === 0) return
    const remaining: DrainWaiter[] = []
    for (const waiter of this.waiters) {
      if (this.committedSeq >= waiter.targetSeq) {
        waiter.resolve()
      } else if (drainError) {
        waiter.reject(drainError)
      } else {
        remaining.push(waiter)
      }
    }
    this.waiters = remaining
  }

  /** Interpret DSH event payloads into the index-shape item native storage accepts. */
  private eventInput(event: SessionEvent): NativeHistoryRecordEvent | undefined {
    const normalized = historyEventOf(event)
    if (!normalized) return undefined
    // Keep one extra code point so the native writer can mark truncation,
    // while bounding what the recorder queue retains in memory.
    const bounded = sliceCodePoints(normalized.indexedText, 0, this.maxItemChars + 1)
    const content = bounded.truncated ? Buffer.from(bounded.text, 'utf8').toString('utf8') : bounded.text
    return {
      seq: normalized.seq,
      createdAt: normalized.time,
      itemType: normalized.type,
      content,
      ...(normalized.tool_name === undefined ? {} : { toolName: normalized.tool_name }),
      ...(normalized.call_id === undefined ? {} : { callId: normalized.call_id }),
      ...(normalized.error === undefined ? {} : { error: normalized.error }),
      ...(normalized.source === undefined ? {} : { source: normalized.source }),
    }
  }

  private async readPayload(scope: string, row: NativeHistoryItem): Promise<{ text: string; truncated: boolean }> {
    if (!this.log) {
      throw new Error(`history item ${row.item_id} content is unavailable: this recorder has no session log reader`)
    }
    const event = await this.log.readEvent(scope, row.seq)
    if (!event) {
      throw new Error(`history item ${row.item_id} content is unavailable: the session log has no event ${row.seq}`)
    }
    const normalized = historyEventOf(event)
    if (!normalized) {
      throw new Error(`history item ${row.item_id} content is unavailable: event ${row.seq} is not a history event`)
    }
    return sliceCodePoints(normalized.text, 0, this.maxItemChars)
  }
}

const MAX_BATCH_SIZE = 500

interface QueuedHistoryRecord {
  readonly kind: 'record'
  readonly scope: string
  readonly item: NativeHistoryRecordEvent
  readonly seq: number
}

interface QueuedHistoryBackfill {
  readonly kind: 'backfill'
  readonly scope: string
  readonly events: readonly SessionEvent[]
  readonly seq: number
  offset: number
}

type QueuedHistoryWork = QueuedHistoryRecord | QueuedHistoryBackfill

/** One `flushThrough` caller parked until `targetSeq` commits or the drain fails. */
interface DrainWaiter {
  readonly targetSeq: number
  readonly resolve: () => void
  readonly reject: (err: Error) => void
}

function nativeToItem(row: NativeHistoryItem): HistoryItem {
  const role = toHistoryRole(row.role)
  return {
    item: row.item_id,
    seq: row.seq,
    time: row.created_at,
    type: row.item_type,
    ...(role !== undefined ? { role } : {}),
    ...(row.tool_name != null ? { tool_name: row.tool_name } : {}),
    ...(row.call_id != null ? { call_id: row.call_id } : {}),
    ...(row.truncated === true ? { truncated: true } : {}),
    ...(row.error != null ? { error: row.error } : {}),
    ...(row.source != null ? { source: row.source } : {}),
    ...(row.result_item != null ? { result_item: row.result_item } : {}),
    text: row.content,
  }
}

function toHistoryRole(role: string): HistoryRole | undefined {
  switch (role) {
    case 'user':
    case 'assistant':
    case 'tool':
    case 'system':
      return role
    default:
      return undefined
  }
}
