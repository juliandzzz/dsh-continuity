/**
 * Normalize one DSH session event into the identity, metadata, and searchable
 * text History keeps in its index.
 *
 * The index stores only what the model may search: informative user messages,
 * assistant replies, and a compact description of tool calls (their human
 * description or the file paths they touch). Tool results, tool arguments, and
 * compaction prose keep their item identity but are read back from the session
 * log on demand.
 *
 * "User message" is not one thing. The host appends a `user/message` for what a
 * person wrote and for every context block it injects around that person's turn
 * (time stamps, the skill catalog, the checkpoint it just built). Only the
 * sources that carry information belong in an index of conversation: an
 * injected per-turn block would bury a real message under boilerplate and would
 * be searchable noise.
 *
 * @module dsh-continuity/history-event
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import type { LoggedSessionEvent } from './log-reader.js'

/**
 * The only `user/message` sources that carry information worth indexing.
 *
 * A source outside this set is context the host or a plugin forms for the
 * model, not conversation: it keeps no index row at all, so it is neither
 * listed nor searchable. The list is an allowlist on purpose: a new injected
 * kind stays out until someone decides it belongs in.
 *
 * `user-approval` and `user-question-reply` are in because they are the human's
 * answer; `skill-invocation` and `session-reference` because they carry supplied
 * content; `compact-checkpoint` because it is the only readable record of an
 * earlier window — the HISTORY INDEX addresses past checkpoints as `i<seq>`.
 */
export const INDEXED_USER_SOURCES: ReadonlySet<string> = new Set([
  'user',
  'goal',
  'tool-goal',
  'team-message',
  'agent-message',
  'user-approval',
  'user-question-reply',
  'subagent-settled',
  'webhook',
  'timeline-priority',
  'schedule',
  'skill-invocation',
  'session-reference',
  'compact-checkpoint',
])

/** The session event types History gives an item row. */
export type HistoryItemType = 'user/message' | 'assistant/message' | 'tool/call' | 'tool/result' | 'compaction/summary'

/** One event flattened for recording, indexing, and payload reads. */
export interface HistoryEvent {
  readonly seq: number
  readonly time: number
  readonly type: HistoryItemType
  /** Full human-readable text; tool calls keep their whole argument payload. */
  readonly text: string
  /** The subset that enters the search index (may be empty). */
  readonly indexedText: string
  readonly tool_name?: string | undefined
  readonly call_id?: string | undefined
  readonly error?: string | undefined
  readonly source?: string | undefined
}

/** Whether one `user/message` source is conversation rather than injected context. */
export function isIndexedUserSource(source: string | undefined): boolean {
  // A message that carries no source is the plain user turn the host has always
  // written that way; it is information, not injection.
  return source === undefined || INDEXED_USER_SOURCES.has(source)
}

/**
 * Slice a Unicode code-point window `[offset, offset + limit)`.
 * `truncated` reports that text remains past the returned slice.
 */
export function sliceCodePoints(text: string, offset = 0, limit?: number): { text: string; truncated: boolean } {
  const startUnit = advanceCodePoints(text, Math.max(0, offset))
  if (limit === undefined) {
    return { text: startUnit === 0 ? text : text.slice(startUnit), truncated: false }
  }
  const endUnit = advanceCodePoints(text, Math.max(0, limit), startUnit)
  if (endUnit >= text.length) {
    return { text: startUnit === 0 ? text : text.slice(startUnit), truncated: false }
  }
  return { text: text.slice(startUnit, endUnit), truncated: true }
}

/** Interpret one DSH event; events outside the History vocabulary or with malformed payloads are ignored. */
export function historyEventOf(event: SessionEvent | LoggedSessionEvent): HistoryEvent | undefined {
  const seq = Number(event.seq)
  const time = Number(event.time)
  if (!Number.isSafeInteger(seq) || !Number.isFinite(time)) return undefined

  const data = asRecord(event.data)
  if (!data) return undefined

  if (event.type === 'compaction/summary') {
    // Canonical DSH summaries store ContentBlock[] in `summary`; older logs used `handoff` or `orientation`.
    const text = Array.isArray(data['summary'])
      ? textOfBlocks(data['summary'])
      : typeof data['handoff'] === 'string'
        ? data['handoff']
        : Array.isArray(data['orientation'])
          ? textOfBlocks(data['orientation'])
          : ''
    return { seq, time, type: 'compaction/summary', text, indexedText: text }
  }
  if (event.type === 'user/message') {
    const sourceRecord = asRecord(data['source'])
    const source = typeof sourceRecord?.['kind'] === 'string' ? sourceRecord['kind'] : undefined
    // Injected context keeps its place in the log but not an index row: the
    // model reads the log by address, and an index of conversation should not
    // answer a search for the user's own words with a time stamp or a catalog.
    if (!isIndexedUserSource(source)) return undefined
    const text = textOfBlocks(data['content'])
    return {
      seq,
      time,
      type: 'user/message',
      text,
      indexedText: text,
      ...(source !== undefined ? { source } : {}),
    }
  }
  if (event.type === 'assistant/message') {
    const message = asRecord(data['message'])
    if (!message) return undefined
    const text = textOfBlocks(message['content'])
    return { seq, time, type: 'assistant/message', text, indexedText: text }
  }
  if (event.type === 'tool/call') {
    const name = data['name']
    const args = data['arguments']
    const callId = data['callId']
    if (typeof name !== 'string' || typeof args !== 'string' || typeof callId !== 'string') {
      return undefined
    }
    return {
      seq,
      time,
      type: 'tool/call',
      text: `${name}(${args})`,
      indexedText: toolCallIndexText(name, args),
      tool_name: name,
      call_id: callId,
    }
  }
  if (event.type === 'tool/result') {
    const message = asRecord(data['message'])
    if (!message) return undefined
    const callId = message['toolCallId']
    if (typeof callId !== 'string') return undefined
    const errorRecord = asRecord(data['error'])
    const errorName = typeof errorRecord?.['name'] === 'string' ? errorRecord['name'] : undefined
    const error = errorName ?? (message['isError'] === true ? 'error' : undefined)
    return {
      seq,
      time,
      type: 'tool/result',
      text: textOfBlocks(message['content']),
      indexedText: '',
      call_id: callId,
      ...(error !== undefined ? { error } : {}),
    }
  }
  return undefined
}

/** Advance by `codePoints` Unicode scalar values starting from UTF-16 code unit `fromUnit`. */
function advanceCodePoints(text: string, codePoints: number, fromUnit = 0): number {
  let unit = fromUnit
  let count = 0
  while (unit < text.length && count < codePoints) {
    const codePoint = text.codePointAt(unit)
    unit += codePoint !== undefined && codePoint > 0xffff ? 2 : 1
    count++
  }
  return unit
}

/** Tool-call argument keys worth indexing: what the call is for, not its payload. */
const INDEXED_TOOL_ARGUMENT_KEYS = ['description', 'file_path', 'path'] as const

function toolCallIndexText(name: string, encodedArguments: string): string {
  let parsed: unknown
  try {
    parsed = JSON.parse(encodedArguments)
  } catch {
    return name
  }
  const args = asRecord(parsed)
  if (!args) return name
  const parts: string[] = []
  for (const key of INDEXED_TOOL_ARGUMENT_KEYS) {
    const value = args[key]
    if (typeof value === 'string' && value.length > 0) parts.push(`${key}=${value}`)
  }
  for (const value of stringArray(args['paths'])) parts.push(`path=${value}`)
  return parts.length === 0 ? name : `${name}(${parts.join(', ')})`
}

function textOfBlocks(content: unknown): string {
  if (!Array.isArray(content)) return ''
  let text = ''
  for (const block of content) {
    const record = asRecord(block)
    if (record?.['type'] === 'text' && typeof record['text'] === 'string') text += record['text']
  }
  return text
}

function stringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.filter((entry): entry is string => typeof entry === 'string' && entry.length > 0)
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : undefined
}
