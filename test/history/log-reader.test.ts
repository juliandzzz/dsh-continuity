import { appendFileSync, mkdtempSync, rmSync, statSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { constants, zstdCompressSync } from 'node:zlib'
import { afterEach, describe, expect, it } from 'vitest'
import {
  SessionLogReader,
  decodeZstdFrameEvents,
  scanZstdFrames,
  type SessionLogAccess,
} from '../../src/history/log-reader.js'
import type { NativeHistoryFrame } from '../../src/native-engine.js'

interface FakeLogState {
  path: string
  scanned: number
  frames: NativeHistoryFrame[]
}

interface FakeNative {
  readonly engine: SessionLogAccess['native']
  readonly calls: Array<{ reset: boolean; frames: NativeHistoryFrame[] }>
}

/** In-memory stand-in for the native frame-locator table. */
function fakeNative(): FakeNative {
  const logs = new Map<string, FakeLogState>()
  const calls: Array<{ reset: boolean; frames: NativeHistoryFrame[] }> = []
  const engine: SessionLogAccess['native'] = {
    historyLogState(scope: string) {
      const state = logs.get(scope)
      return state ? { path: state.path, scanned_bytes: state.scanned } : null
    },
    historyFrameRange(scope: string, seq: number) {
      const state = logs.get(scope)
      if (!state) return null
      let best: NativeHistoryFrame | undefined
      for (const frame of state.frames) {
        if (frame.firstSeq <= seq && (best === undefined || frame.firstSeq > best.firstSeq)) best = frame
      }
      if (best === undefined || seq > best.lastSeq) return null
      return { byte_start: best.byteStart, byte_end: best.byteEnd }
    },
    recordHistoryFrames(
      scope: string,
      path: string,
      scannedBytes: number,
      frames: readonly NativeHistoryFrame[],
      reset: boolean,
    ) {
      const existing = reset ? undefined : logs.get(scope)
      const state: FakeLogState = existing ?? { path, scanned: scannedBytes, frames: [] }
      state.path = path
      state.scanned = scannedBytes
      state.frames.push(...frames)
      logs.set(scope, state)
      calls.push({ reset, frames: [...frames] })
    },
  }
  return { engine, calls }
}

function compressFrame(text: string): Buffer {
  return zstdCompressSync(Buffer.from(text, 'utf8'), {
    params: { [constants.ZSTD_c_checksumFlag]: 1 },
  })
}

function eventLine(type: string, seq: number, text: string): string {
  return JSON.stringify({ type, seq, time: 1000 + seq, data: { text } })
}

function headerLine(): string {
  return JSON.stringify({
    type: 'session',
    version: 4,
    id: 'session-log-test',
    createdAt: 0,
    isSeeded: false,
    delegationDepth: 0,
  })
}

function writeLog(path: string, batch: readonly string[]): void {
  writeFileSync(
    path,
    Buffer.concat([compressFrame(headerLine() + '\n'), compressFrame(batch.map(line => line + '\n').join(''))]),
  )
}

function appendLog(path: string, batch: readonly string[]): void {
  appendFileSync(path, compressFrame(batch.map(line => line + '\n').join('')))
}

const dirs: string[] = []

function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-log-reader-'))
  dirs.push(dir)
  return dir
}

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true })
})

function access(engine: SessionLogAccess['native'], path: string, flush?: () => Promise<void>): SessionLogAccess {
  return { native: engine, resolveLocation: async () => ({ path }), ...(flush ? { flush } : {}) }
}

describe('zstd frame scanning', () => {
  it('locates complete frames and reports a torn EOF tail', () => {
    const frameA = compressFrame('a\n')
    const frameB = compressFrame('b\n')
    const complete = Buffer.concat([frameA, frameB])
    const scan = scanZstdFrames(complete)
    expect(scan.frames).toHaveLength(2)
    expect(scan.frames[0]).toEqual({ start: 0, end: frameA.length })
    expect(scan.frames[1]).toEqual({ start: frameA.length, end: complete.length })
    expect(scan.tornStart).toBeUndefined()

    const torn = scanZstdFrames(Buffer.concat([complete, frameB.subarray(0, frameB.length - 4)]))
    expect(torn.frames).toHaveLength(2)
    expect(torn.tornStart).toBe(complete.length)
  })

  it('rejects an invalid frame magic', () => {
    expect(() => scanZstdFrames(Buffer.from('not a zstd frame'))).toThrow(/invalid frame magic/)
  })
})

describe('session log random access', () => {
  it('reads any logged event by sequence through the frame locator', async () => {
    const dir = tempDir()
    const path = join(dir, 'session.v4.jsonl.zstd')
    writeLog(path, [eventLine('user/message', 0, 'zero'), eventLine('assistant/message', 1, 'one')])
    appendLog(path, [eventLine('tool/call', 2, 'two')])
    const native = fakeNative()
    const reader = new SessionLogReader(access(native.engine, path))

    const first = await reader.readEvent('session-log-test', 0)
    expect(first).toMatchObject({ type: 'user/message', seq: 0, data: { text: 'zero' } })
    const third = await reader.readEvent('session-log-test', 2)
    expect(third).toMatchObject({ type: 'tool/call', seq: 2, data: { text: 'two' } })
    expect(await reader.readEvent('session-log-test', 9)).toBeUndefined()
  })

  it('extends the frame table incrementally instead of rescanning the whole log', async () => {
    const dir = tempDir()
    const path = join(dir, 'session.v4.jsonl.zstd')
    writeLog(path, [eventLine('user/message', 0, 'zero')])
    const native = fakeNative()
    const reader = new SessionLogReader(access(native.engine, path))
    await reader.readEvent('session-log-test', 0)
    expect(native.calls).toHaveLength(1)
    expect(native.calls[0]?.reset).toBe(true)

    appendLog(path, [eventLine('user/message', 1, 'one')])
    expect(await reader.readEvent('session-log-test', 1)).toMatchObject({ seq: 1 })
    expect(native.calls).toHaveLength(2)
    expect(native.calls[1]?.reset).toBe(false)
    expect(native.calls[1]?.frames).toHaveLength(1)
  })

  it('flushes the write-behind window once when an event is not durable yet', async () => {
    const dir = tempDir()
    const path = join(dir, 'session.v4.jsonl.zstd')
    writeLog(path, [eventLine('user/message', 0, 'zero')])
    let pending = compressFrame(eventLine('user/message', 1, 'one') + '\n')
    appendFileSync(path, pending.subarray(0, pending.length - 3))
    const native = fakeNative()
    let flushes = 0
    const reader = new SessionLogReader(
      access(native.engine, path, async () => {
        flushes++
        appendFileSync(path, pending.subarray(pending.length - 3))
        pending = Buffer.from([])
      }),
    )

    const event = await reader.readEvent('session-log-test', 1)
    expect(flushes).toBe(1)
    expect(event).toMatchObject({ seq: 1, data: { text: 'one' } })
  })

  it('resets the frame table when the log is replaced by a shorter generation', async () => {
    const dir = tempDir()
    const path = join(dir, 'session.v4.jsonl.zstd')
    writeLog(path, [eventLine('user/message', 0, 'zero'), eventLine('assistant/message', 1, 'one')])
    const native = fakeNative()
    const reader = new SessionLogReader(access(native.engine, path))
    expect(await reader.readEvent('session-log-test', 1)).toMatchObject({ seq: 1 })

    writeLog(path, [eventLine('user/message', 0, 'replaced')])
    expect(await reader.readEvent('session-log-test', 0)).toMatchObject({ data: { text: 'replaced' } })
    expect(native.calls.at(-1)?.reset).toBe(true)
  })

  it('decodes only complete frames and ignores a torn tail until it is flushed', async () => {
    const dir = tempDir()
    const path = join(dir, 'session.v4.jsonl.zstd')
    writeLog(path, [eventLine('user/message', 0, 'zero')])
    const complete = compressFrame(eventLine('user/message', 1, 'torn') + '\n')
    const durableSize = statSync(path).size
    appendFileSync(path, complete.subarray(0, complete.length - 6))
    const native = fakeNative()
    const reader = new SessionLogReader(access(native.engine, path))
    expect(await reader.readEvent('session-log-test', 1)).toBeUndefined()

    truncateSync(path, durableSize)
    appendFileSync(path, complete)
    expect(await reader.readEvent('session-log-test', 1)).toMatchObject({ seq: 1 })
  })

  it('propagates non-ENOENT stat errors instead of treating the log as missing', async () => {
    const dir = tempDir()
    const blocker = join(dir, 'not-a-directory')
    writeFileSync(blocker, 'file')
    const native = fakeNative()
    const reader = new SessionLogReader(access(native.engine, join(blocker, 'session.v4.jsonl.zstd')))
    await expect(reader.readEvent('session-log-test', 0)).rejects.toThrow(/ENOTDIR/)
  })
})

describe('frame decoding', () => {
  it('skips the header line and keeps typed event envelopes', () => {
    const frame = compressFrame(headerLine() + '\n' + eventLine('user/message', 0, 'hi') + '\n')
    expect(decodeZstdFrameEvents(frame)).toEqual([{ type: 'user/message', seq: 0, time: 1000, data: { text: 'hi' } }])
  })
})

describe('persistence fallback when no zstd log file is present', () => {
  it('reads events via readPersistedEvent when resolveLocation returns undefined (e.g. SQLite backend)', async () => {
    const native = fakeNative()
    let closed = 0
    const reader = new SessionLogReader({
      native: native.engine,
      resolveLocation: async () => undefined,
      readPersistedEvent: async (_scope, seq) => {
        closed++
        return seq === 2 ? { type: 'tool/result', seq: 2, time: 1002, data: { ok: true } } : undefined
      },
    })

    expect(await reader.readEvent('sess-sqlite', 2)).toEqual({
      type: 'tool/result',
      seq: 2,
      time: 1002,
      data: { ok: true },
    })
    expect(closed).toBe(1)
    expect(native.calls).toHaveLength(0)
  })

  it('flushes once and retries readPersistedEvent when the event is still buffered', async () => {
    const native = fakeNative()
    let flushed = false
    let flushCalls = 0
    const reader = new SessionLogReader({
      native: native.engine,
      resolveLocation: async () => undefined,
      readPersistedEvent: async (_scope, seq) =>
        flushed && seq === 1 ? { type: 'user/message', seq: 1, time: 1001, data: { text: 'flushed' } } : undefined,
      flush: async () => {
        flushCalls++
        flushed = true
      },
    })

    expect(await reader.readEvent('sess-sqlite-live', 1)).toMatchObject({ seq: 1, data: { text: 'flushed' } })
    expect(flushCalls).toBe(1)
  })

  it('falls back to readPersistedEvent when location points to a non-zstd JSONL file', async () => {
    const dir = tempDir()
    const path = join(dir, 'session.v4.jsonl')
    writeFileSync(path, eventLine('user/message', 0, 'plain') + '\n')
    const native = fakeNative()
    const reader = new SessionLogReader({
      native: native.engine,
      resolveLocation: async () => ({ path }),
      readPersistedEvent: async (_scope, seq) =>
        seq === 0 ? { type: 'user/message', seq: 0, time: 1000, data: { text: 'plain' } } : undefined,
    })

    expect(await reader.readEvent('sess-plain', 0)).toMatchObject({ seq: 0, data: { text: 'plain' } })
  })
})
