/**
 * Random access into a DSH V4 session log.
 *
 * A V4 log is a concatenation of independently decodable, checksummed zstd
 * frames: the first frame holds only the session header line, each later frame
 * is one durable batch of complete JSONL session events, and EOF may hold a
 * torn final frame that was never made durable. This module locates complete
 * frame boundaries without decompressing (so torn tails are skipped safely),
 * decompresses each newly appended complete frame once to record its event-seq
 * range in the SQLite locator table, and on item reads decompresses only the
 * single frame containing the target sequence.
 *
 * Log parsing lives here; the index and the recorder never parse a log.
 *
 * @module dsh-continuity/log-reader
 */

import { open, stat } from 'node:fs/promises'
import { zstdDecompressSync } from 'node:zlib'
import type { NativeHistoryEngine, NativeHistoryFrame } from '../native-engine.js'

/** Byte range occupied by one structurally complete zstd frame. */
export interface ZstdFrameRange {
  /** Inclusive frame start. */
  readonly start: number
  /** Exclusive frame end. */
  readonly end: number
}

/** Complete frames of a concatenated zstd stream plus any torn EOF start. */
export interface ZstdFrameScan {
  readonly frames: readonly ZstdFrameRange[]
  /** Start of an incomplete final frame, when EOF interrupts one. */
  readonly tornStart?: number
}

/** One decoded session event line. */
export interface LoggedSessionEvent {
  readonly type: string
  readonly seq: number
  readonly time: number
  readonly data?: unknown
}

/** Physical location of one session's durable event log. */
export interface SessionLogLocation {
  readonly path: string
}

/** What the log reader needs from its host: the locator store, persistence reader, and durability barrier. */
export interface SessionLogAccess {
  readonly native: Pick<NativeHistoryEngine, 'historyLogState' | 'historyFrameRange' | 'recordHistoryFrames'>
  /** Resolve the current JSONL log path for a History scope; undefined when absent or non-file-backed. */
  resolveLocation(scope: string): Promise<SessionLogLocation | undefined>
  /** Read one persisted event by sequence when no zstd JSONL log location applies (e.g. SQLite persistence). */
  readPersistedEvent?(scope: string, seq: number): Promise<LoggedSessionEvent | undefined>
  /** Force the persistence backend to make appended events durable. */
  flush?(): Promise<void>
}

/**
 * Serve one item payload by locating its event in the session log.
 *
 * The frame table is built lazily and extended incrementally as the live log
 * grows. A read that lands in the write-behind window forces one durability
 * flush and retries, so callers observe their own just-recorded events.
 */
export class SessionLogReader {
  constructor(private readonly access: SessionLogAccess) {}

  /** Resolve `seq` to its logged event, or undefined when no log can supply it. */
  async readEvent(scope: string, seq: number): Promise<LoggedSessionEvent | undefined> {
    const event = await this.tryReadEvent(scope, seq)
    if (event !== undefined || !this.access.flush) return event
    await this.access.flush()
    return this.tryReadEvent(scope, seq)
  }

  private async tryReadEvent(scope: string, seq: number): Promise<LoggedSessionEvent | undefined> {
    const location = await this.access.resolveLocation(scope)
    if (location?.path.endsWith('.zstd')) {
      return this.readFromZstdLog(scope, location.path, seq)
    }
    return this.access.readPersistedEvent?.(scope, seq)
  }

  private async readFromZstdLog(scope: string, path: string, seq: number): Promise<LoggedSessionEvent | undefined> {
    const size = await fileSize(path)
    if (size === undefined) return undefined

    const state = this.access.native.historyLogState(scope)
    if (!state || state.path !== path || size < state.scanned_bytes) {
      const scan = await scanFrames(path, 0, size)
      this.access.native.recordHistoryFrames(scope, path, scan.scannedBytes, scan.frames, true)
    } else if (size > state.scanned_bytes) {
      const scan = await scanFrames(path, state.scanned_bytes, size)
      this.access.native.recordHistoryFrames(scope, path, scan.scannedBytes, scan.frames, false)
    }

    const range = this.access.native.historyFrameRange(scope, seq)
    if (!range) return undefined
    const frame = await readFileRange(path, range.byte_start, range.byte_end)
    return decodeZstdFrameEvents(frame).find(event => event.seq === seq)
  }
}

/**
 * Locate complete zstd frames without decompressing their blocks.
 *
 * Invalid complete structure rejects; EOF inside the final frame reports its
 * start instead, and the caller keeps only the complete frames.
 */
export function scanZstdFrames(buffer: Buffer): ZstdFrameScan {
  const frames: ZstdFrameRange[] = []
  let offset = 0

  while (offset < buffer.length) {
    const start = offset
    if (buffer.length - offset < 4) return { frames, tornStart: start }
    if (buffer.readUInt32LE(offset) !== ZSTD_MAGIC) {
      throw new Error(`corrupt Zstandard session log: invalid frame magic at byte ${offset}`)
    }
    offset += 4

    if (offset === buffer.length) return { frames, tornStart: start }
    const descriptor = buffer.readUInt8(offset)
    offset += 1
    if ((descriptor & 0x18) !== 0) {
      throw new Error(`corrupt Zstandard session log: reserved frame-header bit at byte ${offset - 1}`)
    }

    const contentSizeFlag = descriptor >>> 6
    const singleSegment = (descriptor & 0x20) !== 0
    const checksum = (descriptor & 0x04) !== 0
    const dictionaryFlag = descriptor & 0x03
    const dictionaryBytes = dictionaryFlag === 3 ? 4 : dictionaryFlag
    const contentSizeBytes = contentSizeFlag === 0 ? (singleSegment ? 1 : 0) : 1 << contentSizeFlag
    const remainingHeaderBytes = (singleSegment ? 0 : 1) + dictionaryBytes + contentSizeBytes
    if (buffer.length - offset < remainingHeaderBytes) return { frames, tornStart: start }
    offset += remainingHeaderBytes

    for (;;) {
      if (buffer.length - offset < 3) return { frames, tornStart: start }
      const blockHeader = buffer.readUIntLE(offset, 3)
      offset += 3
      const lastBlock = (blockHeader & 1) !== 0
      const blockType = (blockHeader >>> 1) & 0x03
      const blockSize = blockHeader >>> 3
      if (blockType === 0x03) {
        throw new Error(`corrupt Zstandard session log: reserved block type at byte ${offset - 3}`)
      }
      const payloadBytes = blockType === 0x01 ? 1 : blockSize
      if (buffer.length - offset < payloadBytes) return { frames, tornStart: start }
      offset += payloadBytes
      if (lastBlock) break
    }

    if (checksum) {
      if (buffer.length - offset < 4) return { frames, tornStart: start }
      offset += 4
    }
    frames.push({ start, end: offset })
  }

  return { frames }
}

/** Decompress one complete frame and parse its JSONL event lines. */
export function decodeZstdFrameEvents(frame: Buffer): LoggedSessionEvent[] {
  const text = zstdDecompressSync(frame).toString('utf8')
  const events: LoggedSessionEvent[] = []
  for (const line of text.split('\n')) {
    if (line.length === 0) continue
    const parsed = JSON.parse(line) as unknown
    if (typeof parsed !== 'object' || parsed === null) continue
    const record = parsed as Record<string, unknown>
    const seq = record['seq']
    const type = record['type']
    // The header frame's single line carries no event sequence.
    if (typeof seq !== 'number' || !Number.isSafeInteger(seq) || typeof type !== 'string') continue
    events.push({
      type,
      seq,
      time: typeof record['time'] === 'number' ? record['time'] : 0,
      ...(record['data'] === undefined ? {} : { data: record['data'] }),
    })
  }
  return events
}

const ZSTD_MAGIC = 0xfd2fb528

interface FrameScanResult {
  readonly frames: NativeHistoryFrame[]
  /** End of the last complete frame; unchanged when the region holds only a torn tail. */
  readonly scannedBytes: number
}

async function fileSize(path: string): Promise<number | undefined> {
  try {
    return (await stat(path)).size
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return undefined
    throw error
  }
}

/** Scan bytes `[fromByte, size)` into frame locators, decompressing each complete frame once for seq bounds. */
async function scanFrames(path: string, fromByte: number, size: number): Promise<FrameScanResult> {
  if (size <= fromByte) return { frames: [], scannedBytes: fromByte }
  const buffer = await readFileRange(path, fromByte, size)
  const scan = scanZstdFrames(buffer)
  const frames: NativeHistoryFrame[] = []
  for (const frame of scan.frames) {
    const events = decodeZstdFrameEvents(buffer.subarray(frame.start, frame.end))
    if (events.length === 0) continue
    let firstSeq = Number.POSITIVE_INFINITY
    let lastSeq = Number.NEGATIVE_INFINITY
    for (const event of events) {
      firstSeq = Math.min(firstSeq, event.seq)
      lastSeq = Math.max(lastSeq, event.seq)
    }
    frames.push({
      firstSeq,
      lastSeq,
      byteStart: fromByte + frame.start,
      byteEnd: fromByte + frame.end,
    })
  }
  const lastFrame = scan.frames[scan.frames.length - 1]
  return { frames, scannedBytes: lastFrame ? fromByte + lastFrame.end : fromByte }
}

async function readFileRange(path: string, start: number, end: number): Promise<Buffer> {
  const length = end - start
  const handle = await open(path, 'r')
  try {
    const buffer = Buffer.allocUnsafe(length)
    let read = 0
    while (read < length) {
      const result = await handle.read(buffer, read, length - read, start + read)
      if (result.bytesRead === 0) throw new Error(`session log ${path} ended inside a complete frame`)
      read += result.bytesRead
    }
    return buffer
  } finally {
    await handle.close()
  }
}
