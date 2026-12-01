/**
 * Type declarations for external session events used in dsh-continuity.
 * @module dsh-continuity/dsh-events
 */

import type { ContentBlock } from '@deepseek-ai/dsh-llm'

/**
 * Compact timing, measured by `compactSession` and reported on `compaction/end`.
 *
 * The cut is mechanical: `totalMs` covers the whole transaction and `commitMs`
 * the commit phase through the `compaction/end` append.
 */
export interface CompactionTiming {
  totalMs: number
  commitMs: number
}

/**
 * Canonical compaction event payloads aligned with `@deepseek-ai/dsh-compaction/types`.
 */
declare module '@deepseek-ai/dsh-session/types' {
  interface SessionEventMap {
    'compaction/start': {
      compactionId: string
      sourceCommandId?: string
      turn: number | null
    }
    'compaction/summary': {
      /** Identity shared with the enclosing `compaction/start` and `compaction/end`. */
      compactionId: string
      /** The manual `/compact` invocation that opened the transaction, when one did. */
      sourceCommandId?: string
      /** Canonical DSH summary blocks carrying the exact handoff Markdown for UI preview and Trajectory. */
      summary: ContentBlock[]
      shadowedRange: { start: number; end: number }
      shadowedSeqs: number[]
      shadowedTokenCount: number
      provider: string
      model: string
    }
    'compaction/end': {
      compactionId: string
      sourceCommandId?: string
      turn: number | null
      error?: string
      timing?: CompactionTiming
    }
  }
}
