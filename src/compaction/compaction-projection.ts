/**
 * Session projection folding durable model selections, delivered compaction
 * window metadata for the checkpoint history index, and causal ordering
 * between compaction cuts and provider usage settlements.
 * @module dsh-continuity/compaction/compaction-projection
 */

import type { ModelSelection } from '@deepseek-ai/dsh-agent'
import { ReasoningEffortId, lastAssistantStreamChunk } from '@deepseek-ai/dsh-llm'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import type { ProjectionDefinition } from '@deepseek-ai/dsh-session-projection'
import { z } from 'zod'
import type {} from '../dsh-events.js'

/** The bounded data needed to render one delivered window in the History index. */
export interface CompactionWindow {
  readonly seq: number
  readonly time: number
  readonly data: {
    readonly shadowedRange: { readonly start: number; readonly end: number }
    readonly shadowedTokenCount: number
  }
}

export interface CompactionProjectionState {
  /** Most recent durable model selection, including on older hosts. */
  readonly modelSelection: ModelSelection | null
  /** Windows that produced a History entry, oldest first. */
  readonly windows: readonly CompactionWindow[]
  /** Seq of the most recent `compaction/summary` event, or `null` before any cut. */
  readonly lastCompactionSeq: number | null
  /** Seq of the most recent assistant settlement carrying provider usage, or `null` if none. */
  readonly lastUsageSeq: number | null
}

/**
 * Whether `tokenMeter.contextPressure(session).pressureTokens` reflects a
 * request settled in the current (post-compaction) window.
 *
 * `pressureTokens` is sticky across compaction and persisted across host
 * restarts: after any `compaction/summary`, the pre-compaction prompt size
 * stays reported until a later `assistant/message` or `assistant/attempt`
 * commits provider usage.
 */
export function hasFreshPressureSample(state: CompactionProjectionState): boolean {
  if (state.lastCompactionSeq === null) return true
  return state.lastUsageSeq !== null && state.lastUsageSeq > state.lastCompactionSeq
}

/**
 * Stable identity for the current settled pressure sample.
 * Prefers durable `lastUsageSeq` so equal token counts on distinct requests never alias.
 */
export function pressureSampleKey(state: CompactionProjectionState, pressureTokens: number): string {
  return state.lastUsageSeq !== null ? `seq:${state.lastUsageSeq}` : `tokens:${pressureTokens}`
}

/** Keep model selection, delivered window metadata, and durable compaction/usage causality. */
export const compactionProjectionDefinition = {
  key: 'continuityCompaction',
  stateVersion: 10,
  stateSchema: createStateSchema(),
  init: (): CompactionProjectionState => ({
    modelSelection: null,
    windows: [],
    lastCompactionSeq: null,
    lastUsageSeq: null,
  }),
  apply(state: CompactionProjectionState, event: SessionEvent): CompactionProjectionState {
    if (event.type === 'model/selection') return { ...state, modelSelection: event.data }
    if (hasProviderUsage(event)) return { ...state, lastUsageSeq: Number(event.seq) }
    if (event.type !== 'compaction/summary') return state
    const lastCompactionSeq = Number(event.seq)
    if (!isCheckpointSummary(event)) return { ...state, lastCompactionSeq }
    const windows = [...state.windows, windowOf(event)].sort((a, b) => a.seq - b.seq)
    return { ...state, windows, lastCompactionSeq }
  },
} satisfies ProjectionDefinition<'continuityCompaction', CompactionProjectionState>

type SummaryEvent = SessionEvent<'compaction/summary'>

function createStateSchema(): z.ZodType<CompactionProjectionState> {
  const windowSchema: z.ZodType<CompactionWindow> = z.object({
    seq: z.int(),
    time: z.number(),
    data: z.object({
      shadowedRange: z.object({
        start: z.int(),
        end: z.int(),
      }),
      shadowedTokenCount: z.number(),
    }),
  })
  const modelSelectionSchema: z.ZodType<ModelSelection> = z.object({
    provider: z.string(),
    model: z.string(),
    reasoningEffort: z.string().transform(ReasoningEffortId).exactOptional(),
  })
  return z.object({
    modelSelection: modelSelectionSchema.nullable(),
    windows: z.array(windowSchema),
    lastCompactionSeq: z.int().nonnegative().nullable(),
    lastUsageSeq: z.int().nonnegative().nullable(),
  })
}

/** Exact same usage-settlement predicate as `@deepseek-ai/dsh-token-meter` `contextPressure`. */
function hasProviderUsage(event: SessionEvent): boolean {
  if (event.type === 'assistant/message' && event.data.usage !== undefined) return true
  if (event.type !== 'assistant/message' && event.type !== 'assistant/attempt') return false
  return lastAssistantStreamChunk(event.data.stream, 'usage')?.usage !== undefined
}

function isCheckpointSummary(event: SessionEvent): event is SummaryEvent {
  if (event.type !== 'compaction/summary') return false
  const data: SessionEvent<'compaction/summary'>['data'] & { readonly handoff?: unknown } = event.data
  return (
    (Array.isArray(data.summary) || typeof data.handoff === 'string') &&
    typeof data.shadowedRange?.start === 'number' &&
    typeof data.shadowedRange?.end === 'number' &&
    typeof data.shadowedTokenCount === 'number'
  )
}

function windowOf(summary: SummaryEvent): CompactionWindow {
  return {
    seq: summary.seq,
    time: summary.time,
    data: {
      shadowedRange: summary.data.shadowedRange,
      shadowedTokenCount: summary.data.shadowedTokenCount,
    },
  }
}
