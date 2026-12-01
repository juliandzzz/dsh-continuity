/**
 * Session projection folding durable model selections and delivered compaction
 * window metadata for the checkpoint history index.
 * @module dsh-continuity/compaction/compaction-projection
 */

import type { ModelSelection } from '@deepseek-ai/dsh-agent'
import { ReasoningEffortId } from '@deepseek-ai/dsh-llm'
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
}

/** Keep only model selection and the delivered window metadata History needs. */
export const compactionProjectionDefinition = {
  key: 'continuityCompaction',
  stateVersion: 9,
  stateSchema: createStateSchema(),
  init: (): CompactionProjectionState => ({ modelSelection: null, windows: [] }),
  apply(state: CompactionProjectionState, event: SessionEvent): CompactionProjectionState {
    if (event.type === 'model/selection') return { ...state, modelSelection: event.data }
    if (!isCheckpointSummary(event)) return state
    const windows = [...state.windows, windowOf(event)].sort((a, b) => a.seq - b.seq)
    return { ...state, windows }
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
  })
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
