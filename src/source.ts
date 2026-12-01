/** Producer-owned message source kinds emitted by dsh-continuity. */

import type { ContextFormed } from '@deepseek-ai/dsh-llm'

export const CONTINUITY_SOURCE_KIND = 'plugin:dsh-continuity' as const
export const COMPACTION_SOURCE_KIND = 'compact-checkpoint' as const

/**
 * Authoritative checkpoint block vocabulary. One entry per rendered content
 * block, in order, so `compaction/summary` event data alone describes the
 * layout without index arithmetic.
 *
 * - `handoff-pointer` — the required first step: read the handoff document,
 *   plus the compaction range and any staleness warning. The handoff body is
 *   deliberately never inlined, so the file stays the single copy.
 * - `history-index` — harness-generated pointers to earlier compacted windows
 *   (seq range, checkpoint item id, size). Deterministic bookkeeping: the
 *   model neither writes nor edits it.
 * - `host-state` — the todo snapshot and the goal lookup hint.
 */
export const COMPACTION_BLOCK_KINDS = ['handoff-pointer', 'history-index', 'host-state'] as const
export type CompactionBlockKind = (typeof COMPACTION_BLOCK_KINDS)[number]

/**
 * Checkpoint message source. `blockKinds` describes the rendered layout; the
 * authoritative handoff text lives on `compaction/summary` (`summary`), and the
 * message itself only points at the file.
 */
export interface CompactionCheckpointSource {
  readonly kind: typeof COMPACTION_SOURCE_KIND
  readonly compactionId: string
  readonly sourceCommandId?: string
  /** Authoritative block layout: one kind per checkpoint content block, in order. */
  readonly blockKinds: readonly CompactionBlockKind[]
}

export function compactCheckpointSource(
  compactionId: string,
  options?: {
    sourceCommandId?: string
    blockKinds?: readonly CompactionBlockKind[]
  },
): CompactionCheckpointSource {
  return Object.freeze({
    ...COMPACT_CHECKPOINT_MARKER,
    compactionId,
    blockKinds: Object.freeze([...(options?.blockKinds ?? [])]),
    ...(options?.sourceCommandId === undefined ? {} : { sourceCommandId: options.sourceCommandId }),
  })
}

export function isCompactCheckpointSource(source: unknown): source is CompactionCheckpointSource {
  return typeof source === 'object' && source !== null && (source as { kind?: unknown }).kind === COMPACTION_SOURCE_KIND
}

const COMPACT_CHECKPOINT_MARKER = Object.freeze({ kind: COMPACTION_SOURCE_KIND } as const)

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    continuity: { readonly kind: typeof CONTINUITY_SOURCE_KIND } & ContextFormed
    'compact-checkpoint': CompactionCheckpointSource
  }
}
