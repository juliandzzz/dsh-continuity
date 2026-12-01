/**
 * Deterministic checkpoint history index and shared short token formatting.
 * @module dsh-continuity/compaction/checkpoint-history
 */

import type { CompactionWindow } from './compaction-projection.js'

/** Short token form shared by compaction notices and the history index: 70000 -> `70k`, 999 -> `999`. */
export function formatTokens(tokens: number): string {
  return tokens >= 1_000 ? `${Math.round(tokens / 1_000)}k` : String(tokens)
}

/**
 * Pointers to every delivered compaction window, oldest first.
 *
 * This is bookkeeping, not semantics: seq ranges, checkpoint item ids, task
 * kind and shadowed size are read from the recorded events, so no model
 * judgment is involved and the model cannot drop them. Item ids are `i<seq>`,
 * which makes each line directly actionable through History; that is what lets
 * the checkpoint stay short instead of inlining earlier windows, and the
 * collapse line bounds the index itself as windows accumulate.
 */
export function renderHistoryWindows(delivered: readonly CompactionWindow[]): string {
  if (delivered.length === 0) return ''

  const recent = delivered.slice(-HISTORY_INDEX_RECENT_LIMIT)
  const olderCount = delivered.length - recent.length
  const lines: string[] = ['HISTORY INDEX (harness-generated; oldest first)']
  if (olderCount > 0) {
    const first = delivered[0]!
    const last = delivered[olderCount - 1]!
    const span = `seq ${first.data.shadowedRange.start}..${last.data.shadowedRange.end}`
    lines.push(`├── ${olderCount} earlier windows · ${span} · checkpoints i${first.seq}..i${last.seq}`)
  }
  for (const summary of recent) {
    const parts = [historyIndexSpan(summary), new Date(summary.time).toISOString(), `checkpoint i${summary.seq}`]
    const tokens = historyIndexTokens(summary)
    if (tokens !== undefined) parts.push(tokens)
    lines.push(`├── ${parts.join(' · ')}`)
  }
  lines.push('└── read one with item_id "i<seq>"; windows lists window numbers; items({query}) matches literals')
  return lines.join('\n')
}

/** Windows rendered in full; anything older collapses into one pointer line. */
const HISTORY_INDEX_RECENT_LIMIT = 8

function historyIndexSpan(summary: CompactionWindow): string {
  const { start, end } = summary.data.shadowedRange
  return `seq ${start}..${end}`
}

function historyIndexTokens(summary: CompactionWindow): string | undefined {
  const tokens = summary.data.shadowedTokenCount
  if (tokens <= 0) return undefined
  return `~${formatTokens(tokens)} tokens`
}
