/**
 * In-memory transient state shared by the automatic boundary and the manual
 * `/compact` command.
 *
 * Durable post-compaction sample freshness lives in `continuityCompaction`
 * (`lastCompactionSeq` vs `lastUsageSeq`), so restarting the host after a cut
 * never re-arms or re-gauges on stale pre-compaction provider pressure.
 */

/** One pending write-then-cut cycle for a session. */
export interface ArmedState {
  /** Handoff mtime when the cycle armed; `0` when the file did not exist. */
  readonly baselineMtimeMs: number
  /** Steps that passed since arming without an updated handoff. */
  readonly armedSteps: number
  /** Whether the two-step fallback reminder was already delivered this cycle. */
  readonly fallbackNoticeSent: boolean
}

/**
 * Single invariant owner for per-session transient compaction boundary state:
 * - armed write-then-cut cycles,
 * - failed-cut sample keys (prevents retrying a failed cut on the same settled sample),
 * - highest 5% passive context gauge bucket notified in the current window.
 */
export class CompactionBudgetState {
  readonly #armed = new Map<string, MutableArmedState>()
  readonly #spentSample = new Map<string, string>()
  readonly #lastNotifiedBucket = new Map<string, number>()

  getArmed(sessionId: string): ArmedState | undefined {
    return this.#armed.get(sessionId)
  }

  arm(sessionId: string, baselineMtimeMs: number): void {
    this.#armed.set(sessionId, {
      baselineMtimeMs,
      armedSteps: 0,
      fallbackNoticeSent: false,
    })
  }

  disarm(sessionId: string): void {
    this.#armed.delete(sessionId)
  }

  /** Record an admitted post-arm wait step (and whether the fallback reminder was delivered). */
  recordWaitStep(sessionId: string, sentFallback: boolean): void {
    const state = this.#armed.get(sessionId)
    if (state === undefined) return
    state.armedSteps += 1
    if (sentFallback) state.fallbackNoticeSent = true
  }

  /** Advance the armed baseline after a plugin write only if the model has not yet written a newer handoff. */
  advanceBaselineIfUnedited(sessionId: string, beforeMtimeMs: number, afterMtimeMs: number): void {
    const state = this.#armed.get(sessionId)
    if (state !== undefined && beforeMtimeMs <= state.baselineMtimeMs) {
      state.baselineMtimeMs = Math.max(state.baselineMtimeMs, afterMtimeMs)
    }
  }

  isSampleSpent(sessionId: string, sampleKey: string): boolean {
    return this.#spentSample.get(sessionId) === sampleKey
  }

  clearSpentSample(sessionId: string): void {
    this.#spentSample.delete(sessionId)
  }

  /**
   * Record a compaction cut attempt:
   * - always disarms any pending cycle;
   * - on success, clears failed-cut markers and resets passive gauge buckets for the new window
   *   (stale pre-compaction samples are gated durably by `continuityCompaction`);
   * - on failure, spends the sample key so the same settled request does not retry in a loop.
   */
  recordCut(sessionId: string, sampleKey: string | undefined, compacted: boolean): void {
    this.#armed.delete(sessionId)
    if (compacted) {
      this.#spentSample.delete(sessionId)
      this.#lastNotifiedBucket.delete(sessionId)
      return
    }
    if (sampleKey !== undefined) this.#spentSample.set(sessionId, sampleKey)
  }

  shouldNotifyBucket(sessionId: string, bucket: number): boolean {
    return bucket > (this.#lastNotifiedBucket.get(sessionId) ?? -1)
  }

  recordNotifiedBucket(sessionId: string, bucket: number): void {
    this.#lastNotifiedBucket.set(sessionId, bucket)
  }

  forget(sessionId: string): void {
    this.#armed.delete(sessionId)
    this.#spentSample.delete(sessionId)
    this.#lastNotifiedBucket.delete(sessionId)
  }
}

export function createCompactionBudgetState(): CompactionBudgetState {
  return new CompactionBudgetState()
}

interface MutableArmedState {
  baselineMtimeMs: number
  armedSteps: number
  fallbackNoticeSent: boolean
}
