/**
 * In-memory write-then-cut state shared by the automatic boundary and
 * the manual /compact command.
 *
 * Nothing here is persisted: a restarted host simply re-derives the boundary
 * from provider pressure and the handoff file on disk.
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
 * Single invariant owner for per-session automatic/manual compaction state:
 * - armed write-then-cut cycles,
 * - spent provider pressure samples (provider usage only moves when a request settles),
 * - highest 5% passive context gauge bucket notified in the current window.
 */
export class CompactionBudgetState {
  readonly #armed = new Map<string, MutableArmedState>()
  readonly #cutAtPressure = new Map<string, number>()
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

  isSampleSpent(sessionId: string, pressureTokens: number): boolean {
    return this.#cutAtPressure.get(sessionId) === pressureTokens
  }

  clearSpentSample(sessionId: string): void {
    this.#cutAtPressure.delete(sessionId)
  }

  /** Record a compaction cut attempt: disarm, spend the pressure sample, and reset gauge buckets on success. */
  recordCut(sessionId: string, pressureTokens: number | undefined, compacted: boolean): void {
    this.#armed.delete(sessionId)
    if (pressureTokens !== undefined) this.#cutAtPressure.set(sessionId, pressureTokens)
    if (compacted) this.#lastNotifiedBucket.delete(sessionId)
  }

  shouldNotifyBucket(sessionId: string, bucket: number): boolean {
    return bucket > (this.#lastNotifiedBucket.get(sessionId) ?? -1)
  }

  recordNotifiedBucket(sessionId: string, bucket: number): void {
    this.#lastNotifiedBucket.set(sessionId, bucket)
  }

  forget(sessionId: string): void {
    this.#armed.delete(sessionId)
    this.#cutAtPressure.delete(sessionId)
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
