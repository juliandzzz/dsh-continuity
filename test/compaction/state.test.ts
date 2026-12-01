import { describe, expect, it } from 'vitest'
import { createCompactionBudgetState } from '../../src/compaction/state.js'

describe('CompactionBudgetState', () => {
  it('tracks armed cycles, wait steps, and fallback flags per session', () => {
    const state = createCompactionBudgetState()
    expect(state.getArmed('s1')).toBeUndefined()

    state.arm('s1', 100)
    expect(state.getArmed('s1')).toEqual({ baselineMtimeMs: 100, armedSteps: 0, fallbackNoticeSent: false })

    state.recordWaitStep('s1', false)
    expect(state.getArmed('s1')).toEqual({ baselineMtimeMs: 100, armedSteps: 1, fallbackNoticeSent: false })

    state.recordWaitStep('s1', true)
    expect(state.getArmed('s1')).toEqual({ baselineMtimeMs: 100, armedSteps: 2, fallbackNoticeSent: true })

    state.disarm('s1')
    expect(state.getArmed('s1')).toBeUndefined()
    // Recording a wait step after disarming is a safe no-op.
    state.recordWaitStep('s1', true)
    expect(state.getArmed('s1')).toBeUndefined()
  })

  it('advances armed baseline only when the model has not written a newer handoff', () => {
    const state = createCompactionBudgetState()
    state.arm('s1', 200)

    // Plugin appended verbatim message before any model edit -> baseline advances.
    state.advanceBaselineIfUnedited('s1', 200, 250)
    expect(state.getArmed('s1')?.baselineMtimeMs).toBe(250)

    // Model wrote at 300, then plugin appended -> beforeMtimeMs (300) > baseline (250) -> baseline stays at 250.
    state.advanceBaselineIfUnedited('s1', 300, 350)
    expect(state.getArmed('s1')?.baselineMtimeMs).toBe(250)
  })

  it('spends pressure samples, resets gauge buckets on successful cuts, and forgets on disposal', () => {
    const state = createCompactionBudgetState()
    state.arm('s1', 100)
    state.recordNotifiedBucket('s1', 3)
    expect(state.shouldNotifyBucket('s1', 3)).toBe(false)
    expect(state.shouldNotifyBucket('s1', 4)).toBe(true)

    // Failed cut disarms and spends the sample, but preserves notified gauge bucket.
    state.recordCut('s1', 50_000, false)
    expect(state.getArmed('s1')).toBeUndefined()
    expect(state.isSampleSpent('s1', 50_000)).toBe(true)
    expect(state.shouldNotifyBucket('s1', 3)).toBe(false)

    // Successful cut resets gauge buckets too.
    state.recordCut('s1', 55_000, true)
    expect(state.isSampleSpent('s1', 55_000)).toBe(true)
    expect(state.shouldNotifyBucket('s1', 2)).toBe(true)

    state.clearSpentSample('s1')
    expect(state.isSampleSpent('s1', 55_000)).toBe(false)

    state.arm('s1', 100)
    state.recordCut('s1', 60_000, false)
    state.recordNotifiedBucket('s1', 5)
    state.forget('s1')
    expect(state.getArmed('s1')).toBeUndefined()
    expect(state.isSampleSpent('s1', 60_000)).toBe(false)
    expect(state.shouldNotifyBucket('s1', 2)).toBe(true)
  })
})
