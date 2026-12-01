import { setImmediate as nextTurn } from 'node:timers/promises'
import { expect, it, vi } from 'vitest'
import { resolveConfig, type ResolvedConfig } from '../../src/config.js'
import type { NativeDreamPackage, NativeContinuityEngineLike } from '../../src/native-engine.js'
import { RUNTIME_KEY_LAST_DREAM_AT, RUNTIME_KEY_LAST_DREAM_REPORT } from '../../src/memory/dream.js'
import type { LlmCatalogLike } from '../../src/memory/llm.js'
import { createContinuityRpcHandler } from '../../src/memory/rpc.js'
import { ContinuityMemoryService } from '../../src/memory/service.js'

const owner = { principal: { kind: 'owner' } }
const config = resolveConfig({ memory: { dreamModel: { provider: 'mock', model: 'dream' } } })
const emptyUnits = { type: 'text-delta', index: 0, text: '{"units":[]}' } as const

function dailyPackage(id: string): NativeDreamPackage {
  return {
    domain: id,
    notes: [{ id, category: 'daily', title: id, body: id, status: 'active', created_at: 0, updated_at: 0 }],
  }
}

function makeHost(
  packages: readonly NativeDreamPackage[],
  stream: LlmCatalogLike['stream'] = () => ({
    async *[Symbol.asyncIterator]() {
      yield emptyUnits
    },
  }),
  getConfig: () => ResolvedConfig = () => config,
) {
  const state = new Map<string, string>()
  const engine = {
    getRuntimeState: (key: string) => state.get(key) ?? null,
    setRuntimeState: (key: string, value: string) => state.set(key, value),
    setVoyageApiKey: vi.fn(),
    health: () => ({ unconsolidatedDailyCount: packages.length }),
    close: vi.fn(),
    selectDreamPackages: vi.fn<NativeContinuityEngineLike['selectDreamPackages']>(async () => ({
      scannedDailyCount: packages.length,
      totalUnconsolidated: packages.length,
      packages,
    })),
    applyDreamCommit: vi.fn<NativeContinuityEngineLike['applyDreamCommit']>(async commit => ({
      actions_executed: 0,
      actions_failed: 0,
      written_note_ids: [],
      consolidated_daily_ids: commit.consolidated_source_ids,
      errors: [],
    })),
  }
  const service = new ContinuityMemoryService({
    engine: engine as unknown as NativeContinuityEngineLike,
    getConfig,
    getLlm: () => ({ stream }),
    getCredentials: () => undefined,
  })
  const rpc = createContinuityRpcHandler({ service, getConfig, updateConfig: async () => getConfig() })
  const call = (endpoint: string, signal = new AbortController().signal) => rpc(endpoint, {}, signal, owner)
  return { call, engine, service }
}

it('acknowledges before work starts and can observe the same run after the request disconnects', async () => {
  const entered = Promise.withResolvers<AbortSignal | undefined>()
  const release = Promise.withResolvers<void>()
  const { call, engine, service } = makeHost([dailyPackage('daily-1')], opts => ({
    async *[Symbol.asyncIterator]() {
      entered.resolve(opts.signal)
      await release.promise
      opts.signal?.throwIfAborted()
      yield emptyUnits
    },
  }))
  try {
    const originalRequest = new AbortController()
    const ack = await call('dream.run', originalRequest.signal)
    expect(ack).toEqual({ ok: true, value: { runId: expect.any(String) } })
    if (!ack.ok) throw new Error('expected ok ack')
    expect(engine.selectDreamPackages).not.toHaveBeenCalled()
    const { runId } = ack.value as { runId: string }
    const dreamSignal = await entered.promise
    originalRequest.abort()
    expect(dreamSignal).toBeDefined()
    expect(dreamSignal?.aborted).toBe(false)

    const runningStatus = await call('dream.status')
    expect(runningStatus.ok).toBe(true)
    if (runningStatus.ok) expect(runningStatus.value).toMatchObject({ dreamStatus: { running: true, runId } })
    const dupRun = await call('dream.run')
    expect(dupRun.ok).toBe(false)
    if (!dupRun.ok) expect(dupRun.error.code).toBe('CONFLICT')
    release.resolve()
    await vi.waitFor(() => expect(service.getDreamStatus().running).toBe(false))

    const terminal = await call('dream.status')
    expect(terminal.ok).toBe(true)
    if (!terminal.ok) throw new Error('expected ok terminal status')
    expect(terminal.value).toMatchObject({
      dreamStatus: { running: false, lastReport: { runId, cancelled: false, consolidatedDailyIds: ['daily-1'] } },
      scheduleStatus: { lastRunAt: expect.any(String) },
    })
    expect(engine.applyDreamCommit).toHaveBeenCalledTimes(1)
    expect(engine.getRuntimeState(RUNTIME_KEY_LAST_DREAM_REPORT)).toContain(runId)
  } finally {
    release.resolve()
    await service.dispose()
  }
})

it('stops an accepted run before it begins when the Host deactivates immediately', async () => {
  const { engine, service } = makeHost([])
  const { runId, promise } = service.startDream()
  await service.dispose()
  expect(await promise).toMatchObject({ runId, cancelled: true })
  expect(engine.selectDreamPackages).not.toHaveBeenCalled()
  expect(engine.close).toHaveBeenCalledTimes(1)
})

it.each(['explicit cancellation', 'Host teardown'])(
  'drains every worker after %s before releasing the task',
  async mode => {
    const started = Promise.withResolvers<void>()
    const firstExited = Promise.withResolvers<void>()
    const releaseSecond = Promise.withResolvers<void>()
    let workerCount = 0
    const { call, engine, service } = makeHost([dailyPackage('one'), dailyPackage('two')], opts => ({
      async *[Symbol.asyncIterator]() {
        const signal = opts.signal!
        if (++workerCount === 1) {
          try {
            await new Promise<never>((_resolve, reject) => {
              signal.addEventListener('abort', () => reject(signal.reason), { once: true })
            })
          } finally {
            firstExited.resolve()
          }
        } else {
          started.resolve()
          await releaseSecond.promise
          signal.throwIfAborted()
        }
        yield emptyUnits
      },
    }))
    let shutdown: Promise<void> | undefined
    try {
      const { runId, promise } = service.startDream()
      await started.promise
      if (mode === 'explicit cancellation') {
        expect(await call('dream.cancel')).toEqual({ ok: true, value: { cancelled: true } })
      } else {
        shutdown = service.dispose()
      }
      await firstExited.promise
      await nextTurn()
      expect(service.getDreamStatus()).toMatchObject({ running: true, runId })
      expect(engine.close).not.toHaveBeenCalled()
      if (!shutdown) {
        const dup = await call('dream.run')
        expect(dup.ok).toBe(false)
        if (!dup.ok) expect(dup.error.code).toBe('CONFLICT')
      } else {
        expect(() => service.startDream()).toThrow('disposed')
      }

      releaseSecond.resolve()
      expect(await promise).toMatchObject({ runId, cancelled: true })
      const after = await call('dream.status')
      expect(after.ok).toBe(true)
      if (after.ok) {
        expect(after.value).toMatchObject({
          dreamStatus: { running: false, lastReport: { runId, cancelled: true } },
        })
      }
      expect(engine.applyDreamCommit).not.toHaveBeenCalled()
      expect(engine.getRuntimeState(RUNTIME_KEY_LAST_DREAM_AT)).toBeNull()
    } finally {
      releaseSecond.resolve()
      await (shutdown ?? service.dispose())
    }
    expect(engine.close).toHaveBeenCalledTimes(1)
  },
)

it('does not claim to cancel an atomic commit already in progress', async () => {
  const { call, engine, service } = makeHost([dailyPackage('daily-commit')])
  const started = Promise.withResolvers<void>()
  const release = Promise.withResolvers<void>()
  const commit = engine.applyDreamCommit.getMockImplementation()!
  engine.applyDreamCommit.mockImplementationOnce(async params => {
    started.resolve()
    await release.promise
    return commit(params)
  })
  try {
    const { runId, promise } = service.startDream()
    await started.promise
    expect(await call('dream.cancel')).toEqual({ ok: true, value: { cancelled: false } })
    release.resolve()
    expect(await promise).toMatchObject({ runId, cancelled: false, consolidatedDailyIds: ['daily-commit'] })
  } finally {
    release.resolve()
    await service.dispose()
  }
})

it('publishes late setup failure and makes the next run admissible', async () => {
  const getConfig = vi
    .fn(() => config)
    .mockImplementationOnce(() => {
      throw new Error('Dream configuration unavailable')
    })
  const { call, service } = makeHost([], undefined, getConfig)
  try {
    const ack = await call('dream.run')
    expect(ack).toEqual({ ok: true, value: { runId: expect.any(String) } })
    if (!ack.ok) throw new Error('expected ok ack')
    const { runId } = ack.value as { runId: string }
    await vi.waitFor(() => expect(service.getDreamStatus().running).toBe(false))
    expect(service.getDreamStatus()).toMatchObject({
      lastError: 'Dream configuration unavailable',
      lastReport: { runId, cancelled: false, errors: ['Dream configuration unavailable'] },
    })

    const retry = service.startDream()
    expect(await retry.promise).toMatchObject({ runId: retry.runId, cancelled: false, errors: [] })
    expect(service.getDreamStatus().lastError).toBeUndefined()
  } finally {
    await service.dispose()
  }
})

it('shares the same task slot with the first-message daily scheduler', async () => {
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(new Date(2026, 3, 18, 10, 0, 0, 0))
  const scheduled = { ...config, dream: { ...config.dream, dailyEnabled: true } }
  const { call, engine, service } = makeHost([dailyPackage('daily-first-msg')], undefined, () => scheduled)
  try {
    await service.start()
    expect(service.getDreamStatus().running).toBe(false)
    expect(service.onUserMessage()).toBe(true)
    expect(service.getDreamStatus().running).toBe(true)
    const conflict = await call('dream.run')
    expect(conflict.ok).toBe(false)
    if (!conflict.ok) expect(conflict.error.code).toBe('CONFLICT')
    await vi.waitFor(() => expect(service.getDreamStatus().running).toBe(false))
    expect(engine.selectDreamPackages).toHaveBeenCalledTimes(1)
    expect(engine.applyDreamCommit).toHaveBeenCalledTimes(1)
  } finally {
    await service.dispose()
    vi.useRealTimers()
  }
})
