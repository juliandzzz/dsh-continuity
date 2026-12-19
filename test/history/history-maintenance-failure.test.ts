import { describe, expect, it, afterEach } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import type { NativeIndexStatus, NativeContinuityEngineLike } from '../../src/native-engine.js'
import * as HistoryNotes from '../../src/index.js'
import { TestSessionDataService } from '../fixtures/test-session.js'

const dirs: string[] = []

afterEach(async () => {
  for (const dir of dirs.splice(0)) await rm(dir, { recursive: true, force: true })
})

type MaintenanceEngineStub = Pick<
  NativeContinuityEngineLike,
  | 'pruneHistory'
  | 'indexStatus'
  | 'checkpoint'
  | 'recordHistoryItems'
  | 'listHistoryItems'
  | 'getHistoryItem'
  | 'searchHistory'
  | 'getRuntimeState'
  | 'setRuntimeState'
  | 'setVoyageApiKey'
  | 'close'
> & {
  repairIndex(): void
}

async function applyWithMock(dir: string, mockEngine: MaintenanceEngineStub): Promise<Context> {
  const ctx = new Context()
  await ctx.plugin(TestSessionDataService)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(NativeToolRegistry)
  await HistoryNotes.apply(
    ctx,
    { rootDir: dir, memory: { enabled: false } },
    mockEngine as unknown as NativeContinuityEngineLike,
  )
  // Maintenance runs in setImmediate; allow it to complete.
  await new Promise(resolve => setTimeout(resolve, 80))
  return ctx
}

function healthyStatus(): NativeIndexStatus {
  return {
    schema_version: 8,
    items: 0,
    prose_items: 0,
    orphan_calls: 0,
    dangling_result_seq: 0,
    orphan_locators: 0,
  }
}

describe('history maintenance failure semantics', () => {
  it('does not record runtime_state marker when pruneHistory fails, leaving retry eligible', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'dsh-maintenance-fail-'))
    dirs.push(dir)

    const state = new Map<string, string>()
    let pruneCalls = 0
    let repairCalls = 0
    const failingEngine: MaintenanceEngineStub = {
      pruneHistory: (_cutoff: number) => {
        pruneCalls++
        throw new Error('prune boom')
      },
      indexStatus: () => ({ ...healthyStatus(), orphan_locators: 1 }),
      repairIndex: () => {
        repairCalls++
      },
      checkpoint: () => {},
      recordHistoryItems: async () => {},
      listHistoryItems: () => [],
      getHistoryItem: () => null,
      searchHistory: () => [],
      getRuntimeState: key => state.get(key) ?? null,
      setRuntimeState: (key, value) => {
        state.set(key, value)
      },
      setVoyageApiKey: () => {},
      close: () => {},
    }

    await applyWithMock(dir, failingEngine)

    expect(state.has('last_maintenance_ms')).toBe(false)
    expect(pruneCalls).toBe(1)
    expect(repairCalls).toBe(1)

    await applyWithMock(dir, failingEngine)
    expect(pruneCalls).toBe(2)
    expect(state.has('last_maintenance_ms')).toBe(false)
  })

  it('records runtime_state marker when pruneHistory succeeds', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'dsh-maintenance-ok-'))
    dirs.push(dir)

    const state = new Map<string, string>()
    const okEngine: MaintenanceEngineStub = {
      pruneHistory: (_cutoff: number) => 0,
      indexStatus: () => healthyStatus(),
      repairIndex: () => {
        throw new Error('repair should not run when healthy')
      },
      checkpoint: () => {},
      recordHistoryItems: async () => {},
      listHistoryItems: () => [],
      getHistoryItem: () => null,
      searchHistory: () => [],
      getRuntimeState: key => state.get(key) ?? null,
      setRuntimeState: (key, value) => {
        state.set(key, value)
      },
      setVoyageApiKey: () => {},
      close: () => {},
    }

    await applyWithMock(dir, okEngine)
    expect(state.has('last_maintenance_ms')).toBe(true)
  })
})
