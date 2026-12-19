import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import * as HistoryNotes from '../src/index.js'

import { setup, fakeAgent, execute, valueOf, newSession, announce, say, settle } from './fixtures/fixtures.js'
import { TestSessionDataService } from './fixtures/test-session.js'
import { onTempCleanup, tempRoot } from './fixtures/temp-root.js'

describe('config', () => {
  it('applies V2 defaults cleanly', () => {
    expect(HistoryNotes.resolveConfig({})).toEqual({
      rootDir: '~/.dsh/continuity',
      recordEnabled: true,
      historyEnabled: true,
      tokenBudgetEnabled: true,
      tokenBudgetThresholdRatio: 0.8,
      historyItems: 50,
      maxHistoryItems: 200,
      historyCharsPerItem: 400,
      maxItemChars: 20000,
      retentionDays: 30,
      memoryEnabled: true,
      memorySearchLimit: 5,
      memoryLanguage: 'en',
      memoryAutoMemoryEnabled: true,
      dreamModel: {},
      extractModel: {},
      retrieval: {
        rrfK: 60,
        candidateLimit: 30,
        rerank: false,
        rerankCandidateLimit: 20,
        denseMinSimilarity: 0.4,
      },
      reflect: {
        maxExpansionPasses: 2,
        initialSearchLimit: 4,
      },
      dream: {
        dailyEnabled: false,
        dailyTime: '08:00',
        domainConcurrency: 4,
        requestsPerMinute: 60,
        clusterEps: 0.85,
        defaultBatchSize: 25,
        maxUnits: 5,
      },
    })
  })

  it('validates bounds, limits, thresholds, and dailyTime', () => {
    expect(() => HistoryNotes.resolveConfig({ record: { maxItemChars: 0 } })).toThrow(/maxItemChars/)
    expect(() => HistoryNotes.resolveConfig({ limits: { historyItems: 0 } })).toThrow(/limits\.historyItems/)
    expect(() => HistoryNotes.resolveConfig({ limits: { historyItems: 10, maxHistoryItems: 5 } })).toThrow(
      /maxHistoryItems must be >= limits\.historyItems/,
    )
    expect(() => HistoryNotes.resolveConfig({ tokenBudget: { thresholdRatio: 1.5 } })).toThrow(/thresholdRatio/)
    expect(() => HistoryNotes.resolveConfig({ tokenBudget: { thresholdRatio: 0 } })).toThrow(/thresholdRatio/)
    expect(() => HistoryNotes.resolveConfig({ tokenBudget: { thresholdRatio: 1 } })).toThrow(/thresholdRatio/)
    expect(() => HistoryNotes.resolveConfig({ dream: { dailyTime: '25:00' } })).toThrow(/HH:MM/)
    expect(HistoryNotes.parseDailyTime('04:30')).toEqual({ hour: 4, minute: 30 })
    expect(HistoryNotes.resolveConfig({ tokenBudget: { thresholdRatio: 0.25 } }).tokenBudgetThresholdRatio).toBe(0.25)
  })

  it('enforces Schemastery Config bounds and dailyTime pattern', () => {
    const defaults = HistoryNotes.Config({})
    expect(defaults.dream.dailyTime.get()).toBe('08:00')
    expect(defaults.tokenBudget.thresholdRatio.get()).toBe(0.8)
    expect(() => HistoryNotes.Config({ record: { maxItemChars: 0 } })).toThrow()
    expect(() => HistoryNotes.Config({ tokenBudget: { thresholdRatio: 0 } })).toThrow()
    expect(() => HistoryNotes.Config({ tokenBudget: { thresholdRatio: 1 } })).toThrow()
    expect(() => HistoryNotes.Config({ dream: { dailyTime: '25:00' } })).toThrow()
    expect(() => HistoryNotes.Config({ dream: { domainConcurrency: 0 } })).toThrow()
    expect(() => HistoryNotes.Config({ dream: { domainConcurrency: 33 } })).toThrow()
    expect(() => HistoryNotes.Config({ retrieval: { denseMinSimilarity: 1.5 } })).toThrow()
    expect(() => HistoryNotes.Config({ dream: { clusterEps: 0 } })).toThrow()
    expect(
      HistoryNotes.Config({
        tokenBudget: { thresholdRatio: 0.5 },
        retrieval: { denseMinSimilarity: 1 },
        dream: { dailyTime: '23:59', domainConcurrency: 32, clusterEps: 1 },
      }).dream.dailyTime.get(),
    ).toBe('23:59')
  })

  it('reads Cordis volatile refs live via resolveConfig', () => {
    let liveTime = '08:00'
    let liveAuto = true
    const config = {
      memory: {
        autoMemoryEnabled: { get: () => liveAuto },
        dreamModel: { get: () => ({ provider: 'deepseek', model: 'deepseek-chat', reasoningEffort: '' }) },
      },
      dream: {
        dailyTime: { get: () => liveTime },
      },
    }
    const first = HistoryNotes.resolveConfig(config)
    expect(first.memoryAutoMemoryEnabled).toBe(true)
    expect(first.dreamModel).toEqual({ provider: 'deepseek', model: 'deepseek-chat' })
    expect(first.dream.dailyTime).toBe('08:00')

    liveTime = '09:15'
    liveAuto = false
    const second = HistoryNotes.resolveConfig(config)
    expect(second.memoryAutoMemoryEnabled).toBe(false)
    expect(second.dream.dailyTime).toBe('09:15')
  })

  it('accepts direct Cordis plugin config without requiring config.toml', async () => {
    const dir = await tempRoot('dsh-cfg-cordis-')
    const ctx = new Context()
    onTempCleanup(() => ctx.fiber.dispose())
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)
    await expect(
      ctx
        .plugin(HistoryNotes, {
          rootDir: dir,
          tokenBudget: { thresholdRatio: 0.25 },
          dream: { dailyEnabled: false, dailyTime: '03:30' },
        })
        .await(),
    ).resolves.toBeDefined()
  })
})

describe('configured retrieval limits', () => {
  it('caps history list and search at the configured default', async () => {
    const { ctx } = await setup({ limits: { historyItems: 2, maxHistoryItems: 2 } })
    const agent = fakeAgent('sess-limits')
    const session = newSession('sess-limits')
    announce(ctx, session)
    for (const text of ['one', 'two', 'three', 'four']) say(ctx, session, text)
    await settle()

    const listed = valueOf<{ items: unknown[] }>(await execute(ctx, 'history', { request: { type: 'items' } }, agent))
    expect(listed.items.length).toBe(2)

    const asked = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', limit: 50 } }, agent),
    )
    expect(asked.items.length).toBe(2)

    const searched = valueOf<{ items: unknown[] }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'o' } }, agent),
    )
    expect(searched.items.length).toBe(2)
  })
})
