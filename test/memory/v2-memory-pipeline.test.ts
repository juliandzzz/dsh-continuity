import { Context } from '@deepseek-ai/cordis'
import { describe, expect, it, vi } from 'vitest'
import { SessionId, type Session } from '@deepseek-ai/dsh-session'
import { createTestSession, TestSessionDataService } from '../fixtures/test-session.js'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import { createAssistantMessage, createUserMessage, type ToolCallId, type ToolSchema } from '@deepseek-ai/dsh-llm'
import type { ConnectionRpcHandler } from '@deepseek-ai/dsh-client-connection'
import * as HistoryNotes from '../../src/index.js'
import { loadNativeModule } from '../../src/native-engine.js'
import { resolveConfig, type PluginConfigInput } from '../../src/config.js'
import {
  EXTERNAL_EXTRACTION_SYSTEM_PROMPT,
  buildWindowExtractMessages,
  extractDailyCardFromSession,
  isGeminiModel,
  parseExtractedCard,
  parseLlmJsonObject,
  listSelectableModels,
  resolveModelRoute,
  DreamRunner,
  DreamScheduler,
  isDailyDreamDue,
  nextDailyOccurrence,
  ContinuityMemoryService,
  SUBMIT_DREAM_ACTION_TOOL,
  SUBMIT_MEMORY_UNITS_TOOL,
  VOYAGE_CREDENTIAL_REF,
  createContinuityRpcHandler,
  registerContinuityRpc,
  type LlmCatalogLike,
  type CredentialsServiceLike,
} from '../../src/memory/index.js'
import { tempRoot } from '../fixtures/temp-root.js'

const nativeModule = loadNativeModule()

function mockLlm(
  responder: (messages: readonly { role: string; content: unknown }[], purpose?: string) => string,
): LlmCatalogLike {
  return {
    listProviders: () => [{ id: 'mock-provider', name: 'Mock Provider' }],
    listModels: async provider =>
      provider === 'mock-provider'
        ? [
            { id: 'mock-fast', name: 'Mock Fast' },
            { id: 'mock-deep', name: 'Mock Deep' },
          ]
        : [],
    resolveModelInfo: async (_provider, model) =>
      model === 'mock-fast'
        ? {
            reasoning: {
              efforts: [
                { id: 'low', name: 'Low' },
                { id: 'high', name: 'High' },
              ],
              defaultEffort: 'high',
            },
          }
        : {},
    stream: opts => ({
      async *[Symbol.asyncIterator]() {
        if (opts.signal?.aborted) {
          const err = new Error('aborted')
          err.name = 'AbortError'
          throw err
        }
        const text = responder(opts.messages as readonly { role: string; content: unknown }[], opts.purpose)
        yield { type: 'text-delta', index: 0, text }
      },
    }),
  }
}

function makeSessionWithTurn(id: string): Session {
  const session = createTestSession(SessionId(id))
  session.append(
    'user/message',
    createUserMessage({
      content: [{ type: 'text', text: 'We decided to store all continuity data in continuity.db with WAL mode.' }],
      source: { kind: 'user' },
    }),
    { surfaceOp: 'append' },
  )
  session.append(
    'assistant/message',
    {
      turn: 1,
      step: 1,
      stream: [],
      message: createAssistantMessage({
        content: [
          { type: 'text', text: 'Confirmed: single SQLite WAL database continuity.db with component schema_meta.' },
        ],
        source: { provider: 'mock-provider', model: 'mock-fast' },
      }),
    },
    { surfaceOp: 'append' },
  )
  return session
}

describe('V2 single-call extractor', () => {
  it('parses skip and valid daily cards from JSON or fenced JSON', () => {
    expect(parseExtractedCard('{"skip": true}')).toEqual({ ok: true, card: null })
    expect(
      parseExtractedCard(
        '```json\n{"skip":false,"topic":"unified-db","title":"Unified DB","summary":"One continuity.db","facts":["continuity.db uses WAL mode"],"wikilinks":["sqlite"]}\n```',
      ),
    ).toEqual({
      ok: true,
      card: {
        topic: 'unified-db',
        title: 'Unified DB',
        summary: 'One continuity.db',
        facts: ['continuity.db uses WAL mode'],
        wikilinks: ['sqlite'],
      },
    })
  })

  it('repairs unescaped LaTeX/regex backslashes, raw newlines, and trailing commas in LLM JSON', () => {
    const raw =
      '{"op":"create","target_id":"digest/math/ring","title":"Ring of integers","body":"Check \\mathcal{O}_K, \\alpha, \\d+, \\_, and \\u{1F600}\nnext line",}'
    const parsed = parseLlmJsonObject(raw)
    expect(parsed.target_id).toBe('digest/math/ring')
    expect(parsed.body).toBe('Check \\mathcal{O}_K, \\alpha, \\d+, \\_, and \\u{1F600}\nnext line')

    const cardOutcome = parseExtractedCard(
      '{"skip":false,"topic":"ant-lean","title":"ANT Lean","summary":"Uses \\mathcal{O}_K","facts":["Verify \\mathbb{Q}(\\alpha) with \\d+"],"wikilinks":[]}',
    )
    expect(cardOutcome.ok).toBe(true)
    if (cardOutcome.ok) {
      expect(cardOutcome.card?.summary).toBe('Uses \\mathcal{O}_K')
      expect(cardOutcome.card?.facts).toEqual(['Verify \\mathbb{Q}(\\alpha) with \\d+'])
    }
  })

  it('appends one extraction prompt to the session surface with exact session request config for KV-cache prefix reuse', async () => {
    const session = makeSessionWithTurn('sess-extract-1')
    session.append('request/header', {
      header: {
        config: {
          provider: 'mock-provider',
          model: 'mock-fast',
          reasoningEffort: 'high' as never,
          maxTokens: 8192,
          temperature: 0.1,
          stop: ['END'],
        },
        tools: [{ name: 'read', description: 'Read file', parameters: { type: 'object' } }],
      },
      reason: 'initial',
    })
    let capturedOpts: Parameters<LlmCatalogLike['stream']>[0] | undefined
    const baseLlm = mockLlm(() =>
      JSON.stringify({
        skip: false,
        topic: 'unified-continuity-db',
        title: 'Unified continuity.db WAL Architecture',
        summary: 'All history and memory tables live in one SQLite WAL file.',
        facts: ['Consolidate notes.db and memory.db into continuity.db with WAL mode.'],
        wikilinks: ['sqlite'],
      }),
    )
    const llm: LlmCatalogLike = {
      ...baseLlm,
      stream: opts => {
        capturedOpts = opts
        return baseLlm.stream(opts)
      },
    }

    const outcome = await extractDailyCardFromSession({
      session,
      llm,
      language: 'en',
    })

    expect(outcome.ok).toBe(true)
    expect(outcome.ok && outcome.card?.topic).toBe('unified-continuity-db')
    // 2 surface messages + 1 trailing extraction instruction user message
    expect(capturedOpts?.messages.length).toBe(3)
    expect(capturedOpts?.purpose).toBe('memory-extract')
    expect(capturedOpts?.sessionId).toBe(session.id)
    expect(capturedOpts?.provider).toBe('mock-provider')
    expect(capturedOpts?.model).toBe('mock-fast')
    expect(capturedOpts?.reasoningEffort).toBe('high')
    expect(capturedOpts?.maxTokens).toBe(8192)
    expect(capturedOpts?.temperature).toBe(0.1)
    expect(capturedOpts?.stop).toEqual(['END'])
    expect(capturedOpts?.tools?.map(t => t.name)).toEqual(['read'])
  })

  it('skips post-turn memory extraction for Gemini models to avoid KV prefix cache invalidation', async () => {
    expect(isGeminiModel('gemini-4-neon')).toBe(true)
    expect(isGeminiModel('google/gemini-4-hydrogen')).toBe(true)
    expect(isGeminiModel('models/gemini-4-carbon')).toBe(true)
    expect(isGeminiModel('gpt-6.2-sol')).toBe(false)
    expect(isGeminiModel('claude-opus-5-5')).toBe(false)
    expect(isGeminiModel('deepseek-v4.1-flash')).toBe(false)

    const session = makeSessionWithTurn('sess-gemini-skip')
    session.append('request/header', {
      header: {
        config: { provider: 'google', model: 'gemini-4-neon' },
      },
      reason: 'initial',
    })
    const streamSpy = vi.fn()
    const llm: LlmCatalogLike = { stream: streamSpy as never }

    const outcome = await extractDailyCardFromSession({ session, llm, language: 'en' })
    expect(outcome).toEqual({ ok: true, card: null })
    expect(streamSpy).not.toHaveBeenCalled()

    const dir = await tempRoot('dsh-v2-gemini-skip-')
    const engine = new nativeModule!.NativeContinuityEngine(dir)
    const service = new ContinuityMemoryService({
      engine,
      getConfig: () => resolveConfig({ rootDir: dir, memory: { enabled: true, autoMemoryEnabled: true } }),
      getLlm: () => llm,
      getCredentials: () => undefined,
    })
    try {
      const turnEnd = session.append('turn/end', { turn: 1, reason: { kind: 'stop' } } as never)
      service.onTurnEnd(turnEnd, { session })
      await service.waitForPendingExtractions()
      expect(streamSpy).not.toHaveBeenCalled()
    } finally {
      await service.dispose()
    }
  })

  it('routes Gemini sessions to configured extractModel with current-window user, thinking, tool calls, tool results, and replies', async () => {
    const session = createTestSession(SessionId('sess-gemini-ext'))
    session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: '<system-reminder>Time sampled</system-reminder>' }],
        source: { kind: 'time-context' } as never,
      }),
      { surfaceOp: 'append' },
    )
    session.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'Investigate why Gemini prefix cache drops on s01.' }],
        source: { kind: 'user' },
      }),
      { surfaceOp: 'append' },
    )
    session.append(
      'assistant/message',
      {
        turn: 1,
        step: 1,
        stream: [],
        message: createAssistantMessage({
          content: [
            { type: 'reasoning', text: 'Thought summary: check post-turn memory extractor.' },
            { type: 'tool-call', id: 'call_1' as ToolCallId, name: 'read', arguments: '{"path":"extractor.ts"}' },
          ],
          source: { provider: 'google', model: 'gemini-4-neon', replayState: { opaque: 'secret' } },
        }),
      },
      { surfaceOp: 'append' },
    )
    session.append(
      'tool/result',
      {
        turn: 1,
        step: 1,
        message: {
          role: 'tool',
          source: { kind: 'tool', callId: 'call_1' as ToolCallId },
          toolCallId: 'call_1' as ToolCallId,
          content: [{ type: 'text', text: 'sessionId: session.id' }],
          isError: false,
        },
      } as never,
      { surfaceOp: 'append' },
    )
    session.append(
      'assistant/message',
      {
        turn: 1,
        step: 2,
        stream: [],
        message: createAssistantMessage({
          content: [
            { type: 'reasoning', text: 'Thought summary: confirmed root cause.' },
            { type: 'text', text: 'Root cause confirmed: post-turn branching invalidates Gemini KV cache.' },
          ],
          source: { provider: 'google', model: 'gemini-4-neon' },
        }),
      },
      { surfaceOp: 'append' },
    )
    session.append('request/header', {
      header: {
        config: { provider: 'google', model: 'gemini-4-neon', reasoningEffort: 'high' as never },
        tools: [{ name: 'read', description: 'Read file', parameters: { type: 'object' } }],
      },
      reason: 'initial',
    })

    let capturedOpts: Parameters<LlmCatalogLike['stream']>[0] | undefined
    const baseLlm = mockLlm(() =>
      JSON.stringify({
        skip: false,
        topic: 'gemini-extract-model',
        title: 'External Extract Model for Gemini',
        summary: 'Gemini sessions route memory extraction to extractModel.',
        facts: ['External extractModel receives projected window messages including thought summaries.'],
        wikilinks: ['prefix-cache'],
      }),
    )
    const llm: LlmCatalogLike = {
      ...baseLlm,
      stream: opts => {
        capturedOpts = opts
        return baseLlm.stream(opts)
      },
    }

    const outcome = await extractDailyCardFromSession({
      session,
      llm,
      extractModel: { provider: 'openai', model: 'gpt-6-luna', reasoningEffort: 'high' },
      language: 'en',
    })

    expect(outcome.ok).toBe(true)
    expect(outcome.ok && outcome.card?.topic).toBe('gemini-extract-model')
    expect(capturedOpts?.provider).toBe('openai')
    expect(capturedOpts?.model).toBe('gpt-6-luna')
    expect(capturedOpts?.reasoningEffort).toBe('high')
    expect(capturedOpts?.system).toBe(EXTERNAL_EXTRACTION_SYSTEM_PROMPT)
    expect(capturedOpts?.sessionId).toBe(`${session.id}:memory-extract`)
    expect(capturedOpts?.tools).toBeUndefined()
    expect(capturedOpts?.toolHistory).toBeUndefined()
    // 4 projected window messages (user, assistant tool-call+thinking, tool_result, assistant reply+thinking) + 1 extraction prompt
    expect(capturedOpts?.messages.length).toBe(5)
    const combinedText = capturedOpts!.messages
      .flatMap(m => m.content)
      .filter((b): b is { type: 'text'; text: string } => b.type === 'text')
      .map(b => b.text)
      .join('\n')
    expect(combinedText).toContain('Investigate why Gemini prefix cache drops on s01.')
    expect(combinedText).toContain('<thinking>\nThought summary: check post-turn memory extractor.\n</thinking>')
    expect(combinedText).toContain('<tool_call name="read" id="call_1">')
    expect(combinedText).toContain('<tool_result call_id="call_1">')
    expect(combinedText).toContain('Root cause confirmed: post-turn branching invalidates Gemini KV cache.')
    expect(combinedText).not.toContain('Time sampled')
    expect(JSON.stringify(capturedOpts?.messages)).not.toContain('opaque')

    // Appending turn 2 preserves exact earlier projected messages for prefix-cache reuse on extractModel.
    const prefixTurn1 = capturedOpts!.messages.slice(0, 4).map(m => m.content)
    session.append(
      'user/message',
      createUserMessage({ content: [{ type: 'text', text: 'Follow-up turn 2.' }], source: { kind: 'user' } }),
      { surfaceOp: 'append' },
    )
    const nextWindow = buildWindowExtractMessages(session, { provider: 'openai', model: 'gpt-6-luna' })
    expect(nextWindow.slice(0, 4).map(m => m.content)).toEqual(prefixTurn1)
    expect(nextWindow.length).toBe(5)
  })
})

describe('V2 DreamScheduler first-message daily trigger', () => {
  it('computes nextDailyOccurrence for later today vs tomorrow', () => {
    const morning = new Date(2026, 3, 18, 6, 30, 0, 0)
    const nextSameDay = nextDailyOccurrence(morning, '08:00')
    expect(nextSameDay.getFullYear()).toBe(2026)
    expect(nextSameDay.getMonth()).toBe(3)
    expect(nextSameDay.getDate()).toBe(18)
    expect(nextSameDay.getHours()).toBe(8)
    expect(nextSameDay.getMinutes()).toBe(0)

    const afternoon = new Date(2026, 3, 18, 15, 0, 0, 0)
    const nextTomorrow = nextDailyOccurrence(afternoon, '08:00')
    expect(nextTomorrow.getDate()).toBe(19)
    expect(nextTomorrow.getHours()).toBe(8)
  })

  it('detects daily Dream due only at or after dailyTime when no run completed since today trigger', () => {
    const beforeTarget = new Date(2026, 3, 18, 7, 59, 0, 0)
    expect(isDailyDreamDue(beforeTarget, '08:00', null)).toBe(false)

    const atTarget = new Date(2026, 3, 18, 8, 0, 0, 0)
    expect(isDailyDreamDue(atTarget, '08:00', null)).toBe(true)

    const afterTarget = new Date(2026, 3, 18, 11, 30, 0, 0)
    const yesterday = new Date(2026, 3, 17, 8, 5, 0, 0).toISOString()
    expect(isDailyDreamDue(afterTarget, '08:00', yesterday)).toBe(true)

    const alreadyRanToday = new Date(2026, 3, 18, 8, 2, 0, 0).toISOString()
    expect(isDailyDreamDue(afterTarget, '08:00', alreadyRanToday)).toBe(false)
  })

  it('triggers Dream on the first user message after dailyTime, never on start and at most once per day', () => {
    let now = new Date(2026, 3, 18, 7, 30, 0, 0)
    let lastDreamAt: string | null = null
    let unconsolidated = 2
    const trigger = vi.fn(() => {
      lastDreamAt = now.toISOString()
    })
    const scheduler = new DreamScheduler({
      getSettings: () => ({
        dailyEnabled: true,
        dailyTime: '08:00',
        domainConcurrency: 4,
        requestsPerMinute: 60,
        clusterEps: 0.85,
        defaultBatchSize: 25,
        maxUnits: 5,
      }),
      getLastDreamAt: () => lastDreamAt,
      getUnconsolidatedCount: () => unconsolidated,
      triggerDream: trigger,
      now: () => now,
    })
    scheduler.start()
    expect(trigger).not.toHaveBeenCalled()
    expect(scheduler.getStatus().readyOnNextMessage).toBe(false)

    expect(scheduler.onUserMessage()).toBe(false)
    expect(trigger).not.toHaveBeenCalled()

    now = new Date(2026, 3, 18, 8, 5, 0, 0)
    expect(scheduler.getStatus().readyOnNextMessage).toBe(true)
    expect(scheduler.onUserMessage()).toBe(true)
    expect(trigger).toHaveBeenCalledTimes(1)

    now = new Date(2026, 3, 18, 9, 0, 0, 0)
    expect(scheduler.getStatus().readyOnNextMessage).toBe(false)
    expect(scheduler.onUserMessage()).toBe(false)
    expect(trigger).toHaveBeenCalledTimes(1)

    now = new Date(2026, 3, 19, 8, 10, 0, 0)
    unconsolidated = 0
    expect(scheduler.onUserMessage()).toBe(false)
    unconsolidated = 1
    expect(scheduler.onUserMessage()).toBe(true)
    expect(trigger).toHaveBeenCalledTimes(2)
    scheduler.stop()
  })

  it('never falls back to an arbitrary catalog provider when route and fallback are absent', () => {
    expect(resolveModelRoute({})).toBeUndefined()
    expect(resolveModelRoute({}, { provider: 'google', model: 'gemini-4-neon' })).toEqual({
      provider: 'google',
      model: 'gemini-4-neon',
    })
  })
})

describe.skipIf(!nativeModule)('V2 unified continuity.db + DreamRunner + ContinuityMemoryService + RPC', () => {
  it('runs Dream consolidation end-to-end, persists report in runtime_state, and serves RPC with owner auth', async () => {
    const dir = await tempRoot('dsh-v2-pipeline-')
    const engine = new nativeModule!.NativeContinuityEngine(dir)
    let currentConfigInput: PluginConfigInput = {
      rootDir: dir,
      memory: {
        enabled: true,
        autoMemoryEnabled: true,
        dreamModel: { provider: 'mock-provider', model: 'mock-deep' },
      },
    }

    const credsStore = new Map<string, string>()
    const credentials: CredentialsServiceLike = {
      resolve: async ref => {
        const v = credsStore.get(ref)
        return v ? { value: v, source: 'test-store' } : undefined
      },
      describe: async ref => ({
        configured: credsStore.has(ref),
        ...(credsStore.has(ref) ? { source: 'test-store' } : {}),
        writable: true,
      }),
      set: async (ref, value) => {
        credsStore.set(ref, value)
      },
      unset: async ref => {
        credsStore.delete(ref)
      },
    }

    let dreamLlmCalls = 0
    const llm = mockLlm((messages, purpose) => {
      if (purpose === 'memory-dream') {
        dreamLlmCalls++
        const text = JSON.stringify(messages)
        if (text.includes('Domain cluster:')) {
          return JSON.stringify({
            units: [
              {
                name: 'unified-sqlite-wal',
                bucket: 'wiki',
                summary: 'continuity.db stores history and memory together in WAL mode.',
                source_daily_ids: ['daily-2026-04-18-a'],
                supersedes: [],
              },
            ],
          })
        }
        return JSON.stringify({
          op: 'create',
          target_id: 'digest/wiki/unified-sqlite-wal',
          title: 'Unified SQLite WAL',
          category: 'architecture',
          summary: 'continuity.db unifies history and memory in WAL mode.',
          body: '## Architecture\n`continuity.db` stores history and memory tables in one SQLite WAL file.',
          rationale: 'New durable architectural decision.',
          source_daily_ids: ['daily-2026-04-18-a'],
        })
      }
      return JSON.stringify({ skip: true })
    })

    const service = new ContinuityMemoryService({
      engine,
      getConfig: () => resolveConfig(currentConfigInput),
      getLlm: () => llm,
      getCredentials: () => credentials,
    })

    try {
      await service.start()
      await service.putNote({
        id: 'daily-2026-04-18-a',
        title: 'Daily: Unified DB decision',
        body: 'We unified notes.db and memory.db into continuity.db with WAL mode.',
        category: 'daily',
        metadata: JSON.stringify({ domain: 'architecture', tags: ['sqlite'] }),
      })

      const rpc = createContinuityRpcHandler({
        service,
        getConfig: () => resolveConfig(currentConfigInput),
        updateConfig: async patch => {
          currentConfigInput = { ...currentConfigInput, ...patch } as PluginConfigInput
          return resolveConfig(currentConfigInput)
        },
      })
      const signal = new AbortController().signal
      const owner = { principal: { kind: 'owner' } }
      const guest = { principal: { kind: 'guest' } }

      // Non-owner is strictly forbidden.
      const denied = await rpc('status.get', {}, signal, guest)
      expect(denied.ok).toBe(false)
      if (!denied.ok) expect(denied.error.code).toBe('FORBIDDEN')

      // Status reflects unconsolidated daily note.
      const statusBefore = await rpc('status.get', {}, signal, owner)
      expect(statusBefore.ok).toBe(true)
      if (!statusBefore.ok) throw new Error('expected ok status')
      expect(
        (statusBefore.value as { health: { unconsolidatedDailyCount: number } }).health.unconsolidatedDailyCount,
      ).toBe(1)

      // Trigger Dream consolidation via service and wait for completion.
      const { promise } = service.startDream()
      const report = await promise
      expect(report.cancelled).toBe(false)
      expect(report.writtenNoteIds).toContain('digest/wiki/unified-sqlite-wal')
      expect(report.consolidatedDailyIds).toContain('daily-2026-04-18-a')
      expect(dreamLlmCalls).toBe(2)

      // Digest note is searchable, browseable via views, and appears in awareness.
      const searchRes = await service.search('Unified SQLite WAL', 5)
      expect(searchRes.hits.some(h => h.id === 'digest/wiki/unified-sqlite-wal')).toBe(true)
      expect(service.listViews().map(v => v.name)).toContain('architecture')
      expect(service.getView('architecture')?.markdown).toContain('Unified SQLite WAL')
      expect(service.getAwareness().total_digests).toBeGreaterThanOrEqual(1)

      // Credentials set/clear flow works through RPC.
      const setRes = await rpc('credentials.voyage.set', { apiKey: 'pa-test-key' }, signal, owner)
      expect(setRes.ok).toBe(true)
      if (setRes.ok) expect((setRes.value as { voyage: { configured: boolean } }).voyage.configured).toBe(true)

      const clearRes = await rpc('credentials.voyage.clear', {}, signal, owner)
      expect(clearRes.ok).toBe(true)
      if (clearRes.ok) expect((clearRes.value as { voyage: { configured: boolean } }).voyage.configured).toBe(false)

      // History reset via RPC preserves memory notes.
      await engine.recordHistoryItems('scope-1', 20000, [
        { seq: 0, createdAt: 100, itemType: 'user/message', content: 'ephemeral history' },
      ])
      expect(engine.indexStatus().items).toBe(1)
      const resetRes = await rpc('maintenance.rebuildHistory', {}, signal, owner)
      expect(resetRes.ok).toBe(true)
      expect(engine.indexStatus().items).toBe(0)
      expect(engine.getNote('digest/wiki/unified-sqlite-wal')?.title).toBe('Unified SQLite WAL')
    } finally {
      await service.dispose()
    }
  })

  it('completes config.update cleanly without touching a closed engine when saving settings reloads the plugin', async () => {
    if (!nativeModule) return
    const dir = await tempRoot('continuity-reload-')
    const engine = new nativeModule.NativeContinuityEngine(dir)
    const lastDreamAt = '2026-04-18T08:05:00.000Z'
    engine.setRuntimeState('last_dream_at', lastDreamAt)
    const cfg = resolveConfig({ rootDir: dir, dream: { dailyEnabled: false, dailyTime: '08:00' } })
    const service = new ContinuityMemoryService({
      engine,
      getConfig: () => cfg,
      getLlm: () => undefined,
      getCredentials: () => undefined,
    })
    try {
      const rpc = createContinuityRpcHandler({
        service,
        getConfig: () => cfg,
        updateConfig: async patch => {
          // Simulate Cordis/ConfigEditor restarting the plugin fiber during editor.edit(),
          // which disposes the old service and closes its NativeContinuityEngine before resolving.
          await service.dispose()
          return resolveConfig({ rootDir: dir, ...patch })
        },
      })
      const owner = { principal: { kind: 'owner' } }
      const res = await rpc(
        'config.update',
        { patch: { dream: { dailyEnabled: true, dailyTime: '09:30' } } },
        new AbortController().signal,
        owner,
      )
      expect(res.ok).toBe(true)
      if (!res.ok) throw new Error('expected ok config.update')
      const value = res.value as {
        config: ReturnType<typeof resolveConfig>
        scheduleStatus: { enabled: boolean; dailyTime: string; lastRunAt?: string }
      }
      expect(value.config.dream.dailyEnabled).toBe(true)
      expect(value.config.dream.dailyTime).toBe('09:30')
      expect(value.scheduleStatus.enabled).toBe(true)
      expect(value.scheduleStatus.dailyTime).toBe('09:30')
      expect(value.scheduleStatus.lastRunAt).toBe(lastDreamAt)
    } finally {
      await service.dispose()
    }
  })

  it('resolves model names and reasoning efforts via ctx.llm.resolveModelInfo and isolates failures', async () => {
    const llm: LlmCatalogLike = {
      listProviders: () => [
        { id: 'openai', name: 'OpenAI' },
        { id: 'broken', name: 'Broken Provider' },
        { id: 'empty', name: 'Empty Provider' },
      ],
      listModels: async provider => {
        if (provider === 'broken') throw new Error('provider unreachable')
        if (provider === 'empty') return []
        return [
          { id: 'gpt-6-luna', name: 'GPT-6 Luna' },
          { id: 'plain-model', name: 'Plain Model' },
          { id: 'flaky-meta', name: 'Flaky Meta' },
        ]
      },
      resolveModelInfo: async (_provider, model) => {
        if (model === 'gpt-6-luna') {
          return {
            reasoning: {
              efforts: [
                { id: 'minimal', name: 'Minimal' },
                { id: 'low', name: 'Low' },
                { id: 'medium', name: 'Medium' },
                { id: 'high', name: 'High' },
                { id: 'xhigh', name: 'XHigh' },
                { id: 'max', name: 'Max' },
              ],
              defaultEffort: 'high',
            },
          }
        }
        if (model === 'flaky-meta') throw new Error('metadata lookup failed')
        return {}
      },
      stream: () => {
        throw new Error('not called')
      },
    }

    const providers = await listSelectableModels(llm)
    expect(providers).toEqual([
      {
        id: 'openai',
        name: 'OpenAI',
        models: [
          {
            id: 'gpt-6-luna',
            name: 'GPT-6 Luna',
            reasoningEfforts: ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'],
            defaultReasoningEffort: 'high',
          },
          {
            id: 'plain-model',
            name: 'Plain Model',
            reasoningEfforts: [],
          },
          {
            id: 'flaky-meta',
            name: 'Flaky Meta',
            reasoningEfforts: [],
          },
        ],
      },
    ])
  })

  it('supports cancelling an in-flight DreamRunner via AbortController', async () => {
    const dir = await tempRoot('dsh-v2-dream-cancel-')
    const engine = new nativeModule!.NativeContinuityEngine(dir)
    try {
      await engine.putNote(
        'daily-cancel-1',
        'Pending Daily',
        'Something to consolidate before cancellation.',
        'daily',
        null,
      )

      let startedResolve: (() => void) | undefined
      const started = new Promise<void>(r => {
        startedResolve = r
      })

      const slowLlm: LlmCatalogLike = {
        listProviders: () => [{ id: 'slow', name: 'Slow' }],
        listModels: async () => [{ id: 'slow-1', name: 'Slow 1' }],
        stream: opts => ({
          async *[Symbol.asyncIterator]() {
            startedResolve?.()
            await new Promise<void>((_resolve, reject) => {
              opts.signal?.addEventListener('abort', () => {
                const err = new Error('aborted')
                err.name = 'AbortError'
                reject(err)
              })
            })
            yield { type: 'text-delta', index: 0, text: '' }
          },
        }),
      }

      const cfg = resolveConfig({ rootDir: dir, memory: { dreamModel: { provider: 'slow', model: 'slow-1' } } })
      const runner = new DreamRunner({
        engine,
        getDreamSettings: () => cfg.dream,
        getDreamModel: () => cfg.dreamModel,
        getLanguage: () => cfg.memoryLanguage,
        getLlm: () => slowLlm,
      })

      const { promise } = runner.start()
      await started
      expect(runner.isRunning()).toBe(true)
      expect(runner.cancel()).toBe(true)
      const report = await promise
      expect(report.cancelled).toBe(true)
      expect(runner.isRunning()).toBe(false)
    } finally {
      engine.close()
    }
  })

  it('executes Dream via structured tool calls and preserves LaTeX backslashes verbatim', async () => {
    if (!nativeModule) return
    const dir = await tempRoot('dsh-v2-dream-toolcall-')
    const engine = new nativeModule.NativeContinuityEngine(dir)
    try {
      await engine.putNote(
        'daily-latex-1',
        'Gradient Update Invariant',
        'Derived $\\theta_{t+1} = \\theta_t - \\eta \\nabla \\mathcal{L}(\\theta_t)$ with step $\\frac{1}{2}$.',
        'daily',
        JSON.stringify({ domain: 'math', tags: ['optimization'] }),
      )

      const seenTools: (readonly ToolSchema[] | undefined)[] = []
      let callIndex = 0
      const toolLlm: LlmCatalogLike = {
        listProviders: () => [{ id: 'mock', name: 'Mock' }],
        listModels: async () => [{ id: 'mock-tool', name: 'Mock Tool' }],
        stream: opts => {
          seenTools.push(opts.tools)
          const n = ++callIndex
          return {
            async *[Symbol.asyncIterator]() {
              if (n === 1) {
                const args = JSON.stringify({
                  units: [
                    {
                      name: 'gradient-descent-invariant',
                      bucket: 'wiki',
                      summary: 'Update rule $\\theta_{t+1} = \\theta_t - \\eta \\nabla \\mathcal{L}$',
                      source_daily_ids: ['daily-latex-1'],
                      supersedes: [],
                    },
                  ],
                })
                const id = 'call-units-1' as ToolCallId
                yield { type: 'block-start', index: 0, blockType: 'tool-call' }
                yield {
                  type: 'tool-call-delta',
                  index: 0,
                  id,
                  name: SUBMIT_MEMORY_UNITS_TOOL.name,
                  argumentsDelta: args,
                }
                yield {
                  type: 'block-end',
                  index: 0,
                  block: { type: 'tool-call', id, name: SUBMIT_MEMORY_UNITS_TOOL.name, arguments: args },
                }
                yield { type: 'finish', reason: { kind: 'tool-calls' } }
              } else {
                const args = JSON.stringify({
                  op: 'create',
                  target_id: 'digest/math/gradient-descent',
                  title: 'Gradient Descent Invariant',
                  body: '## Summary\nUses $\\frac{1}{2}$ factor and $\\nabla \\mathcal{L}(\\theta_t)$.',
                  rationale: 'Durable mathematical formula.',
                  supersedes: [],
                })
                const id = 'call-action-1' as ToolCallId
                yield { type: 'block-start', index: 0, blockType: 'tool-call' }
                yield {
                  type: 'tool-call-delta',
                  index: 0,
                  id,
                  name: SUBMIT_DREAM_ACTION_TOOL.name,
                  argumentsDelta: args,
                }
                yield {
                  type: 'block-end',
                  index: 0,
                  block: { type: 'tool-call', id, name: SUBMIT_DREAM_ACTION_TOOL.name, arguments: args },
                }
                yield { type: 'finish', reason: { kind: 'tool-calls' } }
              }
            },
          }
        },
      }

      const cfg = resolveConfig({ rootDir: dir, memory: { dreamModel: { provider: 'mock', model: 'mock-tool' } } })
      const runner = new DreamRunner({
        engine,
        getDreamSettings: () => cfg.dream,
        getDreamModel: () => cfg.dreamModel,
        getLanguage: () => cfg.memoryLanguage,
        getLlm: () => toolLlm,
      })

      const report = await runner.start().promise
      expect(report.errors).toEqual([])
      expect(report.writtenNoteIds).toEqual(['digest/math/gradient-descent'])
      expect(seenTools[0]?.[0]?.name).toBe(SUBMIT_MEMORY_UNITS_TOOL.name)
      expect(seenTools[1]?.[0]?.name).toBe(SUBMIT_DREAM_ACTION_TOOL.name)
      const saved = engine.getNote('digest/math/gradient-descent')
      expect(saved?.body).toContain('$\\frac{1}{2}$')
      expect(saved?.body).toContain('$\\nabla \\mathcal{L}(\\theta_t)$')
    } finally {
      engine.close()
    }
  })
})

describe('registerContinuityRpc lifecycle', () => {
  it('waits for both connection and webServer before registering /continuity', async () => {
    const ctx = new Context()
    const handled: string[] = []
    ctx.provide(
      'connection' as never,
      {
        rpc: {
          handle: (channel: string) => {
            if (!ctx.get('webServer' as never)) throw new Error('connection: RPC channels require a WebServer')
            handled.push(channel)
            return () => {}
          },
        },
      } as never,
    )

    registerContinuityRpc(ctx, {
      service: {} as unknown as ContinuityMemoryService,
      getConfig: () => resolveConfig({}),
      updateConfig: async () => resolveConfig({}),
    })

    // No WebServer yet: must not throw or register.
    await Promise.resolve()
    expect(handled).toEqual([])

    // Once WebServer mounts, /continuity registers cleanly.
    ctx.provide('webServer' as never, {} as never)
    await new Promise(resolve => setTimeout(resolve, 10))
    expect(handled).toEqual(['/continuity'])
  })

  it('persists config.update via ctx.settings.update and re-syncs Voyage key on credentials/reference-updated', async () => {
    if (!nativeModule) return
    const dir = await tempRoot('dsh-v2-settings-creds-')
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)

    let registeredHandler: ConnectionRpcHandler | undefined
    ctx.provide('webServer', {} as never)
    ctx.provide('connection', {
      rpc: {
        handle: (_channel: string, handler: ConnectionRpcHandler) => {
          registeredHandler = handler
          return async () => {}
        },
      },
    } as never)

    const settingsUpdates: { ns: string; patch: object }[] = []
    let liveDailyEnabled = false
    let liveDailyTime = '08:00'
    ctx.provide('settings', {
      update: async (ns: string, patch: { dream?: { dailyEnabled?: boolean; dailyTime?: string } }) => {
        settingsUpdates.push({ ns, patch })
        if (patch.dream?.dailyEnabled !== undefined) liveDailyEnabled = patch.dream.dailyEnabled
        if (patch.dream?.dailyTime !== undefined) liveDailyTime = patch.dream.dailyTime
      },
    } as never)

    let currentVoyageKey: string | undefined
    ctx.provide('credentials', {
      resolve: async (ref: string) =>
        ref === VOYAGE_CREDENTIAL_REF && currentVoyageKey ? { value: currentVoyageKey, source: 'test' } : undefined,
      describe: async (ref: string) => ({
        configured: ref === VOYAGE_CREDENTIAL_REF && Boolean(currentVoyageKey),
        source: currentVoyageKey ? 'test' : undefined,
        writable: true,
      }),
    } as never)

    const engine = new nativeModule.NativeContinuityEngine(dir)
    const setKeySpy = vi.spyOn(engine, 'setVoyageApiKey')
    try {
      const fiber = ctx.plugin({
        name: 'dsh-continuity-test',
        inject: HistoryNotes.inject,
        apply: async (pluginCtx: Context) => {
          pluginCtx.fiber.entry = { options: { id: 'dsh-continuity' } } as never
          await HistoryNotes.apply(
            pluginCtx,
            {
              rootDir: dir,
              dream: {
                dailyEnabled: { get: () => liveDailyEnabled } as unknown as boolean,
                dailyTime: { get: () => liveDailyTime } as unknown as string,
              },
            },
            engine,
          )
        },
      })
      await fiber.await()
      await vi.waitFor(() => expect(registeredHandler).toBeDefined())

      const res = await registeredHandler!(
        'config.update',
        { patch: { dream: { dailyEnabled: true, dailyTime: '11:45' } } },
        new AbortController().signal,
        { principal: { kind: 'owner' } } as never,
      )
      expect(res.ok).toBe(true)
      expect(settingsUpdates).toEqual([
        { ns: 'dsh-continuity', patch: { dream: { dailyEnabled: true, dailyTime: '11:45' } } },
      ])
      if (res.ok) {
        expect(res.value).toMatchObject({
          config: { dream: { dailyEnabled: true, dailyTime: '11:45' } },
          scheduleStatus: { enabled: true, dailyTime: '11:45' },
        })
      }

      currentVoyageKey = 'pa-live-updated-key'
      ctx.emit('credentials/reference-updated', VOYAGE_CREDENTIAL_REF)
      await vi.waitFor(() => expect(setKeySpy).toHaveBeenCalledWith('pa-live-updated-key'))
      await fiber.dispose()
    } finally {
      engine.close()
    }
  })
})
