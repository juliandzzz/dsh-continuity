import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import vm from 'node:vm'
import { describe, expect, it, vi } from 'vitest'
import { resolveDreamRunStateKey } from '../../src/client/dream-tab.js'
import { createContinuityClientPlugin, CONTINUITY_PANEL_ID } from '../../src/client/index.js'
import {
  CLIENT_LOCALES,
  CONTINUITY_LOCALE_NS,
  type ContinuityLocaleKey,
  type SupportedLocale,
} from '../../src/client/locales.js'
import { formatMigrationSummary, formatRepairSummary } from '../../src/client/maintenance-section.js'
import { createContinuityUi } from '../../src/client/panels.js'
import { createContinuityRpcClient } from '../../src/client/rpc.js'
import { parseMemoryLanguage } from '../../src/client/settings-tab.js'
import type { ClientContextLike, ReactRuntimeLike, StatusPayloadDto } from '../../src/client/types.js'
import { createUiPrimitives } from '../../src/client/ui-primitives.js'

const PROJECT_ROOT = resolve(import.meta.dirname, '../..')
const CLIENT_BUNDLE = join(PROJECT_ROOT, 'lib/client.js')

type FakeNode = { type: unknown; props: Record<string, unknown> | null; children: unknown[] }

function makeFakeReact(): ReactRuntimeLike {
  return {
    createElement: (type: unknown, props?: unknown, ...children: unknown[]) => ({ type, props, children }),
    useState: initial => [typeof initial === 'function' ? (initial as () => never)() : initial, vi.fn()],
    useEffect: () => {},
    useCallback: fn => fn,
    useRef: initial => ({ current: initial }),
  }
}

function expandTree(node: unknown): unknown {
  if (!node || typeof node !== 'object') return node
  if (Array.isArray(node)) return node.map(expandTree)
  const el = node as FakeNode
  if (typeof el.type === 'function') {
    const rendered = (el.type as (props: Record<string, unknown>) => unknown)(el.props ?? {})
    return expandTree(rendered)
  }
  return { ...el, children: (el.children ?? []).map(expandTree) }
}

function findByClass(node: unknown, cls: string, acc: FakeNode[] = []): FakeNode[] {
  if (!node || typeof node !== 'object') return acc
  if (Array.isArray(node)) {
    for (const item of node) findByClass(item, cls, acc)
    return acc
  }
  const el = node as FakeNode
  if (typeof el.props?.className === 'string' && el.props.className.split(' ').includes(cls)) acc.push(el)
  for (const child of el.children ?? []) findByClass(child, cls, acc)
  return acc
}

function findByTag(node: unknown, tag: string, acc: FakeNode[] = []): FakeNode[] {
  if (!node || typeof node !== 'object') return acc
  if (Array.isArray(node)) {
    for (const item of node) findByTag(item, tag, acc)
    return acc
  }
  const el = node as FakeNode
  if (el.type === tag) acc.push(el)
  for (const child of el.children ?? []) findByTag(child, tag, acc)
  return acc
}

function textOf(node: unknown): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (!node || typeof node !== 'object') return ''
  if (Array.isArray(node)) return node.map(textOf).join('')
  return ((node as FakeNode).children ?? []).map(textOf).join('')
}

describe('V2 DSH WebUI Client plugin', () => {
  it('provides typed, complete locale dictionaries including saving and without dead/leaked keys', () => {
    const expectedLocales: readonly SupportedLocale[] = ['de', 'en', 'es', 'fr', 'ja', 'pt', 'ru', 'zh']
    const enKeys = (Object.keys(CLIENT_LOCALES.en) as ContinuityLocaleKey[]).sort()
    expect(enKeys.length).toBeGreaterThan(40)
    expect(enKeys).toContain('saving')
    expect(enKeys).not.toContain('kpiNextRun')
    for (const lang of expectedLocales) {
      const dict = CLIENT_LOCALES[lang]
      expect(Object.keys(dict).sort()).toEqual(enKeys)
      expect(dict.saving.trim().length).toBeGreaterThan(0)
      expect(dict.concurrencyLabel).not.toContain('Dream')
      expect(dict.rpmLabel).not.toContain('Dream')
    }
  })

  it('dispatches typed RPC calls over /continuity, preserves batchSize 0, and surfaces errors', async () => {
    const calls: { channel: string; endpoint: string; payload: unknown }[] = []
    const client = createContinuityRpcClient(() => ({
      call: async (channel, endpoint, payload) => {
        calls.push({ channel, endpoint, payload })
        if (endpoint === 'dream.run') return { ok: true, value: { runId: 'run-1' } }
        if (endpoint === 'maintenance.migrateEmbeddings') {
          return {
            ok: true,
            value: {
              stats: { totalNotes: 0, newlyEmbedded: 0, batchesSent: 0, elapsedMs: 1 },
              health: {
                dbPath: '/tmp/continuity.db',
                dbSizeBytes: 0,
                denseConfigured: true,
                history: { items: 0, orphan_calls: 0, dangling_result_seq: 0, orphan_locators: 0 },
              },
            },
          }
        }
        return { ok: false, error: { code: 'FORBIDDEN', message: 'owner only' } }
      },
    }))

    expect(await client.runDream({ batchSize: 10 })).toEqual({ runId: 'run-1' })
    expect(calls[0]).toEqual({ channel: '/continuity', endpoint: 'dream.run', payload: { batchSize: 10 } })
    await client.migrateEmbeddings(0)
    expect(calls[1]).toEqual({
      channel: '/continuity',
      endpoint: 'maintenance.migrateEmbeddings',
      payload: { batchSize: 0 },
    })
    await client.migrateEmbeddings()
    expect(calls[2]).toEqual({ channel: '/continuity', endpoint: 'maintenance.migrateEmbeddings', payload: {} })
    await expect(client.getStatus()).rejects.toThrow('owner only')
  })

  it('uses separate RPCs for starting, observing, and stopping a run', async () => {
    const call = vi.fn(async (_channel: string, endpoint: string) => ({
      ok: true as const,
      value:
        endpoint === 'dream.run'
          ? { runId: 'run-1' }
          : endpoint === 'dream.cancel'
            ? { cancelled: true }
            : { dreamStatus: { runId: 'run-1', running: true } },
    }))
    const client = createContinuityRpcClient(() => ({ call }))
    await expect(client.runDream({})).resolves.toEqual({ runId: 'run-1' })
    expect(call.mock.calls).toEqual([['/continuity', 'dream.run', {}]])
    const observer = createContinuityRpcClient(() => ({ call }))
    await expect(observer.getDreamStatus()).resolves.toMatchObject({ dreamStatus: { runId: 'run-1', running: true } })
    await expect(observer.cancelDream()).resolves.toEqual({ cancelled: true })
    expect(call.mock.calls.slice(1)).toEqual([
      ['/continuity', 'dream.status', {}],
      ['/continuity', 'dream.cancel', {}],
    ])
  })

  it('registers sidebar.panellist and main slots cleanly via createContinuityClientPlugin', () => {
    const registeredSlots: Record<string, unknown>[] = []
    const registeredLocales: string[] = []
    const ctx: ClientContextLike = {
      connection: {
        rpc: {
          call: async () => ({ ok: true, value: {} }),
        },
      },
      locale: {
        register: ns => {
          registeredLocales.push(ns)
          return () => {}
        },
        bind: ns => key => `${ns}:${key}`,
      },
      slots: {
        inject: (_name, cb) => {
          cb()
          return () => {}
        },
        register: (opts, component) => {
          registeredSlots.push({ ...opts, component })
          return () => {}
        },
      },
      effect: cb => {
        cb()
      },
    }

    const plugin = createContinuityClientPlugin(makeFakeReact())
    expect(plugin.inject).toEqual(['slots', 'locale', 'connection'])
    plugin.apply(ctx)

    expect(registeredLocales).toEqual([CONTINUITY_LOCALE_NS])
    expect(registeredSlots.some(s => s.name === 'main' && s.key === CONTINUITY_PANEL_ID)).toBe(true)
    expect(registeredSlots.some(s => s.name === 'sidebar.panellist' && s.id === CONTINUITY_PANEL_ID)).toBe(true)
  })

  it('enables ModelRoutePicker reasoning effort dropdown when model exposes efforts', () => {
    const { ModelRoutePicker } = createContinuityUi(makeFakeReact())
    const onChange = vi.fn()
    const providers = [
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
          { id: 'plain-model', name: 'Plain Model', reasoningEfforts: [] },
        ],
      },
    ]

    const tree = ModelRoutePicker({
      title: 'Model for organizing notes',
      emptyLabel: 'Default',
      providers,
      value: { provider: 'openai', model: 'gpt-6-luna' },
      onChange,
      t: key => (key === 'effortDefault' ? 'Default' : key),
    })
    const selects = findByTag(tree, 'select')
    expect(selects).toHaveLength(3)
    const effortSelect = selects[2]!
    expect(effortSelect.props?.disabled).toBe(false)
    const options = effortSelect.children as FakeNode[]
    expect(options.map(o => o.props?.value)).toEqual(['', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'])
    expect(options[0]?.children).toEqual(['Default (high)'])

    const handleEffortChange = effortSelect.props?.onChange as (e: { target: { value: string } }) => void
    handleEffortChange({ target: { value: 'xhigh' } })
    expect(onChange).toHaveBeenCalledWith({ provider: 'openai', model: 'gpt-6-luna', reasoningEffort: 'xhigh' })

    const plainTree = ModelRoutePicker({
      title: 'Model for organizing notes',
      emptyLabel: 'Default',
      providers,
      value: { provider: 'openai', model: 'plain-model' },
      onChange: vi.fn(),
      t: key => (key === 'effortDefault' ? 'Default' : key),
    })
    expect(findByTag(plainTree, 'select')[2]?.props?.disabled).toBe(true)
  })

  it('surfaces Dream run errors in exactly one ErrorBox inside the top status card', () => {
    const statusPayload: StatusPayloadDto = {
      health: {
        dbPath: '/tmp/continuity.db',
        dbSizeBytes: 1024,
        denseConfigured: false,
        history: {
          items: 0,
          orphan_calls: 0,
          dangling_result_seq: 0,
          orphan_locators: 0,
        },
      },
      voyage: { configured: false, writable: true },
      dreamStatus: {
        running: false,
        phase: 'idle',
        completedPackages: 1,
        totalPackages: 1,
        lastError: 'math-pkg/proof-unit: Bad escaped character in JSON',
        lastReport: {
          finishedAt: '2026-11-29T19:53:08.000Z',
          model: 'openai:gpt-6-luna',
          scannedDailyCount: 5,
          packagesProcessed: 1,
          unitsExtracted: 2,
          actionsExecuted: 1,
          actionsFailed: 0,
          writtenNoteIds: ['digest/wiki/a'],
          errors: ['math-pkg/proof-unit: Bad escaped character in JSON'],
          cancelled: false,
        },
      },
      scheduleStatus: { enabled: false, readyOnNextMessage: false },
      config: {
        memoryLanguage: 'en',
        memorySearchLimit: 5,
        memoryAutoMemoryEnabled: true,
        dreamModel: {},
        extractModel: {},
        retrieval: { rerank: false, denseMinSimilarity: 0.4 },
        dream: {
          dailyEnabled: false,
          dailyTime: '08:00',
          domainConcurrency: 4,
          requestsPerMinute: 60,
          defaultBatchSize: 25,
          maxUnits: 5,
        },
      },
    }

    let stateIdx = 0
    const react: ReactRuntimeLike = {
      ...makeFakeReact(),
      useState: initial => {
        const idx = stateIdx++
        const val = idx === 1 ? statusPayload : typeof initial === 'function' ? (initial as () => never)() : initial
        return [val, vi.fn()] as [never, never]
      },
    }
    const { ContinuityPage } = createContinuityUi(react)
    const tree = expandTree(
      ContinuityPage({
        rpc: createContinuityRpcClient(() => ({ call: async () => ({ ok: true, value: {} }) })),
        t: key => key,
      }),
    )
    const cards = findByClass(tree, 'ln-card')
    expect(cards.length).toBeGreaterThan(0)
    const allErrors = findByClass(tree, 'ln-error-box')
    expect(allErrors).toHaveLength(1)
    const topCardErrors = findByClass(cards[0], 'ln-error-box')
    expect(topCardErrors).toHaveLength(1)
    expect(textOf(topCardErrors[0])).toContain('reportErrors (1)')
    expect(textOf(topCardErrors[0])).toContain('math-pkg/proof-unit: Bad escaped character in JSON')
  })

  it('resolves Dream run state keys cleanly and formats localized maintenance summaries', () => {
    expect(
      resolveDreamRunStateKey({
        dreamStatusUnavailable: true,
        starting: true,
        stopping: true,
        dream: undefined,
      }),
    ).toBe('dreamStatusUnavailable')
    expect(
      resolveDreamRunStateKey({
        dreamStatusUnavailable: false,
        starting: false,
        stopping: true,
        dream: { running: true, phase: 'extracting', completedPackages: 0, totalPackages: 2 },
      }),
    ).toBe('dreamStopping')
    expect(
      resolveDreamRunStateKey({
        dreamStatusUnavailable: false,
        starting: false,
        stopping: false,
        dream: { running: false, phase: 'idle', completedPackages: 0, totalPackages: 0 },
      }),
    ).toBe('stateIdle')

    const t = (key: ContinuityLocaleKey) => CLIENT_LOCALES.en[key]
    const repairText = formatRepairSummary({ orphan_calls: 1, dangling_result_seq: 2, orphan_locators: 3 }, t)
    expect(repairText).toBe('Orphan calls: 1 · Dangling results: 2 · Orphan locators: 3')
    expect(repairText).not.toContain('orphan_calls')
    const migrateText = formatMigrationSummary({ totalNotes: 10, newlyEmbedded: 4, batchesSent: 2, elapsedMs: 120 }, t)
    expect(migrateText).toBe('Total notes: 10 · Newly embedded: 4 · Batches: 2 · Elapsed: 120 ms')
    expect(migrateText).not.toContain('totalNotes')

    expect(parseMemoryLanguage('en')).toBe('en')
    expect(parseMemoryLanguage('zh')).toBe('zh')
    expect(parseMemoryLanguage('none')).toBe('none')
    expect(parseMemoryLanguage('invalid')).toBeNull()
  })

  it('allows empty backspace drafts and clamps bounds on NumberField', () => {
    let draftState: string | null = null
    const react: ReactRuntimeLike = {
      ...makeFakeReact(),
      useState: initial => {
        const setDraft = (next: unknown) => {
          draftState =
            typeof next === 'function'
              ? (next as (prev: string | null) => string | null)(draftState)
              : (next as string | null)
        }
        return [(draftState ?? initial) as never, setDraft as never]
      },
    }
    const { NumberField } = createUiPrimitives(react)
    const onChange = vi.fn()
    const tree = NumberField({ label: 'Batch', value: 25, min: 1, max: 200, integer: true, onChange })
    const input = findByTag(tree, 'input')[0]!
    const handleChange = input.props?.onChange as (e: { target: { value: string } }) => void

    handleChange({ target: { value: '' } })
    expect(draftState).toBe('')
    expect(onChange).not.toHaveBeenCalled()

    handleChange({ target: { value: '999' } })
    expect(onChange).toHaveBeenLastCalledWith(200)

    const rerendered = NumberField({ label: 'Batch', value: 200, min: 1, max: 200, integer: true, onChange })
    const rerenderedInput = findByTag(rerendered, 'input')[0]!
    expect(rerenderedInput.props?.value).toBe('999')
    const handleBlur = rerenderedInput.props?.onBlur as () => void
    handleBlur()
    expect(draftState).toBeNull()
  })

  it('compiles lib/client.js as a valid window.__ModuleLoader__ bundle importing only react', () => {
    expect(existsSync(CLIENT_BUNDLE)).toBe(true)
    const code = readFileSync(CLIENT_BUNDLE, 'utf8')
    // Must never import internal DSH UI primitive packages.
    expect(code).not.toContain('@deepseek-ai/dsh-client-ui-primitives')

    let loaded:
      | {
          id: string
          factory: (req: (id: string) => unknown) => { inject: string[]; apply: (ctx: ClientContextLike) => void }
        }
      | undefined
    const sandbox = {
      window: {
        __ModuleLoader__: {
          load: (entry: typeof loaded) => {
            loaded = entry
          },
        },
      },
    }
    vm.runInNewContext(code, sandbox)

    expect(loaded?.id).toBe('dsh-continuity')
    const requiredModules: string[] = []
    const plugin = loaded!.factory(id => {
      requiredModules.push(id)
      if (id === 'react') return makeFakeReact()
      throw new Error(`unexpected module require: ${id}`)
    })
    expect(requiredModules).toEqual(['react'])
    expect(plugin.inject).toEqual(['slots', 'locale', 'connection'])

    const slots: string[] = []
    plugin.apply({
      slots: {
        inject: (_name, cb) => {
          cb()
          return () => {}
        },
        register: opts => {
          slots.push(String(opts.name))
          return () => {}
        },
      },
      effect: cb => {
        cb()
      },
    })
    expect(slots).toEqual(['main', 'sidebar.panellist'])
  })

  it('ships complete translations for all 8 DSH locales', () => {
    const expectedLocales: readonly SupportedLocale[] = ['de', 'en', 'es', 'fr', 'ja', 'pt', 'ru', 'zh']
    expect(Object.keys(CLIENT_LOCALES).sort()).toEqual(expectedLocales)
    const enKeys = Object.keys(CLIENT_LOCALES.en).sort()
    for (const lang of expectedLocales) {
      expect(Object.keys(CLIENT_LOCALES[lang]).sort()).toEqual(enKeys)
      const metaPath = resolve(import.meta.dirname ?? '.', `../../locale/${lang}.json`)
      expect(existsSync(metaPath)).toBe(true)
      const parsed = JSON.parse(readFileSync(metaPath, 'utf8')) as { meta?: { title?: string; description?: string } }
      expect(parsed.meta?.title?.trim().length).toBeGreaterThan(0)
      expect(parsed.meta?.description?.trim().length).toBeGreaterThan(0)
    }
  })
})
