/**
 * Plugin configuration schema (DSH Cordis Schemastery + `.volatile()` hot-updatable fields).
 *
 * @module dsh-continuity/config
 */

import { homedir } from 'node:os'
import { resolve } from 'node:path'
import z from '@deepseek-ai/schemastery'

export const DEFAULT_ROOT_DIR = '~/.dsh/continuity'
export const DEFAULT_TOKEN_BUDGET_THRESHOLD = 0.8
export const DEFAULT_HISTORY_ITEMS = 50
export const DEFAULT_MAX_HISTORY_ITEMS = 200
export const DEFAULT_HISTORY_CHARS_PER_ITEM = 400
export const DEFAULT_MAX_ITEM_CHARS = 20_000
export const DEFAULT_RETENTION_DAYS = 30
export const DEFAULT_MEMORY_SEARCH_LIMIT = 5

export type MemoryLanguage = 'en' | 'zh' | 'none'

export interface ModelRouteConfig {
  readonly provider?: string
  readonly model?: string
  readonly reasoningEffort?: string
}

export interface RetrievalSettings {
  readonly rrfK: number
  readonly candidateLimit: number
  readonly rerank: boolean
  readonly rerankCandidateLimit: number
  readonly denseMinSimilarity: number
}

export interface ReflectSettings {
  readonly maxExpansionPasses: number
  readonly initialSearchLimit: number
}

export interface DreamSettings {
  readonly dailyEnabled: boolean
  readonly dailyTime: string
  readonly domainConcurrency: number
  readonly requestsPerMinute: number
  readonly clusterEps: number
  readonly defaultBatchSize: number
  readonly maxUnits: number
}

export interface RecordConfigInput {
  readonly enabled?: boolean
  readonly maxItemChars?: number
  readonly retentionDays?: number
}

export interface HistoryConfigInput {
  readonly enabled?: boolean
}

export interface TokenBudgetConfigInput {
  readonly enabled?: boolean
  readonly thresholdRatio?: number
}

export interface LimitsConfigInput {
  readonly historyItems?: number
  readonly maxHistoryItems?: number
  readonly historyCharsPerItem?: number
}

export interface MemoryConfigInput {
  readonly enabled?: boolean
  readonly searchLimit?: number
  readonly language?: MemoryLanguage
  readonly autoMemoryEnabled?: boolean
  readonly dreamModel?: ModelRouteConfig
  readonly extractModel?: ModelRouteConfig
}

export interface PluginConfigInput {
  readonly rootDir?: string
  readonly record?: RecordConfigInput
  readonly history?: HistoryConfigInput
  readonly tokenBudget?: TokenBudgetConfigInput
  readonly limits?: LimitsConfigInput
  readonly memory?: MemoryConfigInput
  readonly retrieval?: Partial<RetrievalSettings>
  readonly reflect?: Partial<ReflectSettings>
  readonly dream?: Partial<DreamSettings>
}

export interface ResolvedConfig {
  readonly rootDir: string
  readonly recordEnabled: boolean
  readonly historyEnabled: boolean
  readonly tokenBudgetEnabled: boolean
  readonly tokenBudgetThresholdRatio: number
  readonly historyItems: number
  readonly maxHistoryItems: number
  readonly historyCharsPerItem: number
  readonly maxItemChars: number
  readonly retentionDays: number
  readonly memoryEnabled: boolean
  readonly memorySearchLimit: number
  readonly memoryLanguage: MemoryLanguage
  readonly memoryAutoMemoryEnabled: boolean
  readonly dreamModel: ModelRouteConfig
  readonly extractModel: ModelRouteConfig
  readonly retrieval: RetrievalSettings
  readonly reflect: ReflectSettings
  readonly dream: DreamSettings
}

/** Cordis plugin Config schema. Hot-editable settings use `.volatile()` so WebUI updates apply live. */
export const Config = z.object({
  rootDir: z.string().default(DEFAULT_ROOT_DIR),
  record: z
    .object({
      enabled: z.boolean().default(true),
      maxItemChars: z.number().step(1).min(1).default(DEFAULT_MAX_ITEM_CHARS).volatile(),
      retentionDays: z.number().step(1).min(1).default(DEFAULT_RETENTION_DAYS).volatile(),
    })
    .default({}),
  history: z
    .object({
      enabled: z.boolean().default(true),
    })
    .default({}),
  tokenBudget: z
    .object({
      enabled: z.boolean().default(true),
      thresholdRatio: z.number().min(0.01).max(0.99).default(DEFAULT_TOKEN_BUDGET_THRESHOLD).volatile(),
    })
    .default({}),
  limits: z
    .object({
      historyItems: z.number().step(1).min(1).default(DEFAULT_HISTORY_ITEMS).volatile(),
      maxHistoryItems: z.number().step(1).min(1).default(DEFAULT_MAX_HISTORY_ITEMS).volatile(),
      historyCharsPerItem: z.number().step(1).min(1).default(DEFAULT_HISTORY_CHARS_PER_ITEM).volatile(),
    })
    .default({}),
  memory: z
    .object({
      enabled: z.boolean().default(true),
      searchLimit: z.number().step(1).min(1).default(DEFAULT_MEMORY_SEARCH_LIMIT).volatile(),
      language: z
        .union([z.const('en'), z.const('zh'), z.const('none')])
        .default('en')
        .volatile(),
      autoMemoryEnabled: z.boolean().default(true).volatile(),
      dreamModel: z
        .object({
          provider: z.string().default(''),
          model: z.string().default(''),
          reasoningEffort: z.string().default(''),
        })
        .default({})
        .volatile(),
      extractModel: z
        .object({
          provider: z.string().default(''),
          model: z.string().default(''),
          reasoningEffort: z.string().default(''),
        })
        .default({})
        .volatile(),
    })
    .default({}),
  retrieval: z
    .object({
      rrfK: z.number().step(1).min(1).default(60).volatile(),
      candidateLimit: z.number().step(1).min(1).default(30).volatile(),
      rerank: z.boolean().default(false).volatile(),
      rerankCandidateLimit: z.number().step(1).min(1).default(20).volatile(),
      denseMinSimilarity: z.number().min(0).max(1).default(0.4).volatile(),
    })
    .default({}),
  reflect: z
    .object({
      maxExpansionPasses: z.number().step(1).min(1).default(2).volatile(),
      initialSearchLimit: z.number().step(1).min(1).default(4).volatile(),
    })
    .default({}),
  dream: z
    .object({
      dailyEnabled: z.boolean().default(false).volatile(),
      dailyTime: z
        .string()
        .pattern(/^([01]\d|2[0-3]):([0-5]\d)$/)
        .default('08:00')
        .volatile(),
      domainConcurrency: z.number().step(1).min(1).max(32).default(4).volatile(),
      requestsPerMinute: z.number().step(1).min(1).default(60).volatile(),
      clusterEps: z.number().min(0.01).max(1).default(0.85).volatile(),
      defaultBatchSize: z.number().step(1).min(1).default(25).volatile(),
      maxUnits: z.number().step(1).min(1).default(5).volatile(),
    })
    .default({}),
})

export type Config = PluginConfigInput

/** Snapshot a live Cordis config (handling `.volatile()` refs) or plain object into a validated {@link ResolvedConfig}. */
export function resolveConfig(rawConfig: Record<string, unknown> | PluginConfigInput = {}): ResolvedConfig {
  const cfg = rawConfig as Record<string, unknown>
  const rec = readSection(cfg, 'record')
  const hist = readSection(cfg, 'history')
  const tb = readSection(cfg, 'tokenBudget')
  const lim = readSection(cfg, 'limits')
  const mem = readSection(cfg, 'memory')
  const ret = readSection(cfg, 'retrieval')
  const ref = readSection(cfg, 'reflect')
  const drm = readSection(cfg, 'dream')

  const thresholdRatio = readVolatile<unknown>(tb.thresholdRatio, DEFAULT_TOKEN_BUDGET_THRESHOLD)
  if (
    typeof thresholdRatio !== 'number' ||
    !Number.isFinite(thresholdRatio) ||
    thresholdRatio <= 0 ||
    thresholdRatio >= 1
  ) {
    throw new RangeError('dsh-continuity: tokenBudget.thresholdRatio must be strictly between 0 and 1')
  }

  const historyItems = readPosInt(lim.historyItems, DEFAULT_HISTORY_ITEMS, 'limits.historyItems')
  const maxHistoryItems = readPosInt(lim.maxHistoryItems, DEFAULT_MAX_HISTORY_ITEMS, 'limits.maxHistoryItems')
  if (maxHistoryItems < historyItems) {
    throw new RangeError('dsh-continuity: limits.maxHistoryItems must be >= limits.historyItems')
  }
  const historyCharsPerItem = readPosInt(
    lim.historyCharsPerItem,
    DEFAULT_HISTORY_CHARS_PER_ITEM,
    'limits.historyCharsPerItem',
  )
  const maxItemChars = readPosInt(rec.maxItemChars, DEFAULT_MAX_ITEM_CHARS, 'record.maxItemChars')
  const retentionDays = readPosInt(rec.retentionDays, DEFAULT_RETENTION_DAYS, 'record.retentionDays')
  const memorySearchLimit = readPosInt(mem.searchLimit, DEFAULT_MEMORY_SEARCH_LIMIT, 'memory.searchLimit')

  const rawLang = readVolatile<unknown>(mem.language, 'en')
  const memoryLanguage: MemoryLanguage = rawLang === 'en' || rawLang === 'zh' || rawLang === 'none' ? rawLang : 'en'

  const rawDailyTime = readVolatile<unknown>(drm.dailyTime, '08:00')
  const dailyTime = typeof rawDailyTime === 'string' && rawDailyTime.trim() ? rawDailyTime.trim() : '08:00'
  parseDailyTime(dailyTime)

  const rawRoot = readVolatile<unknown>(cfg.rootDir, DEFAULT_ROOT_DIR)
  const rootDir = typeof rawRoot === 'string' && rawRoot.trim() ? rawRoot.trim() : DEFAULT_ROOT_DIR

  return {
    rootDir,
    recordEnabled: readBool(rec.enabled, true),
    historyEnabled: readBool(hist.enabled, true),
    tokenBudgetEnabled: readBool(tb.enabled, true),
    tokenBudgetThresholdRatio: thresholdRatio,
    historyItems,
    maxHistoryItems,
    historyCharsPerItem,
    maxItemChars,
    retentionDays,
    memoryEnabled: readBool(mem.enabled, true),
    memorySearchLimit,
    memoryLanguage,
    memoryAutoMemoryEnabled: readBool(mem.autoMemoryEnabled, true),
    dreamModel: normalizeRoute(mem.dreamModel),
    extractModel: normalizeRoute(mem.extractModel),
    retrieval: {
      rrfK: readPosInt(ret.rrfK, 60, 'retrieval.rrfK'),
      candidateLimit: readPosInt(ret.candidateLimit, 30, 'retrieval.candidateLimit'),
      rerank: readBool(ret.rerank, false),
      rerankCandidateLimit: readPosInt(ret.rerankCandidateLimit, 20, 'retrieval.rerankCandidateLimit'),
      denseMinSimilarity: readClampedNumber(ret.denseMinSimilarity, 0.4, 0, 1),
    },
    reflect: {
      maxExpansionPasses: readPosInt(ref.maxExpansionPasses, 2, 'reflect.maxExpansionPasses'),
      initialSearchLimit: readPosInt(ref.initialSearchLimit, 4, 'reflect.initialSearchLimit'),
    },
    dream: {
      dailyEnabled: readBool(drm.dailyEnabled, false),
      dailyTime,
      domainConcurrency: readPosInt(drm.domainConcurrency, 4, 'dream.domainConcurrency', 32),
      requestsPerMinute: readPosInt(drm.requestsPerMinute, 60, 'dream.requestsPerMinute'),
      clusterEps: readClampedNumber(drm.clusterEps, 0.85, 0.01, 1),
      defaultBatchSize: readPosInt(drm.defaultBatchSize, 25, 'dream.defaultBatchSize'),
      maxUnits: readPosInt(drm.maxUnits, 5, 'dream.maxUnits'),
    },
  }
}

export function resolveRootDir(rootDir?: string): string {
  const raw = typeof rootDir === 'string' && rootDir.trim() ? rootDir.trim() : DEFAULT_ROOT_DIR
  return resolve(expandHome(raw))
}

export function expandHome(p: string): string {
  if (p === '~') return homedir()
  if (p.startsWith('~/') || p.startsWith('~\\')) return resolve(homedir(), p.slice(2))
  return p
}

export function parseDailyTime(value: string): { readonly hour: number; readonly minute: number } {
  const match = /^([01]\d|2[0-3]):([0-5]\d)$/.exec(value.trim())
  if (!match) {
    throw new RangeError(`dsh-continuity: dream.dailyTime must be HH:MM (00:00..23:59), got "${value}"`)
  }
  return { hour: Number(match[1]), minute: Number(match[2]) }
}

/** Read either a Cordis `Volatile<T>` reference or a plain value. */
export function readVolatile<T>(value: unknown, fallback: T): T {
  if (value === undefined) return fallback
  if (typeof value === 'object' && value !== null && 'get' in value && typeof value.get === 'function') {
    const v = (value as { get(): unknown }).get()
    return v === undefined ? fallback : (v as T)
  }
  return value as T
}

function readSection(raw: Record<string, unknown>, key: string): Record<string, unknown> {
  const section = raw[key]
  return typeof section === 'object' && section !== null ? (section as Record<string, unknown>) : {}
}

function readBool(value: unknown, fallback: boolean): boolean {
  return Boolean(readVolatile(value, fallback))
}

function readPosInt(raw: unknown, fallback: number, name: string, max?: number): number {
  const v = readVolatile<unknown>(raw, fallback)
  if (typeof v !== 'number' || !Number.isInteger(v) || v <= 0 || (max !== undefined && v > max)) {
    const bound = max === undefined ? 'a positive integer' : `an integer between 1 and ${max}`
    throw new RangeError(`dsh-continuity: ${name} must be ${bound}`)
  }
  return v
}

function readClampedNumber(raw: unknown, fallback: number, min: number, max: number): number {
  const v = readVolatile<unknown>(raw, fallback)
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) return fallback
  return v
}

function normalizeRoute(raw: unknown): ModelRouteConfig {
  const value = readVolatile<unknown>(raw, {})
  if (!value || typeof value !== 'object') return {}
  const r = value as Record<string, unknown>
  const provider = typeof r.provider === 'string' && r.provider.trim() ? r.provider.trim() : undefined
  const model = typeof r.model === 'string' && r.model.trim() ? r.model.trim() : undefined
  const reasoningEffort =
    typeof r.reasoningEffort === 'string' && r.reasoningEffort.trim() ? r.reasoningEffort.trim() : undefined
  return {
    ...(provider ? { provider } : {}),
    ...(model ? { model } : {}),
    ...(reasoningEffort ? { reasoningEffort } : {}),
  }
}
