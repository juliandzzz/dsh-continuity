/**
 * Browser-safe types for the dsh-continuity DSH WebUI client plugin.
 * Contains zero runtime code and never imports internal DSH UI packages.
 */

export interface ReactRuntimeLike {
  createElement<P extends object>(type: (props: P) => unknown, props: P, ...children: unknown[]): unknown
  createElement(type: string, props?: Record<string, unknown> | null, ...children: unknown[]): unknown
  useState<T>(initial: T | (() => T)): [T, (next: T | ((prev: T) => T)) => void]
  useEffect(effect: () => void | (() => void), deps?: readonly unknown[]): void
  useCallback<T extends (...args: never[]) => unknown>(fn: T, deps: readonly unknown[]): T
  useRef<T>(initial: T): { current: T }
}

export interface ClientConnectionRpcLike {
  call(
    channel: string,
    endpoint: string,
    payload: unknown,
    signal?: AbortSignal,
  ): Promise<
    | { readonly ok: true; readonly value: unknown }
    | { readonly ok: false; readonly error: { readonly code: string; readonly message: string } }
  >
}

export interface ClientContextLike {
  readonly connection?: { readonly rpc?: ClientConnectionRpcLike }
  readonly locale?: {
    register(ns: string, dicts: Record<string, Record<string, string>>): () => void
    bind(ns: string): (key: string, params?: Record<string, unknown>) => string
  }
  readonly slots: {
    inject(name: string, callback: () => (() => void) | void): () => void
    register(options: Record<string, unknown>, component: unknown): () => void
  }
  effect(callback: () => (() => void) | void, label?: string): void
}

export type MemoryLanguage = 'en' | 'zh' | 'none'
export type DreamPhase = 'idle' | 'selecting' | 'extracting' | 'integrating' | 'committing'

export interface HealthReportDto {
  readonly dbPath: string
  readonly dbSizeBytes: number
  readonly denseConfigured: boolean
  readonly history: {
    readonly items: number
    readonly orphan_calls: number
    readonly dangling_result_seq: number
    readonly orphan_locators: number
  }
}

export interface VoyageCredentialDto {
  readonly configured: boolean
  readonly writable: boolean
}

export interface DreamReportDto {
  readonly finishedAt: string
  readonly model: string
  readonly scannedDailyCount: number
  readonly packagesProcessed: number
  readonly unitsExtracted: number
  readonly actionsExecuted: number
  readonly actionsFailed: number
  readonly writtenNoteIds: readonly string[]
  readonly errors: readonly string[]
  readonly cancelled: boolean
}

export interface DreamStatusDto {
  readonly running: boolean
  readonly runId?: string
  readonly phase: DreamPhase
  readonly completedPackages: number
  readonly totalPackages: number
  readonly lastReport?: DreamReportDto
  readonly lastError?: string
}

export interface ScheduleStatusDto {
  readonly enabled: boolean
  readonly readyOnNextMessage: boolean
  readonly nextRunAt?: string
}

export interface ModelRouteDto {
  readonly provider?: string
  readonly model?: string
  readonly reasoningEffort?: string
}

export interface ConfigDto {
  readonly memorySearchLimit: number
  readonly memoryLanguage: MemoryLanguage
  readonly memoryAutoMemoryEnabled: boolean
  readonly dreamModel: ModelRouteDto
  readonly extractModel: ModelRouteDto
  readonly retrieval: {
    readonly rerank: boolean
    readonly denseMinSimilarity: number
  }
  readonly dream: {
    readonly dailyEnabled: boolean
    readonly dailyTime: string
    readonly domainConcurrency: number
    readonly requestsPerMinute: number
    readonly defaultBatchSize: number
    readonly maxUnits: number
  }
}

export interface DreamRunParamsDto {
  readonly forceAll?: boolean
  readonly batchSize?: number
  readonly maxUnits?: number
  readonly hint?: string
}

export interface ConfigPatchDto {
  readonly memory?: {
    readonly autoMemoryEnabled?: boolean
    readonly language?: MemoryLanguage
    readonly searchLimit?: number
    readonly dreamModel?: ModelRouteDto
    readonly extractModel?: ModelRouteDto
  }
  readonly retrieval?: {
    readonly rerank?: boolean
    readonly denseMinSimilarity?: number
  }
  readonly dream?: {
    readonly dailyEnabled?: boolean
    readonly dailyTime?: string
    readonly domainConcurrency?: number
    readonly requestsPerMinute?: number
  }
}

export interface StatusPayloadDto {
  readonly health: HealthReportDto
  readonly voyage: VoyageCredentialDto
  readonly dreamStatus: DreamStatusDto
  readonly scheduleStatus: ScheduleStatusDto
  readonly config: ConfigDto
}

export interface ProviderOptionDto {
  readonly id: string
  readonly name: string
  readonly models: readonly {
    readonly id: string
    readonly name: string
    readonly reasoningEfforts?: readonly string[]
    readonly defaultReasoningEffort?: string
  }[]
}

export interface RepairReportDto {
  readonly orphan_calls: number
  readonly dangling_result_seq: number
  readonly orphan_locators: number
}

export interface MigrationStatsDto {
  readonly totalNotes: number
  readonly newlyEmbedded: number
  readonly batchesSent: number
  readonly elapsedMs: number
}
