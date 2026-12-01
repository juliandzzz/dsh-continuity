/** Typed browser RPC client over DSH `ctx.connection.rpc.call('/continuity', ...)`. */

import type {
  ClientConnectionRpcLike,
  ConfigDto,
  ConfigPatchDto,
  DreamRunParamsDto,
  DreamStatusDto,
  HealthReportDto,
  MigrationStatsDto,
  ProviderOptionDto,
  RepairReportDto,
  ScheduleStatusDto,
  StatusPayloadDto,
  VoyageCredentialDto,
} from './types.js'

export const CLIENT_RPC_CHANNEL = '/continuity'

export interface ContinuityRpcEndpoints {
  readonly 'status.get': {
    readonly req: Record<string, never>
    readonly res: StatusPayloadDto
  }
  readonly 'dream.run': {
    readonly req: DreamRunParamsDto
    readonly res: { readonly runId: string }
  }
  readonly 'dream.cancel': {
    readonly req: Record<string, never>
    readonly res: { readonly cancelled: boolean }
  }
  readonly 'dream.status': {
    readonly req: Record<string, never>
    readonly res: { readonly dreamStatus: DreamStatusDto; readonly scheduleStatus: ScheduleStatusDto }
  }
  readonly 'models.list': {
    readonly req: Record<string, never>
    readonly res: { readonly providers: readonly ProviderOptionDto[] }
  }
  readonly 'config.update': {
    readonly req: { readonly patch: ConfigPatchDto }
    readonly res: { readonly config: ConfigDto; readonly scheduleStatus: ScheduleStatusDto }
  }
  readonly 'credentials.voyage.set': {
    readonly req: { readonly apiKey: string }
    readonly res: { readonly voyage: VoyageCredentialDto; readonly health: HealthReportDto }
  }
  readonly 'credentials.voyage.clear': {
    readonly req: Record<string, never>
    readonly res: { readonly voyage: VoyageCredentialDto; readonly health: HealthReportDto }
  }
  readonly 'maintenance.repairIndex': {
    readonly req: Record<string, never>
    readonly res: { readonly repair: RepairReportDto }
  }
  readonly 'maintenance.rebuildHistory': {
    readonly req: Record<string, never>
    readonly res: { readonly ok: true }
  }
  readonly 'maintenance.migrateEmbeddings': {
    readonly req: { readonly batchSize?: number }
    readonly res: { readonly stats: MigrationStatsDto; readonly health: HealthReportDto }
  }
}

export interface ContinuityRpcClient {
  getStatus(): Promise<StatusPayloadDto>
  runDream(params: DreamRunParamsDto): Promise<{ readonly runId: string }>
  cancelDream(): Promise<{ readonly cancelled: boolean }>
  getDreamStatus(): Promise<{ readonly dreamStatus: DreamStatusDto; readonly scheduleStatus: ScheduleStatusDto }>
  listModels(): Promise<readonly ProviderOptionDto[]>
  updateConfig(
    patch: ConfigPatchDto,
  ): Promise<{ readonly config: ConfigDto; readonly scheduleStatus: ScheduleStatusDto }>
  setVoyageKey(apiKey: string): Promise<{ readonly voyage: VoyageCredentialDto; readonly health: HealthReportDto }>
  clearVoyageKey(): Promise<{ readonly voyage: VoyageCredentialDto; readonly health: HealthReportDto }>
  repairIndex(): Promise<{ readonly repair: RepairReportDto }>
  resetHistoryTables(): Promise<{ readonly ok: true }>
  migrateEmbeddings(
    batchSize?: number,
  ): Promise<{ readonly stats: MigrationStatsDto; readonly health: HealthReportDto }>
}

export function createContinuityRpcClient(getRpc: () => ClientConnectionRpcLike | undefined): ContinuityRpcClient {
  async function invoke<K extends keyof ContinuityRpcEndpoints>(
    endpoint: K,
    payload: ContinuityRpcEndpoints[K]['req'],
  ): Promise<ContinuityRpcEndpoints[K]['res']> {
    const rpc = getRpc()
    if (!rpc) throw new Error('DSH connection RPC is not ready')
    const res = await rpc.call(CLIENT_RPC_CHANNEL, endpoint, payload)
    if (!res.ok) throw new Error(res.error.message || res.error.code)
    return res.value as ContinuityRpcEndpoints[K]['res']
  }

  return {
    getStatus: () => invoke('status.get', {}),
    runDream: params => invoke('dream.run', params),
    cancelDream: () => invoke('dream.cancel', {}),
    getDreamStatus: () => invoke('dream.status', {}),
    listModels: async () => (await invoke('models.list', {})).providers,
    updateConfig: patch => invoke('config.update', { patch }),
    setVoyageKey: apiKey => invoke('credentials.voyage.set', { apiKey }),
    clearVoyageKey: () => invoke('credentials.voyage.clear', {}),
    repairIndex: () => invoke('maintenance.repairIndex', {}),
    resetHistoryTables: () => invoke('maintenance.rebuildHistory', {}),
    migrateEmbeddings: batchSize =>
      invoke('maintenance.migrateEmbeddings', batchSize !== undefined ? { batchSize } : {}),
  }
}
