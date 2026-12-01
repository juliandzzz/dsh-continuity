/**
 * Host RPC channel (`/continuity`) consumed by the DSH WebUI Client plugin.
 *
 * Uses `ctx.connection.rpc.handle('/continuity', ...)` so both Web HTTP and
 * Electron Desktop IPC work identically with owner-only authorization.
 *
 * @module dsh-continuity/memory/rpc
 */

import type { Context } from '@deepseek-ai/cordis'
import type { ConnectionRpcHandlerResult } from '@deepseek-ai/dsh-client-connection'
import type {} from '@deepseek-ai/dsh-host-webserver'
import type { ResolvedConfig } from '../config.js'
import { DreamAlreadyRunningError, type DreamRunParams } from './dream.js'
import { buildDreamScheduleStatus } from './scheduler.js'
import type { ContinuityMemoryService } from './service.js'

export const CONTINUITY_RPC_CHANNEL = '/continuity'

export type { ConnectionRpcHandlerResult }

export interface RpcHandlerDeps {
  readonly service: ContinuityMemoryService
  readonly getConfig: () => ResolvedConfig
  readonly updateConfig: (patch: Record<string, unknown>) => Promise<ResolvedConfig>
}

export function registerContinuityRpc(ctx: Context, deps: RpcHandlerDeps): void {
  const handler = createContinuityRpcHandler(deps)
  ctx.inject(['connection', 'webServer'], scope => {
    scope.connection.rpc.handle(CONTINUITY_RPC_CHANNEL, handler)
  })
}

export function createContinuityRpcHandler(deps: RpcHandlerDeps) {
  const handlers: Record<string, RpcEndpointHandler> = {
    'status.get': async () => ({
      health: deps.service.health(),
      voyage: await deps.service.describeVoyageCredential(),
      dreamStatus: deps.service.getDreamStatus(),
      scheduleStatus: deps.service.getScheduleStatus(),
      config: deps.getConfig(),
    }),
    'dream.run': body => {
      // A transport disconnect only abandons the reply; cancellation is explicit.
      const { runId } = deps.service.startDream(parseDreamRunParams(body))
      return { runId }
    },
    'dream.cancel': () => ({ cancelled: deps.service.cancelDream() }),
    'dream.status': () => ({
      dreamStatus: deps.service.getDreamStatus(),
      scheduleStatus: deps.service.getScheduleStatus(),
    }),
    'models.list': async () => ({ providers: await deps.service.listSelectableModels() }),
    'config.get': () => ({ config: deps.getConfig() }),
    'config.update': async body => {
      if (!isRecord(body.patch)) {
        throw new RpcRequestError('INVALID_PARAMS', 'config.update requires a patch object')
      }
      const priorLastRunAt = deps.service.isDisposed() ? undefined : deps.service.getScheduleStatus().lastRunAt
      const next = await deps.updateConfig(body.patch)
      if (!deps.service.isDisposed()) {
        deps.service.reconfigureSchedule()
        return { config: next, scheduleStatus: deps.service.getScheduleStatus() }
      }
      return {
        config: next,
        scheduleStatus: buildDreamScheduleStatus(next.dream, priorLastRunAt, new Date(), null),
      }
    },
    'credentials.voyage.set': async body => {
      const apiKey = typeof body.apiKey === 'string' ? body.apiKey : ''
      await deps.service.setVoyageApiKey(apiKey)
      return { voyage: await deps.service.describeVoyageCredential(), health: deps.service.health() }
    },
    'credentials.voyage.clear': async () => {
      await deps.service.clearVoyageApiKey()
      return { voyage: await deps.service.describeVoyageCredential(), health: deps.service.health() }
    },
    'maintenance.repairIndex': () => ({ repair: deps.service.repairIndex() }),
    'maintenance.rebuildHistory': () => {
      deps.service.resetHistoryTables()
      return { ok: true }
    },
    'maintenance.migrateEmbeddings': async body => {
      const batchSize = typeof body.batchSize === 'number' ? body.batchSize : 64
      const stats = await deps.service.migrateEmbeddings(batchSize)
      return { stats, health: deps.service.health() }
    },
  }

  return async (
    endpoint: string,
    payload: unknown,
    _signal: AbortSignal,
    peer: { readonly principal: { readonly kind: string } },
  ): Promise<ConnectionRpcHandlerResult> => {
    if (peer.principal.kind !== 'owner') {
      return fail('FORBIDDEN', 'Only the owner may access Continuity management endpoints')
    }
    const handler = Object.hasOwn(handlers, endpoint) ? handlers[endpoint] : undefined
    if (!handler) {
      return fail('NOT_FOUND', `Unknown RPC endpoint: ${endpoint}`)
    }
    const body = isRecord(payload) ? payload : {}
    try {
      return ok(await handler(body))
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error)
      const code =
        error instanceof DreamAlreadyRunningError
          ? 'CONFLICT'
          : error instanceof RpcRequestError
            ? error.code
            : 'INTERNAL_ERROR'
      return fail(code, msg)
    }
  }
}

type RpcEndpointHandler = (body: Record<string, unknown>) => unknown

class RpcRequestError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
}

function ok(value: unknown): ConnectionRpcHandlerResult {
  return { ok: true, value }
}

function fail(code: string, message: string, details: object = {}): ConnectionRpcHandlerResult {
  return { ok: false, error: { code, message, details } }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseDreamRunParams(body: Record<string, unknown>): DreamRunParams {
  return {
    ...(typeof body.forceAll === 'boolean' ? { forceAll: body.forceAll } : {}),
    ...(typeof body.batchSize === 'number' ? { batchSize: body.batchSize } : {}),
    ...(typeof body.offset === 'number' ? { offset: body.offset } : {}),
    ...(typeof body.maxDomains === 'number' ? { maxDomains: body.maxDomains } : {}),
    ...(typeof body.maxUnits === 'number' ? { maxUnits: body.maxUnits } : {}),
    ...(typeof body.hint === 'string' && body.hint.trim() ? { hint: body.hint.trim() } : {}),
  }
}
