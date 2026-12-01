/**
 * Model-visible `history` tool registration, schema generation, request
 * normalization, lineage scoping, execution, and result rendering.
 *
 * @module dsh-continuity/history-tools
 */

import type { Context } from '@deepseek-ai/cordis'
import {
  ToolArgsError,
  assertSupportedJsonSchema,
  validateJsonSchemaValue,
  type JsonSchemaNode,
  type ToolDefinition,
  type ToolRunContext,
} from '@deepseek-ai/dsh-tools'
import { HISTORY_ROLES, type HistoryItem, type HistoryRecorder, type HistoryRole } from './recorder.js'
import type { NativeHistoryRenderItem } from '../native-engine.js'
import { scopeOfSessionId, sessionScopeOf } from '../scope.js'

export {
  DEFAULT_HISTORY_ITEMS as DEFAULT_LIST_ITEMS,
  DEFAULT_MAX_HISTORY_ITEMS as MAX_LIST_ITEMS,
  DEFAULT_HISTORY_CHARS_PER_ITEM as DEFAULT_LIST_CHARS,
} from '../config.js'

export type { HistoryRole }

export interface HistoryToolLimits {
  readonly listItems: number
  readonly maxListItems: number
  readonly charsPerItem: number
}

export interface ToolHistoryItem {
  readonly item: string
  readonly seq: number
  readonly type: string
  readonly role?: HistoryRole | undefined
  readonly tool_name?: string | undefined
  readonly call_id?: string | undefined
  readonly result_item?: string | undefined
  readonly text?: string | undefined
  readonly truncated?: boolean | undefined
  readonly error?: string | undefined
  readonly source?: string | undefined
  readonly score?: number | undefined
}

export interface HistoryItemRequest {
  readonly kind: 'item'
  readonly itemId: string
  readonly offsetChars?: number | undefined
  readonly limitChars?: number | undefined
  readonly sessionId?: string | undefined
}

export interface HistoryItemsRequest {
  readonly kind: 'items'
  readonly query?: string | undefined
  readonly role?: HistoryRole | undefined
  readonly toolName?: string | undefined
  readonly limit: number
  readonly recentFirst: boolean
  readonly maxCharsPerItem: number
  readonly sessionId?: string | undefined
}

export type HistoryRequest = HistoryItemRequest | HistoryItemsRequest

export type HistoryExecutionResult = ToolHistoryItem | { readonly items: readonly ToolHistoryItem[] }

export interface RawHistoryItemRequest {
  readonly type: 'item'
  readonly item_id: string
  readonly offset_chars?: number | undefined
  readonly limit_chars?: number | undefined
  readonly session_id?: string | undefined
}

export interface RawHistoryItemsRequest {
  readonly type: 'items'
  readonly query?: string | undefined
  readonly role?: HistoryRole | undefined
  readonly tool_name?: string | undefined
  readonly limit?: number | undefined
  readonly recent_first?: boolean | undefined
  readonly max_chars_per_item?: number | undefined
  readonly session_id?: string | undefined
}

export type RawHistoryRequest = RawHistoryItemRequest | RawHistoryItemsRequest

export interface RawHistoryArgs {
  readonly request: RawHistoryRequest
}

export function registerHistoryTools(ctx: Context, recorder: HistoryRecorder, limits: HistoryToolLimits): void {
  // Build the canonical model-visible schema once; registration, validation, and presentCall all share it.
  // Typed as the tool-schema record so registration checks against ToolDefinition
  // without narrowing away the index signature; the assert below still enforces
  // the JSON Schema subset at runtime.
  const parametersSchema: Record<string, unknown> = buildHistoryParametersSchema(limits)
  assertSupportedJsonSchema(parametersSchema)
  assertSupportedJsonSchema(HISTORY_OUTPUT_SCHEMA)

  const definition: ToolDefinition = {
    name: 'history',
    description:
      'Retrieve original messages, events, and tool calls/results from the current session or its recorded ancestors when exact historical evidence is no longer in active context.',
    parameters: parametersSchema,
    output: {
      schema: HISTORY_OUTPUT_SCHEMA,
      render: (args: unknown, val: unknown) => {
        const req = normalizeHistoryRequest(args, limits)
        return txt(renderHistoryResult(req, val, recorder.nativeEngine))
      },
    },
    execute: async (args: unknown, exec: ToolRunContext) => {
      const violations = validateJsonSchemaValue(parametersSchema, args, '')
      if (violations.length > 0) throw new ToolArgsError(violations)
      const req = normalizeHistoryRequest(args, limits)
      const scope = targetScope(ctx, exec, req.sessionId)
      return executeHistoryRequest(recorder, req, scope)
    },
    presentCall: (args: unknown) => {
      const violations = validateJsonSchemaValue(parametersSchema, args, '')
      if (violations.length > 0) return undefined
      try {
        const req = normalizeHistoryRequest(args, limits)
        return presentHistoryRequest(req)
      } catch {
        return undefined
      }
    },
    isConcurrencySafe: () => true,
  }
  ctx.tools.register(definition)
}

export function buildHistoryParametersSchema(limits: HistoryToolLimits) {
  return {
    type: 'object' as const,
    properties: {
      request: {
        description: 'The history retrieval request: item (read full item) or items (browse/search items).',
        oneOf: [
          {
            type: 'object' as const,
            description: HISTORY_ITEM_LOOKUP_DESCRIPTION,
            properties: {
              type: historyTypeDiscriminator('item', 'Read a single history item by its ID.'),
              item_id: {
                type: 'string' as const,
                description: HISTORY_ITEM_LOOKUP_DESCRIPTION,
              },
              offset_chars: {
                type: 'integer' as const,
                description: 'For item_id reads: zero-based character offset to start reading from. Default 0.',
              },
              limit_chars: {
                type: 'integer' as const,
                description: 'For item_id reads: maximum characters to return. Default: full text.',
              },
              session_id: {
                type: 'string' as const,
                description: HISTORY_SESSION_ID_DESCRIPTION,
              },
            },
            required: ['type', 'item_id'],
            additionalProperties: false as const,
          },
          {
            type: 'object' as const,
            description: 'Composable history browse/search query across items.',
            properties: {
              type: historyTypeDiscriminator('items', 'Request type: browse or search items.'),
              query: {
                type: 'string' as const,
                description: 'Case-sensitive literal substring to filter history items by text content.',
              },
              role: {
                type: 'string' as const,
                // Spread keeps the emitted JSON identical while typing `enum` as the
                // mutable `JsonSchemaScalar[]` the enforced-subset node requires.
                enum: [...HISTORY_ROLES],
                description: 'Only items with this message role.',
              },
              tool_name: {
                type: 'string' as const,
                description: 'Only tool calls and results for this tool name.',
              },
              limit: {
                type: 'integer' as const,
                description: `Maximum items to return (default ${limits.listItems}, max ${limits.maxListItems}).`,
              },
              recent_first: {
                type: 'boolean' as const,
                description: 'Return most recent items first. Default false (chronological / oldest first).',
              },
              max_chars_per_item: {
                type: 'integer' as const,
                description: `Maximum characters per rendered line in multi-item lists (default ${limits.charsPerItem}).`,
              },
              session_id: {
                type: 'string' as const,
                description: HISTORY_SESSION_ID_DESCRIPTION,
              },
            },
            required: ['type'],
            additionalProperties: false as const,
          },
        ],
      },
    },
    required: ['request'],
    additionalProperties: false as const,
  }
}

/**
 * Single normalization and validation layer between model-visible arguments
 * and the internal HistoryRequest model.
 */
export function normalizeHistoryRequest(args: unknown, limits: HistoryToolLimits): HistoryRequest {
  if (!args || typeof args !== 'object' || !('request' in args)) {
    throw new Error('history tool requires a "request" object')
  }
  const req = (args as RawHistoryArgs).request
  if (!req || typeof req !== 'object') {
    throw new Error('history tool requires a "request" object')
  }

  if (req.type === 'item') {
    if (typeof req.item_id !== 'string' || req.item_id.length === 0) {
      throw new Error('item request requires item_id')
    }
    if (req.limit_chars !== undefined) assertPos('limit_chars', req.limit_chars)
    if (req.offset_chars !== undefined && (!Number.isInteger(req.offset_chars) || req.offset_chars < 0)) {
      throw new Error(`offset_chars must be a non-negative integer (got ${req.offset_chars})`)
    }
    return {
      kind: 'item',
      itemId: req.item_id,
      offsetChars: req.offset_chars,
      limitChars: req.limit_chars,
      sessionId: req.session_id,
    }
  }

  if (req.type === 'items') {
    if (req.query !== undefined && req.query.length === 0) {
      throw new Error('query must not be empty')
    }
    if (req.max_chars_per_item !== undefined) {
      assertPos('max_chars_per_item', req.max_chars_per_item)
    }
    return {
      kind: 'items',
      query: req.query,
      role: req.role,
      toolName: req.tool_name,
      limit: clampLimit(req.limit, limits.listItems, limits.maxListItems),
      recentFirst: req.recent_first ?? false,
      maxCharsPerItem: req.max_chars_per_item ?? limits.charsPerItem,
      sessionId: req.session_id,
    }
  }

  // Every declared kind returned above, so `req` is `never` here; the runtime value
  // may still carry any discriminator, which the scoped read reports verbatim.
  throw new Error(`unknown history request type: ${String((req as { readonly type?: unknown }).type)}`)
}

/**
 * Execute a normalized internal request against the History recorder.
 * Crosses the freshness barrier via the underlying recorder methods.
 */
export async function executeHistoryRequest(
  recorder: HistoryRecorder,
  req: HistoryRequest,
  scope: string,
): Promise<HistoryExecutionResult> {
  switch (req.kind) {
    case 'item': {
      const record = await recorder.readItem(scope, req.itemId, req.offsetChars, req.limitChars)
      if (!record) throw new Error(`no history item: ${req.itemId}`)
      return toToolItem(record)
    }
    case 'items': {
      const filter = {
        role: req.role,
        tool_name: req.toolName,
        limit: req.limit,
        recent_first: req.recentFirst,
      }
      const items =
        req.query !== undefined
          ? await recorder.search(scope, req.query, filter)
          : await recorder.listItems(scope, filter)
      return { items: items.map(toToolItem) }
    }
  }
}

export function presentHistoryRequest(req: HistoryRequest) {
  switch (req.kind) {
    case 'item':
      return card(`Read history item ${req.itemId}`, 'read', req.itemId)
    case 'items':
      if (req.query !== undefined) {
        return card(`Search history for ${req.query}`, 'search', req.query)
      }
      return card('List history items', 'search')
  }
}

export function renderHistoryResult(
  req: HistoryRequest,
  val: unknown,
  nativeEngine: HistoryRecorder['nativeEngine'],
): string {
  switch (req.kind) {
    case 'item':
      return nativeEngine.renderHistoryReadItem(val as NativeHistoryRenderItem)
    case 'items': {
      const view = val as HistoryResultView
      if (req.query !== undefined && (!view.items || view.items.length === 0)) {
        return `No history matches for ${JSON.stringify(req.query)}.`
      }
      return nativeEngine.renderHistoryItems(view.items ?? [], req.maxCharsPerItem)
    }
  }
}

const ITEM_ITEMS_SCHEMA: JsonSchemaNode = {
  type: 'object',
  additionalProperties: false,
  required: ['item', 'seq', 'type'],
  properties: {
    item: { type: 'string' },
    seq: { type: 'integer' },
    type: { type: 'string' },
    role: { type: 'string' },
    tool_name: { type: 'string' },
    call_id: { type: 'string' },
    result_item: { type: 'string' },
    text: { type: 'string' },
    truncated: { type: 'boolean' },
    error: { type: 'string' },
    source: { type: 'string' },
    score: { type: 'number' },
  },
}

const HISTORY_OUTPUT_SCHEMA: JsonSchemaNode = {
  oneOf: [
    {
      type: 'object',
      additionalProperties: false,
      required: ['items'],
      properties: {
        items: { type: 'array', items: ITEM_ITEMS_SCHEMA },
      },
    },
    ITEM_ITEMS_SCHEMA,
  ],
}

const HISTORY_ITEM_LOOKUP_DESCRIPTION =
  'Exact item lookup by its [id: iN] marker (e.g. "i42") to read full item content.'
const HISTORY_SESSION_ID_DESCRIPTION =
  'Optional session id to query instead of the current session. Must be this session or an ancestor.'

type HistoryOperationType = 'item' | 'items'

const historyTypeDiscriminator = <T extends HistoryOperationType>(value: T, description: string) => ({
  type: 'string' as const,
  const: value,
  enum: [value],
  description,
})

function clampLimit(val: number | undefined, def: number, max: number, name = 'limit'): number {
  assertPos(name, val)
  return Math.min(val ?? def, max)
}

function assertPos(name: string, val?: number): void {
  if (val !== undefined && (!Number.isInteger(val) || val < 1)) {
    throw new Error(`${name} must be a positive integer (got ${val})`)
  }
}

function targetScope(ctx: Context, exec: ToolRunContext, sessionId?: string): string {
  const own = scopeOf(exec)
  if (!sessionId) return own
  const target = scopeOfSessionId(sessionId)
  if (target === own) return own

  const sessions = sessionRegistry(ctx)
  if (!sessions) {
    throw new Error(
      `session_id ${JSON.stringify(sessionId)}: cross-session reads require a live session registry; omit session_id to read this session`,
    )
  }

  let cur: string | undefined = exec.agent?.session?.header?.parentSession
  for (let depth = 0; typeof cur === 'string' && depth < 32; depth++) {
    if (scopeOfSessionId(cur) === target) return target
    cur = sessions.get(cur)?.header?.parentSession
  }

  throw new Error(
    `session_id ${JSON.stringify(sessionId)} is neither this session nor one of its ancestors; history reads are limited to the current session lineage`,
  )
}

function scopeOf(exec: ToolRunContext): string {
  const scope = sessionScopeOf(exec.agent)
  if (scope === 'shared') throw new Error('history tools require a session (no agent on this call)')
  return scope
}

interface SessionRegistryLike {
  get(id: string): { header?: { parentSession?: string } } | undefined
}

function sessionRegistry(ctx: Context): SessionRegistryLike | undefined {
  return ctx.get('sessions') as SessionRegistryLike | undefined
}

function toToolItem(r: HistoryItem): ToolHistoryItem {
  return {
    item: r.item,
    seq: r.seq,
    type: r.type,
    text: r.text,
    ...(r.role !== undefined && { role: r.role }),
    ...(r.tool_name !== undefined && { tool_name: r.tool_name }),
    ...(r.call_id !== undefined && { call_id: r.call_id }),
    ...(r.result_item !== undefined && { result_item: r.result_item }),
    ...(r.truncated === true && { truncated: true }),
    ...(r.error !== undefined && { error: r.error }),
    ...(r.source !== undefined && { source: r.source }),
    ...(r.score !== undefined && { score: r.score }),
  }
}

const txt = (text: string) => [{ type: 'text' as const, text }]
const card = (title: string, kind: 'search' | 'read', rawInput?: string) => ({
  card: 'generic' as const,
  title,
  kind,
  ...(rawInput !== undefined && { rawInput }),
})

/**
 * Untrusted-boundary view of {@link HistoryExecutionResult} for the output renderer.
 * The tool contract types the rendered value as `unknown`, so the view re-states only
 * the fields the native renderers read.
 */
interface HistoryResultView {
  readonly items?: readonly NativeHistoryRenderItem[] | null
}
