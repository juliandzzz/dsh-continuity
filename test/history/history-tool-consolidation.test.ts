import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import { TestSessionDataService } from '../fixtures/test-session.js'
import {
  DEFAULT_LIST_CHARS,
  DEFAULT_LIST_ITEMS,
  MAX_LIST_ITEMS,
  normalizeHistoryRequest,
  presentHistoryRequest,
  registerHistoryTools,
} from '../../src/history/history-tools.js'
import { HistoryRecorder } from '../../src/history/recorder.js'
import {
  announce,
  answerTool,
  callTool,
  errorOf,
  execute,
  fakeAgent,
  newSession,
  say,
  setup,
  textOf,
  valueOf,
} from '../fixtures/fixtures.js'

/**
 * The model-facing tool schema is published as `ToolSchema.parameters`, which the
 * library types only as `Record<string, unknown>`. These interfaces declare the
 * JSON Schema contract this test asserts, and the assertions verify it at runtime.
 */
interface ToolParameterProperty {
  readonly type?: string
  readonly const?: string
  readonly enum?: readonly string[]
}

/** One `oneOf` branch of the nested request schema. */
interface ToolParameterBranch {
  readonly type: string
  readonly additionalProperties: boolean
  readonly required: string[]
  readonly properties: Readonly<Record<string, ToolParameterProperty>>
}

/** The `items` branch is the one that declares the validated role enum. */
interface ToolParameterItemsBranch extends ToolParameterBranch {
  readonly properties: Readonly<Record<string, ToolParameterProperty>> & {
    readonly role: ToolParameterProperty
  }
}

/** The nested `request` object: exactly two discriminated branches, no plain `type`. */
interface HistoryRequestParameter {
  readonly type?: undefined
  readonly oneOf: readonly [ToolParameterBranch, ToolParameterItemsBranch]
}

interface HistoryToolParametersView {
  readonly type: string
  readonly additionalProperties: boolean
  readonly required: string[]
  readonly oneOf?: undefined
  readonly properties: Readonly<{ request: HistoryRequestParameter }>
}

describe('history tool composable interface', () => {
  it('exposes a unified composable history tool with strict nested request union', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-tool-reg')
    const assembly = await ctx.systemPrompt.assemble({ agent })

    const toolNames = assembly.tools.map(t => t.name)
    expect(toolNames).toContain('history')
    expect(toolNames).not.toContain('history_list_windows')
    expect(toolNames).not.toContain('history_list_items')
    expect(toolNames).not.toContain('history_read_item')
    expect(toolNames).not.toContain('history_search')

    const historyTool = assembly.tools.find(t => t.name === 'history')
    if (historyTool === undefined) throw new Error('history tool is not registered')
    // Independent expected description: written out rather than imported.
    expect(historyTool.description).toBe(
      'Retrieve original messages, events, and tool calls/results from the current session or its recorded ancestors when exact historical evidence is no longer in active context.',
    )
    const parameters = historyTool.parameters as unknown as HistoryToolParametersView
    expect(parameters).toMatchObject({
      type: 'object',
      additionalProperties: false,
      required: ['request'],
    })
    expect(parameters.oneOf).toBeUndefined()
    expect(Object.keys(parameters.properties)).toEqual(['request'])

    const requestSchema = parameters.properties.request
    expect(requestSchema.type).toBeUndefined()
    expect(requestSchema.oneOf).toHaveLength(2)

    const [itemBranch, itemsBranch] = requestSchema.oneOf

    // Branch 1: item
    expect(itemBranch).toMatchObject({
      type: 'object',
      additionalProperties: false,
    })
    expect(itemBranch.required.sort()).toEqual(['item_id', 'type'])
    expect(Object.keys(itemBranch.properties).sort()).toEqual([
      'item_id',
      'limit_chars',
      'offset_chars',
      'session_id',
      'type',
    ])
    expect(itemBranch.properties.type).toMatchObject({
      type: 'string',
      const: 'item',
      enum: ['item'],
    })

    // Branch 2: items
    expect(itemsBranch).toMatchObject({
      type: 'object',
      additionalProperties: false,
      required: ['type'],
    })
    expect(Object.keys(itemsBranch.properties).sort()).toEqual([
      'limit',
      'max_chars_per_item',
      'query',
      'recent_first',
      'role',
      'session_id',
      'tool_name',
      'type',
    ])
    expect(itemsBranch.properties.type).toMatchObject({
      type: 'string',
      const: 'items',
      enum: ['items'],
    })
    expect(itemsBranch.properties.role.enum).toEqual(['user', 'assistant', 'tool', 'system'])
  })

  it('serves list, search, and item reads over the index and the session log', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-routes')
    const session = newSession('sess-routes')
    announce(ctx, session)

    say(ctx, session, 'Alpha message')
    callTool(ctx, session, 'read', '{"path":"file.txt"}', 'c1')
    answerTool(ctx, session, 'c1', 'file content inside')
    say(ctx, session, 'Beta message')

    // 1. Default items query: the index keeps prose and the compact tool-call
    // description; a tool result keeps only its identity.
    const allItems = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, agent),
    )
    expect(allItems.items.map(item => item.item)).toEqual(['i0', 'i1', 'i2', 'i3'])
    expect(allItems.items.map(item => item.text)).toEqual(['Alpha message', 'read(path=file.txt)', '', 'Beta message'])

    // 2. Items with recent_first and limit.
    const listRes = valueOf<{ items: Array<{ text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', recent_first: true, limit: 2 } }, agent),
    )
    expect(listRes.items.map(item => item.text)).toEqual(['Beta message', ''])

    // 3. Query: the tool-call description is searchable, the tool result payload is not.
    const callQuery = valueOf<{ items: Array<{ item: string; text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'file.txt' } }, agent),
    )
    expect(callQuery.items.map(item => item.item)).toEqual(['i1'])
    expect(callQuery.items[0]?.text).toBe('read(path=file.txt)')
    // Matching is literal and case-insensitive.
    expect(
      valueOf<{ items: Array<{ item: string }> }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'FILE.TXT' } }, agent),
      ).items.map(item => item.item),
    ).toEqual(['i1'])
    expect(
      valueOf<{ items: unknown[] }>(
        await execute(ctx, 'history', { request: { type: 'items', query: 'file content' } }, agent),
      ).items,
    ).toHaveLength(0)

    // 4. Orthogonal combination: role filter + query.
    const roleQueryRes = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', role: 'user', query: 'message' } }, agent),
    )
    expect(roleQueryRes.items.map(item => item.item)).toEqual(['i0', 'i3'])

    // 5. Orthogonal combination: role filter without query.
    const roleOnlyRes = valueOf<{ items: Array<{ text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', role: 'user' } }, agent),
    )
    expect(roleOnlyRes.items.map(item => item.text)).toEqual(['Alpha message', 'Beta message'])

    // 6. Orthogonal combination: tool_name filter returns the call and its result identity.
    const toolRes = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', tool_name: 'read' } }, agent),
    )
    expect(toolRes.items.map(item => item.item)).toEqual(['i1', 'i2'])

    // 7. Exact item lookup by item_id: prose comes from the index.
    const readRes = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0' } }, agent),
    )
    expect(readRes.item).toBe('i0')
    expect(readRes.text).toBe('Alpha message')

    // 8. Exact item lookup of a tool result: the payload is read back from the session log.
    const resultRead = valueOf<{ item: string; text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i2' } }, agent),
    )
    expect(resultRead.item).toBe('i2')
    expect(resultRead.text).toBe('file content inside')

    // 9. Exact item lookup with character slicing.
    const readSlice = valueOf<{ item: string; text: string; truncated?: boolean }>(
      await execute(
        ctx,
        'history',
        { request: { type: 'item', item_id: 'i0', offset_chars: 0, limit_chars: 5 } },
        agent,
      ),
    )
    expect(readSlice.text).toBe('Alpha')
    expect(readSlice.truncated).toBe(true)
  })

  it('rejects invalid types, missing requests, and conflicting cross-variant combinations via schema', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-invalid')
    const session = newSession('sess-invalid')
    announce(ctx, session)
    say(ctx, session, 'hello world')

    // Missing required request property
    expect(errorOf(await execute(ctx, 'history', {}, agent))).toMatch(/missing required property "request"/)

    // Obsolete top-level flat parameters rejected as unknown properties under additionalProperties: false
    expect(errorOf(await execute(ctx, 'history', { operation: 'list' }, agent))).toMatch(/not a declared property/)
    expect(errorOf(await execute(ctx, 'history', { view: 'windows' }, agent))).toMatch(/not a declared property/)
    expect(errorOf(await execute(ctx, 'history', { unknown_key: 'foo' }, agent))).toMatch(/not a declared property/)

    // Unknown request type or invalid role enum rejected by schema oneOf validation
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'other' } }, agent))).toMatch(
      /must match exactly one oneOf branch/,
    )
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', role: 'superuser' } }, agent))).toMatch(
      /must match exactly one oneOf branch/,
    )

    // Empty query rejected by normalization
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', query: '' } }, agent))).toMatch(
      /query must not be empty/,
    )

    // Conflicting: item with query rejected by schema validation
    expect(
      errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0', query: 'hello' } }, agent)),
    ).toMatch(/must match exactly one oneOf branch/)

    // Conflicting: item with role or tool_name rejected by schema validation
    expect(
      errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0', role: 'user' } }, agent)),
    ).toMatch(/must match exactly one oneOf branch/)
    expect(
      errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0', tool_name: 'bash' } }, agent)),
    ).toMatch(/must match exactly one oneOf branch/)

    // Conflicting: item with list parameters (limit, recent_first, max_chars_per_item) rejected by schema validation
    expect(
      errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0', limit: 10 } }, agent)),
    ).toMatch(/must match exactly one oneOf branch/)
    expect(
      errorOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0', recent_first: true } }, agent)),
    ).toMatch(/must match exactly one oneOf branch/)
    expect(
      errorOf(
        await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0', max_chars_per_item: 200 } }, agent),
      ),
    ).toMatch(/must match exactly one oneOf branch/)

    // Conflicting: items with item-only parameters (offset_chars, limit_chars, item_id) rejected by schema validation
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', offset_chars: 10 } }, agent))).toMatch(
      /must match exactly one oneOf branch/,
    )
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', limit_chars: 10 } }, agent))).toMatch(
      /must match exactly one oneOf branch/,
    )
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'items', item_id: 'i0' } }, agent))).toMatch(
      /must match exactly one oneOf branch/,
    )

    // Item missing required item_id rejected by schema validation
    expect(errorOf(await execute(ctx, 'history', { request: { type: 'item' } }, agent))).toMatch(
      /must match exactly one oneOf branch/,
    )
  })

  it('guarantees freshness barrier execution before reading across all combinations without settle()', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-freshness')
    const session = newSession('sess-freshness')
    announce(ctx, session)

    // Append events with NO settle()
    say(ctx, session, 'fresh event 1')
    say(ctx, session, 'fresh event 2')

    // default items list barrier
    const list = valueOf<{ items: Array<{ text: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items' } }, agent),
    )
    expect(list.items).toHaveLength(2)

    // item_id read barrier
    const read = valueOf<{ text: string }>(
      await execute(ctx, 'history', { request: { type: 'item', item_id: 'i1' } }, agent),
    )
    expect(read.text).toBe('fresh event 2')

    // literal query barrier
    const search = valueOf<{ items: Array<{ item: string }> }>(
      await execute(ctx, 'history', { request: { type: 'items', query: 'fresh event' } }, agent),
    )
    expect(search.items).toHaveLength(2)
  })

  it('renders model-facing text correctly for all operations and combinations', async () => {
    const { ctx } = await setup()
    const agent = fakeAgent('sess-render')
    const session = newSession('sess-render')
    announce(ctx, session)
    say(ctx, session, 'rendered message')

    const listText = textOf(await execute(ctx, 'history', { request: { type: 'items' } }, agent))
    expect(listText).toContain('[id: i0]')
    expect(listText).toContain('rendered message')

    const readText = textOf(await execute(ctx, 'history', { request: { type: 'item', item_id: 'i0' } }, agent))
    expect(readText).toContain('rendered message')

    const searchText = textOf(await execute(ctx, 'history', { request: { type: 'items', query: 'rendered' } }, agent))
    expect(searchText).toContain('[id: i0')
    expect(searchText).toContain('rendered message')

    const noMatchText = textOf(
      await execute(ctx, 'history', { request: { type: 'items', query: 'nonexistent' } }, agent),
    )
    expect(noMatchText).toContain('No history matches for "nonexistent"')
  })

  it('reports renderer failures as errors instead of empty results', async () => {
    const ctx = new Context()
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)
    const stubEngine = {
      recordHistoryItems: () => {},
      listHistoryItems: () => [],
      getHistoryItem: () => null,
      searchHistory: () => [],
      renderHistoryReadItem: () => {
        throw new Error('Simulated render failure')
      },
      renderHistoryItems: () => {
        throw new Error('Simulated render failure')
      },
    }
    const recorder = new HistoryRecorder(4000, () => {}, stubEngine, DEFAULT_LIST_ITEMS)
    registerHistoryTools(ctx, recorder, {
      listItems: DEFAULT_LIST_ITEMS,
      maxListItems: MAX_LIST_ITEMS,
      charsPerItem: DEFAULT_LIST_CHARS,
    })
    const agent = fakeAgent('sess-render-fail')

    const result = await execute(ctx, 'history', { request: { type: 'items' } }, agent)
    expect(result.isError).toBe(true)
    expect(errorOf(result)).toMatch(/output\.render failed.*Simulated render failure/)
  })

  it('normalizes and classifies arguments once into the 2 internal HistoryRequest kinds', () => {
    const limits = {
      listItems: DEFAULT_LIST_ITEMS,
      maxListItems: MAX_LIST_ITEMS,
      charsPerItem: DEFAULT_LIST_CHARS,
    }

    // 1. item request kind
    const itemReq = normalizeHistoryRequest(
      { request: { type: 'item', item_id: 'i42', offset_chars: 10, limit_chars: 100, session_id: 'sess-b' } },
      limits,
    )
    expect(itemReq).toEqual({
      kind: 'item',
      itemId: 'i42',
      offsetChars: 10,
      limitChars: 100,
      sessionId: 'sess-b',
    })
    expect(presentHistoryRequest(itemReq)).toEqual({
      card: 'generic',
      title: 'Read history item i42',
      kind: 'read',
      rawInput: 'i42',
    })

    // 2. items request kind (default parameters + clamping)
    const itemsReqDefault = normalizeHistoryRequest({ request: { type: 'items' } }, limits)
    expect(itemsReqDefault).toEqual({
      kind: 'items',
      query: undefined,
      role: undefined,
      toolName: undefined,
      limit: DEFAULT_LIST_ITEMS,
      recentFirst: false,
      maxCharsPerItem: DEFAULT_LIST_CHARS,
      sessionId: undefined,
    })
    expect(presentHistoryRequest(itemsReqDefault)).toEqual({
      card: 'generic',
      title: 'List history items',
      kind: 'search',
    })

    // 3. items request kind with query and filters
    const itemsReqSearch = normalizeHistoryRequest(
      {
        request: {
          type: 'items',
          query: 'cache miss',
          role: 'user',
          tool_name: 'read',
          limit: 10,
          recent_first: true,
          max_chars_per_item: 250,
        },
      },
      limits,
    )
    expect(itemsReqSearch).toEqual({
      kind: 'items',
      query: 'cache miss',
      role: 'user',
      toolName: 'read',
      limit: 10,
      recentFirst: true,
      maxCharsPerItem: 250,
      sessionId: undefined,
    })
    expect(presentHistoryRequest(itemsReqSearch)).toEqual({
      card: 'generic',
      title: 'Search history for cache miss',
      kind: 'search',
      rawInput: 'cache miss',
    })

    // 4. normalization rejection without valid request object
    expect(() => normalizeHistoryRequest(undefined, limits)).toThrow('history tool requires a "request" object')
    expect(() => normalizeHistoryRequest({}, limits)).toThrow('history tool requires a "request" object')
    expect(() => normalizeHistoryRequest({ request: null }, limits)).toThrow('history tool requires a "request" object')
    expect(() => normalizeHistoryRequest({ request: { type: 'unknown' } }, limits)).toThrow(
      'unknown history request type: unknown',
    )
  })
})
