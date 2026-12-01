import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import {
  buildHistoryParametersSchema,
  DEFAULT_LIST_CHARS,
  DEFAULT_LIST_ITEMS,
  MAX_LIST_ITEMS,
  normalizeHistoryRequest,
} from '../../src/history/history-tools.js'

const defaultLimits = {
  listItems: DEFAULT_LIST_ITEMS,
  maxListItems: MAX_LIST_ITEMS,
  charsPerItem: DEFAULT_LIST_CHARS,
}

function baselineJson(): string {
  return readFileSync(new URL('../fixtures/history-schema.baseline.json', import.meta.url), 'utf8')
}

describe('history request model consolidation', () => {
  it('emits byte-identical model-visible JSON schema', () => {
    const schema = buildHistoryParametersSchema(defaultLimits)
    expect(JSON.stringify(schema)).toBe(baselineJson())
  })

  it('keeps single-member const+enum discriminators byte-identical', () => {
    const schema = buildHistoryParametersSchema(defaultLimits)
    const branches = schema.properties.request.oneOf
    expect(branches).toHaveLength(2)
    const [itemBranch, itemsBranch] = branches
    if (!itemBranch || !itemsBranch) throw new Error('expected two request branches')
    expect(itemBranch.properties.type).toEqual({
      type: 'string',
      const: 'item',
      enum: ['item'],
      description: 'Read a single history item by its ID.',
    })
    expect(itemsBranch.properties.type).toEqual({
      type: 'string',
      const: 'items',
      enum: ['items'],
      description: 'Request type: browse or search items.',
    })
    // Only the `items` branch carries the role selector; narrow to it before reading the enum.
    if (!('role' in itemsBranch.properties)) throw new Error('items branch must declare a role selector')
    expect(itemsBranch.properties.role.enum).toEqual(['user', 'assistant', 'tool', 'system'])
  })

  it('normalizes the two kinds without changing accept/reject behavior', () => {
    // item with all fields
    expect(
      normalizeHistoryRequest(
        { request: { type: 'item', item_id: 'i1', offset_chars: 0, limit_chars: 5 } },
        defaultLimits,
      ),
    ).toEqual({
      kind: 'item',
      itemId: 'i1',
      offsetChars: 0,
      limitChars: 5,
      sessionId: undefined,
    })
    // items defaults + clamping
    expect(normalizeHistoryRequest({ request: { type: 'items' } }, defaultLimits)).toMatchObject({
      kind: 'items',
      limit: DEFAULT_LIST_ITEMS,
      recentFirst: false,
      maxCharsPerItem: DEFAULT_LIST_CHARS,
    })
    expect(normalizeHistoryRequest({ request: { type: 'items', limit: 10_000 } }, defaultLimits)).toMatchObject({
      limit: MAX_LIST_ITEMS,
    })
  })

  it('rejects the same invalid inputs as before', () => {
    expect(() => normalizeHistoryRequest(undefined, defaultLimits)).toThrow('history tool requires a "request" object')
    expect(() => normalizeHistoryRequest({ request: { type: 'unknown' } }, defaultLimits)).toThrow(
      'unknown history request type: unknown',
    )
    expect(() => normalizeHistoryRequest({ request: { type: 'windows' } }, defaultLimits)).toThrow(
      'unknown history request type: windows',
    )
    expect(() => normalizeHistoryRequest({ request: { type: 'item' } }, defaultLimits)).toThrow(
      'item request requires item_id',
    )
    expect(() => normalizeHistoryRequest({ request: { type: 'item', item_id: '' } }, defaultLimits)).toThrow(
      'item request requires item_id',
    )
    expect(() => normalizeHistoryRequest({ request: { type: 'items', query: '' } }, defaultLimits)).toThrow(
      'query must not be empty',
    )
    expect(() =>
      normalizeHistoryRequest({ request: { type: 'item', item_id: 'i1', offset_chars: -1 } }, defaultLimits),
    ).toThrow('offset_chars must be a non-negative integer')
    expect(() =>
      normalizeHistoryRequest({ request: { type: 'item', item_id: 'i1', limit_chars: 0 } }, defaultLimits),
    ).toThrow('limit_chars must be a positive integer')
    expect(() => normalizeHistoryRequest({ request: { type: 'items', max_chars_per_item: 0 } }, defaultLimits)).toThrow(
      'max_chars_per_item must be a positive integer',
    )
  })

  it('does not tighten role validation in normalization (schema rejects, normalize passes through)', () => {
    const schema = buildHistoryParametersSchema(defaultLimits)
    const invalid = { request: { type: 'items', role: 'human' } }
    // Model-visible schema rejects the invalid role.
    expect(validateJsonSchemaValue(schema, invalid, '').length).toBeGreaterThan(0)
    // Normalization itself stays permissive (no new runtime check); validated callers constrain role.
    const req = normalizeHistoryRequest(invalid, defaultLimits)
    expect(req.kind).toBe('items')
    // `role` is typed as the validated union, but normalization forwards whatever string
    // the caller supplied, so assert the passthrough on the value rather than re-typing it.
    expect(req).toMatchObject({ role: 'human' })
  })
})
