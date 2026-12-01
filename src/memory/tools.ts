/**
 * Model-facing tools for long-term memory integration.
 * @module dsh-continuity/memory/tools
 */

import {
  ToolArgsError,
  assertSupportedJsonSchema,
  validateJsonSchemaValue,
  type ToolCallView,
  type ToolDefinition,
} from '@deepseek-ai/dsh-tools'
import type {
  NativeReflectResponse,
  NativeSearchHit,
  NativeSearchResponse,
  NativeViewDetail,
  NativeViewSummary,
} from '../native-engine.js'

export type MemoryViewName = (typeof MEMORY_VIEW_NAMES)[number]

export interface MemoryQueryBackend {
  search(query: string, limit?: number): Promise<NativeSearchResponse>
  reflect(query: string): Promise<NativeReflectResponse>
  listViews(): readonly NativeViewSummary[]
  getView(name: string): NativeViewDetail | null
}

export interface MemoryToolsConfig {
  readonly backend: MemoryQueryBackend
  readonly searchLimit?: number
  readonly getSearchLimit?: () => number
}

export interface MemorySearchRequest {
  readonly type: 'search'
  readonly query: string
  readonly limit?: number | undefined
}

export interface MemoryExpandRequest {
  readonly type: 'expand'
  readonly query: string
}

export interface MemoryBrowseRequest {
  readonly type: 'browse'
  readonly view?: MemoryViewName | undefined
}

export type MemoryRequest = MemorySearchRequest | MemoryExpandRequest | MemoryBrowseRequest

export function registerMemoryTools(
  ctx: { tools: { register(tool: ToolDefinition): () => void } },
  config: MemoryToolsConfig,
): () => void {
  const parametersSchema: Record<string, unknown> = buildMemoryParametersSchema(config.searchLimit ?? 5)
  assertSupportedJsonSchema(parametersSchema)

  const definition: ToolDefinition = {
    name: 'memory',
    description:
      'Retrieve durable project knowledge consolidated across sessions, including decisions, architecture, conventions, commands, and configurations. ' +
      'Use request.type="search" for targeted retrieval, "expand" for detailed context and rationale, and "browse" for structured navigation.',
    parameters: parametersSchema,
    output: {
      schema: { type: 'string' as const },
      render: (_args: unknown, value: string) => [{ type: 'text' as const, text: value }],
    },
    async execute(args: unknown) {
      const violations = validateJsonSchemaValue(parametersSchema, args, '')
      if (violations.length > 0) throw new ToolArgsError(violations)

      const req = normalizeMemoryRequest(args)
      switch (req.type) {
        case 'browse':
          return executeBrowse(req, config)
        case 'expand':
          return executeExpand(req, config)
        case 'search':
          return executeSearch(req, config)
      }
    },
    presentCall: (args: unknown) => {
      const violations = validateJsonSchemaValue(parametersSchema, args, '')
      if (violations.length > 0) return undefined
      try {
        return presentMemoryRequest(normalizeMemoryRequest(args))
      } catch {
        return undefined
      }
    },
    isConcurrencySafe: () => true,
  }
  const unregMemory = ctx.tools.register(definition)

  return () => {
    unregMemory?.()
  }
}

/**
 * Single normalization layer between model-visible arguments and the
 * internal MemoryRequest model. Throws on anything that is not a
 * well-formed request, so an unrecognized type can never silently fall
 * through to a generic card.
 */
export function normalizeMemoryRequest(args: unknown): MemoryRequest {
  if (!isRecord(args) || !isRecord(args.request)) {
    throw new Error('memory tool requires a "request" object')
  }
  const req = args.request
  switch (req.type) {
    case 'search':
      if (typeof req.query !== 'string') throw new Error('search request requires query')
      return {
        type: 'search',
        query: req.query,
        ...(typeof req.limit === 'number' ? { limit: req.limit } : {}),
      }
    case 'expand':
      if (typeof req.query !== 'string') throw new Error('expand request requires query')
      return { type: 'expand', query: req.query }
    case 'browse':
      if (req.view !== undefined && !isMemoryViewName(req.view)) {
        throw new Error(`unknown memory view: ${typeof req.view === 'string' ? req.view : JSON.stringify(req.view)}`)
      }
      return {
        type: 'browse',
        ...(req.view !== undefined ? { view: req.view } : {}),
      }
    default:
      throw new Error(`unknown memory request type: ${String(req.type)}`)
  }
}

/**
 * Request→card mapping derived from the normalized MemoryRequest shared
 * with execute. Exhaustive over the supported request types.
 */
export function presentMemoryRequest(req: MemoryRequest): ToolCallView {
  switch (req.type) {
    case 'browse':
      return {
        card: 'generic' as const,
        kind: 'read' as const,
        title: req.view ? `Memory browse: ${req.view}` : 'Memory navigation views',
        ...(req.view !== undefined && { rawInput: req.view }),
      }
    case 'expand':
      return {
        card: 'generic' as const,
        kind: 'read' as const,
        title: `Memory expand: ${req.query}`,
        rawInput: req.query,
      }
    case 'search':
      return {
        card: 'generic' as const,
        kind: 'read' as const,
        title: `Memory search: ${req.query}`,
        rawInput: req.query,
      }
  }
}

export function formatSearchHits(hits: readonly NativeSearchHit[]): string {
  if (hits.length === 0) return 'No relevant memory found.'
  return hits
    .map(hit => {
      const header = [hit.id ? `[${hit.id}]` : '', hit.title].filter(Boolean).join(' ')
      const content = extractCompactSnippet(hit.content.trim(), hit.title)
      const score = ` (score: ${hit.score.toFixed(1)})`
      const statusNote =
        hit.status === 'superseded' ? ` [SUPERSEDED${hit.superseded_by ? ` by [[${hit.superseded_by}]]` : ''}]` : ''
      const wikilinks =
        hit.wikilinks.length > 0 ? `\nLinks: ${hit.wikilinks.map(link => `[[${link}]]`).join(', ')}` : ''
      const headingLine = header ? `### ${header}${statusNote}${score}` : `### Memory${statusNote}${score}`
      return content ? `${headingLine}\n${content}${wikilinks}` : `${headingLine}${wikilinks}`
    })
    .join('\n\n')
}

/**
 * Extract compact snippet from note content for memory.search.
 * Keeps Summary and limited Facts / core overview while omitting
 * frontmatter, Durable Findings, Invariants, Sources, and other full-doc structures.
 */
export function extractCompactSnippet(rawContent: string, title?: string): string {
  if (!rawContent.trim()) return ''

  const withoutTitle = stripRedundantTitle(stripFrontmatter(rawContent), title)
  if (!withoutTitle) return ''

  const sections = parseMarkdownSections(withoutTitle)
  if (sections.length === 0) return ''

  // If there are no Markdown subheadings (e.g. raw text or short note), return bounded text.
  if (sections.length === 1 && sections[0]?.heading === null) {
    return truncateProse(sections[0].lines.join('\n'), 600)
  }

  const snippetParts: string[] = []

  for (const sec of sections) {
    const normHeading = sec.heading?.toLowerCase() ?? ''
    if (normHeading !== 'summary' && normHeading !== 'facts' && sec.heading !== null) {
      continue
    }
    const bodyText = sec.lines.join('\n').trim()
    if (!bodyText) continue

    if (normHeading === 'summary') {
      snippetParts.push(`**Summary:** ${bodyText}`)
    } else if (normHeading === 'facts') {
      const keptFacts: string[] = []
      for (const line of bodyText.split(/\r?\n/)) {
        const fact = line.trim()
        if (fact.startsWith('- ') || fact.startsWith('* ')) keptFacts.push(fact)
        if (keptFacts.length === 3) break
      }
      if (keptFacts.length > 0) {
        snippetParts.push(`**Facts:**\n${keptFacts.join('\n')}`)
      } else {
        snippetParts.push(`**Facts:** ${truncateProse(bodyText, 250)}`)
      }
    } else {
      snippetParts.push(truncateProse(bodyText, 400))
    }
  }

  if (snippetParts.length === 0) {
    for (const sec of sections) {
      const bodyText = sec.lines.join('\n').trim()
      if (bodyText) {
        const prefix = sec.heading ? `**${sec.heading}:** ` : ''
        snippetParts.push(`${prefix}${truncateProse(bodyText, 350)}`)
        break
      }
    }
  }

  return snippetParts.join('\n\n').trim()
}

export function buildMemoryParametersSchema(fallbackLimit = 5) {
  return {
    type: 'object' as const,
    properties: {
      request: {
        description:
          'The memory request: search (keyword/semantic search), expand (deep multi-hop reasoning), or browse (structured views).',
        oneOf: [
          {
            type: 'object' as const,
            description: 'Search long-term project memory for relevant facts, decisions, or conventions.',
            properties: {
              type: {
                type: 'string' as const,
                const: 'search' as const,
                enum: ['search'] as const,
                description: 'Request type: search memory.',
              },
              query: {
                type: 'string' as const,
                description: 'English search query or question.',
              },
              limit: {
                type: 'integer' as const,
                default: fallbackLimit,
                description: 'Search only: maximum results.',
              },
            },
            required: ['type', 'query'],
            additionalProperties: false as const,
          },
          {
            type: 'object' as const,
            description: 'Deep multi-hop reasoning and reflection over project memory with cited notes.',
            properties: {
              type: {
                type: 'string' as const,
                const: 'expand' as const,
                enum: ['expand'] as const,
                description: 'Request type: expand query.',
              },
              query: {
                type: 'string' as const,
                description: 'Complex English query or question requiring multi-step reasoning.',
              },
            },
            required: ['type', 'query'],
            additionalProperties: false as const,
          },
          {
            type: 'object' as const,
            description: 'Inspect structured project navigation views (or omit view to list available views).',
            properties: {
              type: {
                type: 'string' as const,
                const: 'browse' as const,
                enum: ['browse'] as const,
                description: 'Request type: browse navigation views.',
              },
              view: {
                type: 'string' as const,
                enum: MEMORY_VIEW_NAMES,
                description: 'Specific view to read. Omit to list all available navigation views.',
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

const MEMORY_VIEW_NAMES = ['architecture', 'concepts', 'conventions', 'decisions'] as const

const EXCLUDED_SECTION_HEADINGS = new Set([
  'durable findings',
  'invariants & rules',
  'invariants and rules',
  'invariants',
  'sources',
  'evidence & context',
  'evidence and context',
  'unverified claims',
  'wikilinks',
  'concepts & wikilinks',
  'proposals',
])

interface MarkdownSection {
  heading: string | null
  lines: string[]
}

async function executeSearch(req: MemorySearchRequest, config: MemoryToolsConfig): Promise<string> {
  const query = req.query.trim()
  if (!query) return 'Error: query cannot be empty.'
  const fallbackLimit = config.getSearchLimit?.() ?? config.searchLimit ?? 5
  const limit = clamp(req.limit, 1, 50, fallbackLimit)
  try {
    const data = await config.backend.search(query, limit)
    return formatSearchHits(data.hits)
  } catch (error) {
    return `Memory search failed: ${String(error)}`
  }
}

async function executeBrowse(req: MemoryBrowseRequest, config: MemoryToolsConfig): Promise<string> {
  const view = req.view?.trim().toLowerCase() ?? ''
  try {
    if (view) {
      const detail = config.backend.getView(view)
      if (!detail) return `Memory view lookup failed: unknown view "${view}"`
      return detail.markdown || 'No view content available.'
    }
    const list = config.backend.listViews()
    if (list.length === 0) return 'No project navigation views available.'
    const lines = [
      '# Project Memory Navigation Views',
      '',
      'Use `memory` with request.type="browse" and a specific view name to inspect details:',
      ...list.map(v => `- **\`${v.name}\`** (${v.title}): ${v.description}`),
    ]
    return lines.join('\n')
  } catch (error) {
    return `Memory view lookup failed: ${String(error)}`
  }
}

async function executeExpand(req: MemoryExpandRequest, config: MemoryToolsConfig): Promise<string> {
  const query = req.query.trim()
  if (!query) return 'Error: query cannot be empty for expand mode.'
  try {
    const data = await config.backend.reflect(query)
    const answer = data.answer || 'No answer produced by reflection.'
    const notes =
      data.cited_notes.length > 0 ? `\n\n**Cited Sources:** ${data.cited_notes.map(id => `[[${id}]]`).join(', ')}` : ''
    const fastPathNote = data.routed_fast_path ? ' *(Resolved via search fast-path)*' : ''
    return `${answer}${notes}${fastPathNote}`
  } catch (error) {
    return `Memory reflection failed: ${String(error)}`
  }
}

function parseMarkdownSections(markdown: string): MarkdownSection[] {
  const lines = markdown.split(/\r?\n/)
  const sections: MarkdownSection[] = []
  let currentHeading: string | null = null
  let currentLines: string[] = []
  let excluded = false

  const saveCurrentSection = () => {
    if (excluded || (currentHeading === null && currentLines.length === 0)) return
    sections.push({ heading: currentHeading, lines: currentLines })
  }

  for (const line of lines) {
    const headingMatch = line.match(/^(#{2,6})\s+(.*)$/)
    if (headingMatch) {
      saveCurrentSection()
      currentHeading = headingMatch[2]?.trim() ?? ''
      currentLines = []
      excluded = EXCLUDED_SECTION_HEADINGS.has(currentHeading.toLowerCase())
    } else if (!excluded) {
      currentLines.push(line)
    }
  }

  saveCurrentSection()
  return sections
}

function stripFrontmatter(text: string): string {
  const trimmed = text.trimStart()
  if (!trimmed.startsWith('---')) return text
  const match = trimmed.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/)
  return match ? trimmed.slice(match[0].length).trimStart() : text
}

function stripRedundantTitle(text: string, title?: string): string {
  if (!text) return ''
  const trimmed = text.trim()
  const match = trimmed.match(/^#\s+(.*?)(?:\r?\n+|$)/)
  if (match) {
    const heading = match[1]?.trim().toLowerCase()
    const cleanTitle = title?.trim().toLowerCase()
    if (!cleanTitle || heading === cleanTitle) {
      return trimmed.slice(match[0].length).trim()
    }
  }
  return trimmed
}

function truncateProse(text: string, maxLen: number): string {
  const trimmed = text.trim()
  if (trimmed.length <= maxLen) return trimmed
  return `${trimmed.slice(0, maxLen).trimEnd()}...`
}

function clamp(value: number | undefined, min: number, max: number, fallback: number): number {
  const n = value !== undefined && Number.isFinite(value) ? Math.floor(value) : fallback
  return Math.max(min, Math.min(max, n))
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isMemoryViewName(value: unknown): value is MemoryViewName {
  return typeof value === 'string' && MEMORY_VIEW_NAMES.some(name => name === value)
}
