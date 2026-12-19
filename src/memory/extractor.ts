/**
 * Single post-turn memory extraction via DSH `ctx.llm`.
 *
 * Non-Gemini sessions reuse the live session's `[...surfaceMessages, prompt]`
 * prefix cache directly. Gemini sessions route to the user-configured
 * `memory.extractModel` (or skip when unset) using an append-only, plain-text
 * projection of the current context window (user messages, reasoning / thought
 * summaries, tool calls, tool results, and replies) so Gemini's account-scoped
 * KV prefix cache is never branched while the external extract model keeps its
 * own prefix cache warm across turns.
 *
 * @module dsh-continuity/memory/extractor
 */

import {
  createAssistantMessage,
  createUserMessage,
  type GenerateOptions,
  type LlmCallConfig,
  type LlmRuntime,
  type Message,
  type ReasoningEffortId,
  type ToolHistory,
  type ToolSchema,
} from '@deepseek-ai/dsh-llm'
import { SessionId, type Session, type SessionEvent } from '@deepseek-ai/dsh-session'
import type { MemoryLanguage, ModelRouteConfig } from '../config.js'
import { historyEventOf, isIndexedUserSource } from '../history/history-event.js'
import { buildEntries, surfaceEvents } from '../session-runtime.js'
import { parseLlmJsonObject } from './json-repair.js'
import { resolveModelRoute, streamBlocks, type MemoryLlmPurpose, type StreamedBlocks } from './llm.js'

export const EXTERNAL_EXTRACTION_SYSTEM_PROMPT = [
  'You observe a conversation window between a user and an AI assistant to extract durable project/user knowledge.',
  'Assistant messages may contain `<thinking>` blocks (model thinking or thought summaries) and `<tool_call>` blocks; user messages may contain `<tool_result>` blocks.',
  'Follow the final extraction instruction strictly: return ONLY one raw JSON object and never invoke tools.',
].join('\n')

const MAX_EXTERNAL_TOOL_RESULT_CHARS = 32_000

export interface ExtractedDailyCard {
  readonly topic: string
  readonly title: string
  readonly summary: string
  readonly facts: readonly string[]
  readonly wikilinks: readonly string[]
}

export type ExtractionOutcome =
  | { readonly ok: true; readonly card: ExtractedDailyCard | null }
  | { readonly ok: false; readonly error: string }

export interface ExtractFromSessionOptions {
  readonly llm: Pick<LlmRuntime, 'stream'>
  readonly session: Session
  readonly callConfig?: Readonly<LlmCallConfig>
  readonly extractModel?: ModelRouteConfig
  readonly language: MemoryLanguage
  readonly signal?: AbortSignal
}

/**
 * Gemini's implicit KV prefix cache drops the conversation body back to
 * `systemInstruction` when a post-turn extraction branches off the live session
 * prefix on the same account.
 */
export function isGeminiModel(model: string): boolean {
  const normalized = model.trim().toLowerCase()
  const bare = normalized.includes('/') ? normalized.slice(normalized.lastIndexOf('/') + 1) : normalized
  return bare === 'gemini' || bare.startsWith('gemini-') || bare.startsWith('gemini.') || bare.startsWith('gemini_')
}

export async function extractDailyCardFromSession(options: ExtractFromSessionOptions): Promise<ExtractionOutcome> {
  const { session } = options
  const header = session.requestHeader()
  const callConfig = options.callConfig ?? header?.config
  if (!callConfig) return { ok: true, card: null }

  const instruction = buildExtractionInstruction(options.language)
  const prompt = createUserMessage({
    content: [{ type: 'text', text: instruction }],
    source: { kind: 'user' },
  })

  let request: GenerateOptions<MemoryLlmPurpose>
  if (isGeminiModel(callConfig.model)) {
    const externalRoute = resolveModelRoute(options.extractModel ?? {})
    if (!externalRoute) return { ok: true, card: null }
    const windowMessages = buildWindowExtractMessages(session, externalRoute)
    if (windowMessages.length === 0) return { ok: true, card: null }
    request = {
      provider: externalRoute.provider,
      model: externalRoute.model,
      system: EXTERNAL_EXTRACTION_SYSTEM_PROMPT,
      messages: [...windowMessages, prompt],
      sessionId: SessionId(`${session.id}:memory-extract`),
      purpose: 'memory-extract',
      ...(externalRoute.reasoningEffort ? { reasoningEffort: externalRoute.reasoningEffort as ReasoningEffortId } : {}),
      ...(options.signal ? { signal: options.signal } : {}),
    }
  } else {
    const entries = buildEntries(session, surfaceEvents(session))
    const surfaceMessages = entries.map(entry => entry.message).filter((m): m is Message => m !== null)
    if (surfaceMessages.length === 0) return { ok: true, card: null }
    const tools: readonly ToolSchema[] | undefined = header?.tools
    const toolHistory: ToolHistory = session.toolHistory()
    request = {
      ...callConfig,
      messages: [...surfaceMessages, prompt],
      toolHistory,
      sessionId: session.id,
      purpose: 'memory-extract',
      ...(tools !== undefined ? { tools: [...tools] } : {}),
      ...(options.signal ? { signal: options.signal } : {}),
    }
  }

  let result: StreamedBlocks
  try {
    result = await streamBlocks(options.llm, request)
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) }
  }

  if (result.finish.kind !== 'stop') {
    if (result.finish.kind === 'tool-calls') {
      return { ok: false, error: 'model returned a tool call instead of JSON' }
    }
    if (result.finish.kind === 'max-tokens') {
      return { ok: false, error: 'extraction answer was truncated at max-tokens' }
    }
    return { ok: false, error: result.finish.failure.message }
  }

  return parseExtractedCard(result.text)
}

/**
 * Project the current context window (`session.surface`) into a deterministic,
 * append-only plain-text message list suitable for an external extraction model.
 *
 * Preserves informative user messages, assistant reasoning / thought summaries,
 * tool calls, tool results, and assistant replies while stripping injected
 * boilerplate (`runtime-context`, `time-context`, etc.) and provider-private
 * `replayState` so prefix caching on the external model stays warm across turns.
 */
export function buildWindowExtractMessages(
  session: Session,
  route: { readonly provider: string; readonly model: string },
): Message[] {
  const messages: Message[] = []
  for (const event of surfaceEvents(session)) {
    const projected = projectSurfaceEventForExtract(event, route)
    if (projected) messages.push(projected)
  }
  return messages
}

export function buildExtractionInstruction(language: MemoryLanguage): string {
  const langLine =
    language === 'zh'
      ? 'Write title, summary, and facts in concise Simplified Chinese (keep technical identifiers/paths/symbols in English).'
      : 'Write title, summary, and facts in concise English (preserve exact identifiers/paths/symbols).'

  return [
    'Extract durable project/user knowledge from the work just completed as one valid JSON object.',
    'If nothing durable or reusable was discovered (routine edits, transient status, chit-chat, or already-known facts), return:',
    '{"skip":true}',
    '',
    'Otherwise return:',
    '{"skip":false,"topic":"short-ascii-slug","title":"Concise title","summary":"1-2 sentence summary","facts":["Self-contained durable fact with scope, conditions, and concrete evidence location"],"wikilinks":["related-topic"]}',
    '',
    'Include only new or materially revised, non-obvious knowledge future sessions can reuse: invariants, verified root causes, architectural constraints, runtime behaviors, user preferences, or reusable procedures.',
    'Exclude transient progress, test pass counts, routine file edits, speculation, and generic advice.',
    langLine,
    'Keep `topic` strictly lowercase ASCII kebab-case (2-5 words).',
    'Return ONLY raw JSON without commentary. Do not call tools.',
  ].join('\n')
}

export function parseExtractedCard(raw: string): ExtractionOutcome {
  let obj: Record<string, unknown>
  try {
    obj = parseLlmJsonObject(raw)
  } catch (error) {
    return { ok: false, error: `invalid extraction JSON: ${error instanceof Error ? error.message : String(error)}` }
  }
  if (obj.skip === true) return { ok: true, card: null }

  const facts = trimmedStrings(obj.facts)
  const summary = typeof obj.summary === 'string' ? obj.summary.trim() : ''
  const title = typeof obj.title === 'string' ? obj.title.trim() : ''
  const topic = typeof obj.topic === 'string' ? obj.topic.trim() : ''
  const wikilinks = trimmedStrings(obj.wikilinks)

  if (facts.length === 0 && !summary) {
    return { ok: true, card: null }
  }

  return {
    ok: true,
    card: {
      topic: topic || title || 'general',
      title: title || topic || 'Session memory',
      summary: summary || facts[0] || title,
      facts,
      wikilinks,
    },
  }
}

function projectSurfaceEventForExtract(
  event: SessionEvent,
  route: { readonly provider: string; readonly model: string },
): Message | undefined {
  const data = asRecord(event.data)
  if (!data) return undefined

  if (event.type === 'compaction/summary') {
    const text = historyEventOf(event)?.text.trim() ?? ''
    if (!text) return undefined
    return createUserMessage({
      content: [{ type: 'text', text: `[Compaction Summary]\n${text}` }],
      source: { kind: 'user' },
    })
  }

  if (event.type === 'user/message') {
    const source = asRecord(data['source'])
    const kind = typeof source?.['kind'] === 'string' ? source['kind'] : undefined
    if (!isIndexedUserSource(kind)) return undefined
    const text = renderUserOrToolContent(data['content']).trim()
    if (!text) return undefined
    return createUserMessage({
      content: [{ type: 'text', text }],
      source: { kind: 'user' },
    })
  }

  if (event.type === 'assistant/message') {
    const message = asRecord(data['message'])
    const content = message?.['content']
    if (!Array.isArray(content)) return undefined
    const parts: string[] = []
    for (const block of content) {
      const rec = asRecord(block)
      if (!rec) continue
      if (rec['type'] === 'reasoning' && typeof rec['text'] === 'string') {
        const thought = rec['text'].trim()
        if (thought) parts.push(`<thinking>\n${thought}\n</thinking>`)
      } else if (rec['type'] === 'tool-call' && typeof rec['name'] === 'string') {
        const id = typeof rec['id'] === 'string' && rec['id'].trim() ? ` id="${rec['id'].trim()}"` : ''
        const args = formatToolArguments(rec['arguments'] ?? rec['input'])
        parts.push(`<tool_call name="${rec['name']}"${id}>\n${args}\n</tool_call>`)
      } else if (rec['type'] === 'text' && typeof rec['text'] === 'string') {
        const reply = rec['text'].trim()
        if (reply) parts.push(reply)
      }
    }
    if (parts.length === 0) return undefined
    return createAssistantMessage({
      content: [{ type: 'text', text: parts.join('\n\n') }],
      source: { provider: route.provider, model: route.model },
    })
  }

  if (event.type === 'tool/result') {
    const message = asRecord(data['message'])
    if (!message) return undefined
    const callId = typeof message['toolCallId'] === 'string' ? message['toolCallId'].trim() : ''
    const errorRec = asRecord(data['error'])
    const errorName = typeof errorRec?.['name'] === 'string' ? errorRec['name'] : undefined
    const isError = errorName !== undefined || message['isError'] === true
    const body = truncateDeterministic(
      renderUserOrToolContent(message['content']).trim(),
      MAX_EXTERNAL_TOOL_RESULT_CHARS,
    )
    if (!body && !isError) return undefined
    const idAttr = callId ? ` call_id="${callId}"` : ''
    const errAttr = errorName ? ` error="${errorName}"` : isError ? ' error="true"' : ''
    return createUserMessage({
      content: [{ type: 'text', text: `<tool_result${idAttr}${errAttr}>\n${body}\n</tool_result>` }],
      source: { kind: 'user' },
    })
  }

  return undefined
}

function renderUserOrToolContent(content: unknown): string {
  if (!Array.isArray(content)) return ''
  const parts: string[] = []
  for (const block of content) {
    const rec = asRecord(block)
    if (!rec) continue
    if (rec['type'] === 'text' && typeof rec['text'] === 'string') {
      if (rec['text']) parts.push(rec['text'])
    } else if (rec['type'] === 'image') {
      const att = asRecord(rec['attachment'])
      const label =
        typeof att?.['name'] === 'string'
          ? att['name']
          : typeof att?.['attachmentId'] === 'string'
            ? att['attachmentId']
            : 'image'
      parts.push(`[image: ${label}]`)
    } else if (rec['type'] === 'file') {
      const att = asRecord(rec['attachment'])
      const label =
        typeof att?.['name'] === 'string'
          ? att['name']
          : typeof att?.['attachmentId'] === 'string'
            ? att['attachmentId']
            : 'file'
      parts.push(`[file: ${label}]`)
    }
  }
  return parts.join('\n')
}

function formatToolArguments(raw: unknown): string {
  if (typeof raw === 'string') return raw.trim()
  if (raw === undefined || raw === null) return '{}'
  try {
    return JSON.stringify(raw)
  } catch {
    return '{}'
  }
}

function truncateDeterministic(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text
  return `${text.slice(0, maxChars).trimEnd()}\n...[truncated]`
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : undefined
}

function trimmedStrings(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  const out: string[] = []
  for (const item of value) {
    if (typeof item !== 'string') continue
    const trimmed = item.trim()
    if (trimmed) out.push(trimmed)
  }
  return out
}
