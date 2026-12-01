/**
 * Single prefix-cached post-turn memory extraction via DSH `ctx.llm`.
 *
 * Replaces the V1 two-LLM-call pipeline (`findings.ts` + `daemon/worker.rs`) with
 * one prefix-cached call over the session surface that emits a structured daily card
 * (or `{ skip: true }` when nothing durable happened).
 *
 * @module dsh-continuity/memory/extractor
 */

import {
  createUserMessage,
  type GenerateOptions,
  type LlmCallConfig,
  type LlmRuntime,
  type Message,
  type ToolHistory,
  type ToolSchema,
} from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import type { MemoryLanguage } from '../config.js'
import { buildEntries, surfaceEvents } from '../session-runtime.js'
import { parseLlmJsonObject } from './json-repair.js'
import { streamBlocks, type MemoryLlmPurpose, type StreamedBlocks } from './llm.js'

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
  readonly language: MemoryLanguage
  readonly signal?: AbortSignal
}

export async function extractDailyCardFromSession(options: ExtractFromSessionOptions): Promise<ExtractionOutcome> {
  const { session } = options
  const header = session.requestHeader()
  const callConfig = options.callConfig ?? header?.config
  if (!callConfig) return { ok: true, card: null }

  const entries = buildEntries(session, surfaceEvents(session))
  const surfaceMessages = entries.map(entry => entry.message).filter((m): m is Message => m !== null)
  if (surfaceMessages.length === 0) return { ok: true, card: null }

  const instruction = buildExtractionInstruction(options.language)
  const prompt = createUserMessage({
    content: [{ type: 'text', text: instruction }],
    source: { kind: 'user' },
  })
  const tools: readonly ToolSchema[] | undefined = header?.tools
  const toolHistory: ToolHistory = session.toolHistory()
  const request: GenerateOptions<MemoryLlmPurpose> = {
    ...callConfig,
    messages: [...surfaceMessages, prompt],
    toolHistory,
    sessionId: session.id,
    purpose: 'memory-extract',
    ...(tools !== undefined ? { tools: [...tools] } : {}),
    ...(options.signal ? { signal: options.signal } : {}),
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
