/**
 * DSH `ctx.llm` adapter with model routing, RPM pacing, and AbortSignal support.
 *
 * @module dsh-continuity/memory/llm
 */

import { setTimeout as sleep } from 'node:timers/promises'
import {
  BlockAssembler,
  createUserMessage,
  type ContentBlock,
  type FinishReason,
  type GenerateOptions,
  type LlmRuntime,
  type Message,
  type ReasoningEffortId,
  type ToolSchema,
} from '@deepseek-ai/dsh-llm'
import type { ModelRouteConfig } from '../config.js'
import { parseLlmJsonObject } from './json-repair.js'

declare module '@deepseek-ai/dsh-llm/types' {
  interface LlmRequestPurposeMap {
    'memory-extract': true
    'memory-dream': true
  }
}

export type MemoryLlmPurpose = 'memory-extract' | 'memory-dream'

export interface LlmModelOption {
  readonly id: string
  readonly name: string
  readonly reasoningEfforts: readonly string[]
  readonly defaultReasoningEffort?: string
}

export interface LlmProviderOption {
  readonly id: string
  readonly name: string
  readonly models: readonly LlmModelOption[]
}

export interface LlmCatalogLike {
  readonly stream: LlmRuntime['stream']
  readonly listProviders?: () => readonly { readonly id: string; readonly name: string }[]
  readonly listModels?: (provider: string) => Promise<
    readonly {
      readonly id: string
      readonly name: string
    }[]
  >
  readonly resolveModelInfo?: (
    provider: string,
    model: string,
    signal?: AbortSignal,
  ) => Promise<{
    readonly reasoning?: {
      readonly efforts: readonly { readonly id: string; readonly name?: string }[]
      readonly defaultEffort?: string
    }
  }>
}

export interface StreamedBlocks {
  readonly finish: FinishReason
  readonly blocks: readonly ContentBlock[]
  readonly text: string
}

export interface CompleteStructuredToolOptions {
  readonly llm: Pick<LlmRuntime, 'stream'>
  readonly provider: string
  readonly model: string
  readonly reasoningEffort?: string
  readonly system?: string
  readonly userPrompt?: string
  readonly messages?: readonly Message[]
  readonly temperature?: number
  readonly purpose: MemoryLlmPurpose
  readonly signal?: AbortSignal
  readonly rateLimiter?: SlidingWindowRateLimiter
  readonly tool: ToolSchema
}

/**
 * Request structured JSON output via a single-call tool schema (`GenerateOptions.tools`).
 *
 * Reads the provider-serialized `tool-call` block when the model invokes the tool,
 * and falls back seamlessly to `parseLlmJsonObject` on assembled text when a model
 * or test stub responds with plain JSON text instead of a tool call.
 */
export async function completeWithStructuredTool(
  options: CompleteStructuredToolOptions,
): Promise<Record<string, unknown>> {
  if (options.rateLimiter) {
    await options.rateLimiter.acquire(options.signal)
  }
  options.signal?.throwIfAborted()

  const messages: readonly Message[] = options.messages ?? [
    createUserMessage({ content: [{ type: 'text', text: options.userPrompt ?? '' }], source: { kind: 'user' } }),
  ]

  const request: GenerateOptions<MemoryLlmPurpose> = {
    provider: options.provider,
    model: options.model,
    messages: [...messages],
    tools: [options.tool],
    purpose: options.purpose,
    ...(options.system !== undefined ? { system: options.system } : {}),
    ...(options.temperature !== undefined ? { temperature: options.temperature } : {}),
    ...(options.reasoningEffort ? { reasoningEffort: options.reasoningEffort as ReasoningEffortId } : {}),
    ...(options.signal ? { signal: options.signal } : {}),
  }

  const { finish, blocks, text } = await streamBlocks(options.llm, request)

  if (finish.kind === 'max-tokens') {
    throw new Error('model output truncated at max-tokens')
  }
  if (finish.kind !== 'stop' && finish.kind !== 'tool-calls') {
    throw new Error(finish.failure.message)
  }

  const toolCalls = blocks.filter(b => b.type === 'tool-call')
  const matched = toolCalls.find(b => b.name === options.tool.name) ?? toolCalls[0]
  if (matched) {
    return parseLlmJsonObject(matched.arguments)
  }

  if (!text) {
    throw new Error(`model did not call ${options.tool.name} or return JSON text`)
  }
  return parseLlmJsonObject(text)
}

/** Drain one `LlmRuntime.stream` response into assembled blocks, finish reason, and joined text. */
export async function streamBlocks(
  llm: Pick<LlmRuntime, 'stream'>,
  request: GenerateOptions<MemoryLlmPurpose>,
): Promise<StreamedBlocks> {
  const assembler = new BlockAssembler()
  for await (const chunk of llm.stream(request)) {
    assembler.push(chunk)
  }
  const blocks = assembler.blocks()
  const text = blocks
    .filter(b => b.type === 'text')
    .map(b => b.text)
    .join('')
    .trim()
  return { finish: assembler.finish, blocks, text }
}

export async function listSelectableModels(llm?: LlmCatalogLike): Promise<readonly LlmProviderOption[]> {
  if (!llm?.listProviders || !llm.listModels) return []
  const providers = llm.listProviders()
  const groups = await Promise.all(
    providers.map(async (p): Promise<LlmProviderOption | undefined> => {
      const rawModels = await llm.listModels!(p.id).catch(() => undefined)
      if (!rawModels || rawModels.length === 0) return undefined
      const models = await Promise.all(
        rawModels.map(async (m): Promise<LlmModelOption> => {
          const resolved = llm.resolveModelInfo
            ? await llm.resolveModelInfo(p.id, m.id).catch(() => undefined)
            : undefined
          const reasoningEfforts = resolved?.reasoning?.efforts.map(e => e.id) ?? []
          const defaultReasoningEffort = resolved?.reasoning?.defaultEffort
          return {
            id: m.id,
            name: m.name || m.id,
            reasoningEfforts,
            ...(defaultReasoningEffort ? { defaultReasoningEffort } : {}),
          }
        }),
      )
      return {
        id: p.id,
        name: p.name || p.id,
        models,
      }
    }),
  )
  return groups.filter((g): g is LlmProviderOption => g !== undefined)
}

/**
 * Resolve an explicit route or explicit fallback (session model / host default model).
 * Never falls back to an arbitrary first catalog provider, which could route requests
 * to an unintended paid provider and break session prefix caching.
 */
export function resolveModelRoute(
  configured: ModelRouteConfig,
  fallback?: ModelRouteConfig,
): { readonly provider: string; readonly model: string; readonly reasoningEffort?: string } | undefined {
  if (configured.provider && configured.model) {
    return {
      provider: configured.provider,
      model: configured.model,
      ...(configured.reasoningEffort ? { reasoningEffort: configured.reasoningEffort } : {}),
    }
  }
  if (fallback?.provider && fallback.model) {
    const reasoningEffort = configured.reasoningEffort ?? fallback.reasoningEffort
    return {
      provider: fallback.provider,
      model: fallback.model,
      ...(reasoningEffort ? { reasoningEffort } : {}),
    }
  }
  return undefined
}

/** Rolling-window RPM limiter for concurrent Dream requests. */
export class SlidingWindowRateLimiter {
  private readonly timestamps: number[] = []
  private readonly maxPerMinute: number
  private readonly windowMs: number

  constructor(maxPerMinute: number, windowMs = 60_000) {
    this.maxPerMinute = Math.max(1, Math.floor(maxPerMinute))
    this.windowMs = windowMs
  }

  async acquire(signal?: AbortSignal): Promise<void> {
    for (;;) {
      signal?.throwIfAborted()
      const now = Date.now()
      while (this.timestamps.length > 0 && now - this.timestamps[0]! >= this.windowMs) {
        this.timestamps.shift()
      }
      if (this.timestamps.length < this.maxPerMinute) {
        this.timestamps.push(now)
        return
      }
      const waitMs = Math.max(25, this.windowMs - (now - this.timestamps[0]!))
      await sleep(waitMs, undefined, signal ? { signal } : undefined)
    }
  }
}
