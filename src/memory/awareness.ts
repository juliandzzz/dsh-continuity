/**
 * Deterministic session-start memory-awareness projection integration.
 *
 * Injects a small semantic directory once at session start into internal
 * runtime-context to alert the agent to what durable knowledge exists
 * without eagerly loading the underlying memories.
 *
 * @module dsh-continuity/memory/awareness
 */

import type { Context } from '@deepseek-ai/cordis'
import type { PreStepDecision } from '@deepseek-ai/dsh-agent'
import { createUserMessage, type ContextFormed } from '@deepseek-ai/dsh-llm'
import type { ProjectionDefinition, ProjectionHandle } from '@deepseek-ai/dsh-session-projection'
import { z } from 'zod'
import { sessionScopeOf } from '../scope.js'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'runtime-context': { kind: 'runtime-context' } & ContextFormed
  }
}

export const MEMORY_AWARENESS_SECTION = 'memory:awareness-projection'

/** One compaction window's awareness state. */
export interface MemoryAwarenessState {
  /** Number of compaction summaries seen by this session. */
  readonly window: number
  /** Whether the current window already carries the awareness section. */
  readonly injected: boolean
  /** Seq of the message that carries the section, for shadow checks. */
  readonly seq: number | null
}

export type MemoryAwarenessReader = Pick<ProjectionHandle<MemoryAwarenessState>, 'stateOf'>

/** Tracks awareness per compaction window, not once per session. */
export const memoryAwarenessProjectionDefinition: ProjectionDefinition<
  'continuityMemoryAwareness',
  MemoryAwarenessState
> = {
  key: 'continuityMemoryAwareness',
  stateVersion: 2,
  stateSchema: z.object({
    window: z.number().int().nonnegative(),
    injected: z.boolean(),
    seq: z.number().int().nonnegative().nullable(),
  }),
  init: () => ({ window: 0, injected: false, seq: null }),
  apply: (state, event) => {
    if (event.type === 'compaction/summary') {
      const { start, end } = event.data.shadowedRange
      const shadowed = state.seq !== null && state.seq >= start && state.seq <= end
      return {
        window: state.window + 1,
        injected: shadowed ? false : state.injected,
        seq: shadowed ? null : state.seq,
      }
    }
    if (event.type !== 'user/message' || event.data.source.kind !== 'runtime-context') return state
    const { source } = event.data
    const carriesAwareness =
      source.form === 'snapshot' && source.sections.some(section => section.name === MEMORY_AWARENESS_SECTION)
    return carriesAwareness ? { ...state, injected: true, seq: Number(event.seq) } : state
  },
}

/**
 * Register a per-window hook that injects the awareness projection into the
 * internal runtime-context snapshot message. One attempt per compaction window.
 */
export function registerMemoryAwarenessProjection(
  ctx: Context,
  options: { readonly projection: MemoryAwarenessReader; readonly getAwareness: () => { readonly markdown: string } },
): void {
  const attempted = new Map<string, number>()

  ctx.on('session/disposed', session => {
    attempted.delete(sessionScopeOf(session))
  })

  ctx.on('agent/pre-step', async ({ agent, signal }, next): Promise<PreStepDecision> => {
    const decision = await next()
    if (decision.kind !== 'enter') return decision
    const session = agent.session

    const scope = sessionScopeOf(session)
    const state = options.projection.stateOf(session)
    if (state.injected || attempted.get(scope) === state.window) return decision
    attempted.set(scope, state.window)

    if (signal.aborted) return decision

    try {
      const markdown = options.getAwareness().markdown.trim()
      if (!markdown || signal.aborted) return decision
      return withAwarenessContext(decision, markdown)
    } catch (error) {
      if (!signal.aborted) {
        const msg = error instanceof Error ? error.message : String(error)
        ctx.logger.debug(`dsh-continuity: memory awareness lookup failed for session ${session.id}: ${msg}`)
      }
      return decision
    }
  })
}

/** Merges the awareness projection into the runtime-context snapshot message. */
export function withAwarenessContext(
  decision: Extract<PreStepDecision, { kind: 'enter' }>,
  contextText: string,
): PreStepDecision {
  const section = { name: MEMORY_AWARENESS_SECTION, text: contextText }
  let runtimeIndex = -1
  for (let index = decision.messages.length - 1; index >= 0; index--) {
    const message = decision.messages[index]
    if (message?.role === 'user' && message.source.kind === 'runtime-context') {
      runtimeIndex = index
      break
    }
  }

  const messages = [...decision.messages]
  const existing = runtimeIndex >= 0 ? messages[runtimeIndex] : undefined
  // Awareness is an additive memory cue, not the owner of runtime context.
  // A non-snapshot projection (such as a cleared marker) cannot support
  // section-level augmentation, so preserve it and append a new snapshot.
  const canAugment =
    existing !== undefined && existing.source.kind === 'runtime-context' && existing.source.form === 'snapshot'
  const sections = canAugment ? [...existing.source.sections, section] : [section]
  const text = `${RUNTIME_CONTEXT_HEADER}\n\n${sections.map(item => item.text).join('\n\n')}`
  const snapshot = createUserMessage({
    content: [{ type: 'text', text }],
    source: { kind: 'runtime-context', form: 'snapshot', sections },
  })

  if (canAugment) messages[runtimeIndex] = snapshot
  else messages.push(snapshot)
  return { ...decision, messages }
}

const RUNTIME_CONTEXT_HEADER = 'Current runtime context. This snapshot supersedes earlier runtime-context snapshots.'
