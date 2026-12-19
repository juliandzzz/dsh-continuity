/**
 * Manual `/compact` command: per-agent registration, warm-prefix handoff
 * synthesis, mechanical cut, and optional next-user-message dispatch.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { Agent, ModelSelection } from '@deepseek-ai/dsh-agent'
import type { CommandInvocation, CommandResult } from '@deepseek-ai/dsh-commands'
import {
  BlockAssembler,
  createUserMessage,
  type ContentBlock,
  type FileBlock,
  type GenerateOptions,
  type ImageBlock,
  type LlmRuntime,
  type Message,
  type ToolHistory,
  type ToolSchema,
} from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-token-meter'
import {
  buildEntries,
  selectedModel,
  surfaceEvents,
  type ProjectionReader,
  type SurfaceEntry,
} from '../session-runtime.js'
import {
  compactSession,
  err,
  findCompactionReplacementStart,
  messageOf,
  ok,
  resolveCompactionModel,
  type CompactResult,
  type Result,
} from './compact-engine.js'
import type { CompactionProjectionState } from './compaction-projection.js'
import { handoffPathForSession, readHandoff, writeHandoff } from './handoff.js'
import type { CompactionBudgetState } from './state.js'

declare module '@deepseek-ai/dsh-llm/types' {
  interface LlmRequestPurposeMap {
    compaction: true
  }
}

export function mountCompactionCommand(
  ctx: Context,
  projection: ProjectionReader<CompactionProjectionState>,
  rootDir?: string,
  budget?: CompactionBudgetState,
): void {
  ctx.inject(['commands'], commandCtx => {
    const attached = new Map<Agent, () => Promise<void>>()

    const attach = (agent: Agent): void => {
      if (attached.has(agent)) return
      const registration = registerCompactionCommand(agent.ctx, ctx, projection, rootDir, budget)
      attached.set(agent, async () => {
        attached.delete(agent)
        await registration.dispose()
      })
      agent.ctx.effect(() => () => {
        attached.delete(agent)
      })
    }

    for (const agent of commandCtx.get('agents')?.list() ?? []) {
      attach(agent)
    }

    commandCtx.on('agent/created', ({ agent }) => {
      attach(agent)
    })

    commandCtx.effect(
      () => async () => {
        const disposers = [...attached.values()]
        attached.clear()
        await Promise.allSettled(disposers.map(dispose => dispose()))
      },
      'continuity: /compact lifecycle',
    )
  })
}

export function registerCompactionCommand(
  agentCtx: Context,
  executionCtx: Context,
  projection: ProjectionReader<CompactionProjectionState>,
  rootDir?: string,
  budget?: CompactionBudgetState,
) {
  return agentCtx.inject(['commands'], commandCtx => {
    const active = new Set<Promise<CommandResult>>()
    const handler = (invocation: CommandInvocation): Promise<CommandResult> => {
      const operation = runCompactCommand(invocation, executionCtx, projection, rootDir, budget)
      active.add(operation)
      const retire = (): void => {
        active.delete(operation)
      }
      void operation.then(retire, retire)
      return operation
    }

    commandCtx.effect(function* () {
      yield async () => {
        await Promise.allSettled(active)
      }
      yield commandCtx.commands.register({
        name: 'compact',
        description:
          'Update the handoff and compact this session; optionally pass the next user message to run in the compacted window',
        input: {
          hint: 'optional next user message to run after compacting (--now to cut without updating handoff)',
          attachments: true,
        },
        handler,
      })
    }, 'continuity: /compact')
  })
}

/** Build the prefix-cached trailing prompt that asks the model to write the updated handoff Markdown. */
export function buildManualCompactHandoffPrompt(options: {
  readonly handoffPath: string
  readonly existingHandoff?: string | undefined
  readonly nextUserMessage?: string | undefined
  readonly attachmentCount: number
}): string {
  const existing = options.existingHandoff?.trim()
  const hasNext = (options.nextUserMessage?.trim().length ?? 0) > 0 || options.attachmentCount > 0
  const lines: string[] = []

  if (hasNext) {
    lines.push(
      'Manual compaction requested before starting a new user message in a freshly compacted window.',
      `Produce the complete, updated Markdown content for \`${options.handoffPath}\` tailored specifically as a cold-start brief for handling the upcoming user message below.`,
      '',
      '### Upcoming User Message (will be delivered immediately in the compacted window)',
    )
    if (options.nextUserMessage && options.nextUserMessage.trim().length > 0) {
      lines.push(options.nextUserMessage.trim())
    }
    if (options.attachmentCount > 0) {
      lines.push(`(${options.attachmentCount} attachment(s) are attached to this message and included in this turn.)`)
    }
    lines.push(
      '',
      '### Rules for This Handoff',
      '- Retain every fact, exact file path/symbol anchor, settled decision or ruled-out path **with its rationale/evidence (why)**, environment detail, and still-active constraint from the prior conversation that is relevant to the upcoming user message (plus any uncommitted diffs, running jobs, or side effects that still affect the workspace).',
      '- Aggressively drop prior conversation details, completed tasks, and old requirements that are unrelated to the upcoming user message.',
      '- Use the standard cold-start sections: `## Context & Goal`, `## Anchors & Live State`, `## Settled Decisions & Dead Ends` (each still-binding choice or dead end paired with its **why** / evidence; omit only if none), `## Next Steps`, and `## User Requirements (Verbatim)` last (keep only still-binding standing constraints from earlier turns; do NOT copy the upcoming user message here because the plugin appends it verbatim when delivered).',
      '- Do NOT answer or execute the upcoming user message.',
    )
  } else {
    lines.push(
      'Manual compaction requested so this session can pause cleanly in a fresh window without losing active state.',
      `Produce the complete, updated Markdown content for \`${options.handoffPath}\` as a cold-start brief for a future agent resuming only the remaining unfinished work.`,
      '',
      '### Rules for This Handoff',
      '- Follow the standard cold-start sections: `## Context & Goal`, `## Anchors & Live State`, `## Settled Decisions & Dead Ends` (record each still-binding choice or ruled-out path with its **why** / concrete evidence; omit only if none), `## Next Steps`, and `## User Requirements (Verbatim)` last.',
      '- Prune completed tasks, dead jobs, and superseded checks; keep only unfinished work, still-relevant uncommitted/undeployed side effects, and exact starting anchors.',
      '- Keep the `## User Requirements (Verbatim)` heading last, retain only still-active requirements and standing constraints byte-for-byte, and prune completed or obsolete entries (leave the section empty if all tasks are complete and record a concise one-line workspace state summary above).',
    )
  }

  if (existing) {
    lines.push('', `### Current On-Disk Handoff (\`${options.handoffPath}\`)`, existing)
  }

  lines.push(
    '',
    '### Output Contract',
    '- Do NOT call any tools (no file reads, writes, edits, or code execution).',
    '- Reply with ONLY the raw Markdown body to write to the handoff file—no preamble, no explanation, and no outer code fence.',
  )
  return lines.join('\n')
}

interface ParsedCompactInput {
  readonly trimmedInput: string
  readonly attachments: readonly (ImageBlock | FileBlock)[]
  readonly isImmediateCut: boolean
  readonly hasNextMessage: boolean
}

/**
 * Manual `/compact` handler:
 * - `/compact`: synthesize updated handoff via warm prefix cache, cut window, stay idle.
 * - `/compact <user message>` (with optional attachments): synthesize handoff tailored to that
 *   upcoming user message, cut window, then dispatch the message to start the next turn.
 * - `/compact --now`: mechanical cut from existing on-disk handoff with no LLM request.
 */
async function runCompactCommand(
  invocation: CommandInvocation,
  executionCtx: Context,
  projection: ProjectionReader<CompactionProjectionState>,
  rootDir?: string,
  budget?: CompactionBudgetState,
): Promise<CommandResult> {
  const input = parseCompactInput(invocation)
  try {
    const result = await invocation.agent.runMaintenance(maintenanceSignal =>
      executeCompactMaintenance(invocation, input, executionCtx, projection, rootDir, budget, maintenanceSignal),
    )
    return completeCompactCommand(invocation.agent, input, result)
  } catch (error) {
    if (invocation.signal.aborted) return { kind: 'error', text: 'Compaction cancelled.' }
    return {
      kind: 'error',
      text: `Could not compact this session: ${messageOf(error)}`,
    }
  }
}

function parseCompactInput(invocation: CommandInvocation): ParsedCompactInput {
  const trimmedInput = invocation.rawInput.trim()
  const attachments = invocation.attachments
  const isImmediateCut = trimmedInput === '--now' && attachments.length === 0
  const hasNextMessage = !isImmediateCut && (trimmedInput.length > 0 || attachments.length > 0)
  return { trimmedInput, attachments, isImmediateCut, hasNextMessage }
}

async function executeCompactMaintenance(
  invocation: CommandInvocation,
  input: ParsedCompactInput,
  executionCtx: Context,
  projection: ProjectionReader<CompactionProjectionState>,
  rootDir: string | undefined,
  budget: CompactionBudgetState | undefined,
  maintenanceSignal: AbortSignal,
): Promise<CompactResult> {
  const signal = AbortSignal.any([maintenanceSignal, invocation.signal])
  if (signal.aborted) return { compacted: false, reason: 'Compaction cancelled.' }
  if (rootDir === undefined) {
    return { compacted: false, reason: 'a handoff directory is required to compact' }
  }

  const llm = executionCtx.get('llm')
  const tokenMeter = executionCtx.get('tokenMeter')
  if (!llm || !tokenMeter) return { compacted: false, reason: 'the LLM or token-meter service is unavailable' }

  const agent = invocation.agent
  const selection = selectedModel(agent, projection.stateOf(agent.session).modelSelection)
  if (!selection) return { compacted: false, reason: 'the session model route is unavailable' }

  const model = await resolveCompactionModel(llm, selection, signal)
  if (!model.ok) return { compacted: false, reason: model.error }

  const entries = buildEntries(agent.session, surfaceEvents(agent.session))
  if (findCompactionReplacementStart(entries) === undefined) {
    return { compacted: false, reason: 'there is no working context to compact' }
  }

  let handoffUpdated = false
  if (!input.isImmediateCut) {
    const refreshed = await refreshManualCompactHandoff({
      llm,
      session: agent.session,
      entries,
      modelSelection: model.value.modelSelection,
      rootDir,
      input,
      signal,
    })
    if (!refreshed.ok) return { compacted: false, reason: refreshed.error }
    handoffUpdated = true
  }

  const sessionId = String(agent.session.id)
  budget?.disarm(sessionId)
  const cut = await compactSession(
    projection,
    {
      tokenMeter,
      sessionData: executionCtx.sessionData,
      sessionProjections: executionCtx.sessionProjections,
    },
    agent,
    {
      ...model.value,
      entries,
      signal,
      handoffUpdated,
      rootDir,
      sourceCommandId: String(invocation.commandId),
    },
  )
  // Clear any pending arm and start the passive context gauge over in the new
  // window; durable `lastCompactionSeq` in `continuityCompaction` gates the
  // stale pre-compaction pressure sample until a new request settles.
  if (cut.compacted) {
    budget?.recordCut(sessionId, undefined, true)
  }
  return cut
}

async function refreshManualCompactHandoff(options: {
  readonly llm: Pick<LlmRuntime, 'stream'>
  readonly session: Session
  readonly entries: readonly SurfaceEntry[]
  readonly modelSelection: Readonly<ModelSelection>
  readonly rootDir: string
  readonly input: ParsedCompactInput
  readonly signal: AbortSignal
}): Promise<Result<void>> {
  const handoffPath = handoffPathForSession(options.rootDir, options.session.id)
  const existing = readHandoff(handoffPath)
  const synthesized = await synthesizeManualCompactHandoff({
    llm: options.llm,
    session: options.session,
    entries: options.entries,
    modelSelection: options.modelSelection,
    handoffPath,
    existingHandoff: existing.hasContent ? existing.content : undefined,
    nextUserMessage: options.input.hasNextMessage ? options.input.trimmedInput : undefined,
    attachments: options.input.hasNextMessage ? options.input.attachments : [],
    signal: options.signal,
  })
  if (!synthesized.ok) return synthesized
  if (options.signal.aborted) return err('Compaction cancelled.')
  writeHandoff(handoffPath, synthesized.value)
  return ok(undefined)
}

async function synthesizeManualCompactHandoff(options: {
  readonly llm: Pick<LlmRuntime, 'stream'>
  readonly session: Session
  readonly entries: readonly SurfaceEntry[]
  readonly modelSelection: Readonly<ModelSelection>
  readonly handoffPath: string
  readonly existingHandoff?: string | undefined
  readonly nextUserMessage?: string | undefined
  readonly attachments: readonly (ImageBlock | FileBlock)[]
  readonly signal: AbortSignal
}): Promise<Result<string>> {
  const surfaceMessages = options.entries.map(entry => entry.message).filter((m): m is Message => m !== null)
  if (surfaceMessages.length === 0) return err('there is no working context to compact')

  const promptText = buildManualCompactHandoffPrompt({
    handoffPath: options.handoffPath,
    existingHandoff: options.existingHandoff,
    nextUserMessage: options.nextUserMessage,
    attachmentCount: options.attachments.length,
  })
  const prompt = createUserMessage({
    content: [{ type: 'text', text: promptText }, ...options.attachments],
    source: { kind: 'user' },
  })

  const header = options.session.requestHeader()
  const tools: readonly ToolSchema[] | undefined = header?.tools
  const toolHistory: ToolHistory = options.session.toolHistory()
  const sameRouteConfig =
    header?.config !== undefined &&
    header.config.provider === options.modelSelection.provider &&
    header.config.model === options.modelSelection.model
      ? header.config
      : undefined
  const request: GenerateOptions<'compaction'> = {
    ...sameRouteConfig,
    ...options.modelSelection,
    messages: [...surfaceMessages, prompt],
    toolHistory,
    sessionId: options.session.id,
    purpose: 'compaction',
    ...(tools !== undefined ? { tools: [...tools] } : {}),
    signal: options.signal,
  }

  const assembler = new BlockAssembler()
  try {
    for await (const chunk of options.llm.stream(request)) {
      assembler.push(chunk)
    }
  } catch (error) {
    if (options.signal.aborted) return err('Compaction cancelled.')
    return err(`failed to update handoff: ${messageOf(error)}`)
  }

  if (assembler.finish.kind !== 'stop') {
    if (assembler.finish.kind === 'tool-calls') {
      return err('model attempted a tool call instead of returning handoff Markdown; retry or use /compact --now')
    }
    if (assembler.finish.kind === 'max-tokens') {
      return err('handoff generation was truncated at max-tokens; retry or use /compact --now')
    }
    if (assembler.finish.kind === 'aborted') return err('Compaction cancelled.')
    return err(`failed to update handoff: ${assembler.finish.failure.message}`)
  }

  const raw = assembler
    .blocks()
    .filter(b => b.type === 'text')
    .map(b => b.text)
    .join('')
  const markdown = stripOuterMarkdownFence(raw)
  if (markdown.length === 0) {
    return err('model returned an empty handoff document; retry or use /compact --now')
  }
  return ok(markdown)
}

function stripOuterMarkdownFence(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed.startsWith('## ')) return trimmed
  const open = /^(`{3,})(?:markdown|md)[ \t]*\r?\n/i.exec(trimmed)
  if (open) {
    const fence = open[1]!
    const closeRe = new RegExp(`\\r?\\n${fence}[ \\t]*$`)
    if (closeRe.test(trimmed)) {
      return trimmed.slice(open[0].length).replace(closeRe, '').trim()
    }
  }
  return trimmed
}

function completeCompactCommand(agent: Agent, input: ParsedCompactInput, result: CompactResult): CommandResult {
  if (!result.compacted) return { kind: 'error', text: result.reason }

  if (input.hasNextMessage) {
    const content: ContentBlock[] = [
      ...(input.trimmedInput.length > 0 ? [{ type: 'text' as const, text: input.trimmedInput }] : []),
      ...input.attachments,
    ]
    agent.followup(createUserMessage({ content, source: { kind: 'user' } }))
    return {
      kind: 'success',
      text: `Compacted ${result.shadowedCount} messages (~${result.shadowedTokenCount} tokens), updated handoff, and started the next turn.`,
      sourceEventSeq: result.summarySeq,
    }
  }

  const detail = input.isImmediateCut ? 'from existing handoff' : 'and updated handoff'
  return {
    kind: 'success',
    text: `Compacted ${result.shadowedCount} messages (~${result.shadowedTokenCount} tokens) ${detail}.`,
    sourceEventSeq: result.summarySeq,
  }
}
