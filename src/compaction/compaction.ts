/**
 * Handoff-based compaction entrypoint: mounts the session handoff discipline
 * (system prompt section, session-start skeleton, verbatim requirement ingestion)
 * alongside the manual `/compact` command, and re-exports the compaction API.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { ProjectionReader } from '../session-runtime.js'
import { mountCompactionCommand } from './compact-command.js'
import { messageOf } from './compact-engine.js'
import type { CompactionProjectionState } from './compaction-projection.js'
import { HANDOFF_SECTION_NAME, HANDOFF_SECTION_ORDER, renderHandoffSystemPrompt } from './handoff-prompt.js'
import {
  appendVerbatimRequirement,
  ensureHandoffFile,
  extractVerbatimRequirement,
  handoffPathForSession,
} from './handoff.js'
import type { CompactionBudgetState } from './state.js'

export {
  compactSession,
  resolveCompactionModel,
  type CompactResult,
  type CompactSessionOptions,
  type CompactionServices,
} from './compact-engine.js'
export {
  buildManualCompactHandoffPrompt,
  mountCompactionCommand,
  registerCompactionCommand,
} from './compact-command.js'

export function mountCompaction(
  ctx: Context,
  projection: ProjectionReader<CompactionProjectionState>,
  rootDir?: string,
  budget?: CompactionBudgetState,
): void {
  mountCompactionCommand(ctx, projection, rootDir, budget)
  if (rootDir === undefined) return
  ctx.systemPrompt.section({
    name: HANDOFF_SECTION_NAME,
    order: HANDOFF_SECTION_ORDER,
    interpolate: false,
    text: context =>
      context.session === undefined
        ? ''
        : renderHandoffSystemPrompt(handoffPathForSession(rootDir, context.session.id)),
  })
  ctx.on('session/created', session => {
    // Never throw synchronously from `session/created`: DSH treats a throw as a publication veto.
    try {
      ensureHandoffFile(handoffPathForSession(rootDir, session.id))
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: failed to initialize handoff file: ${messageOf(error)}`)
    }
  })
  ctx.on('session/event', (session, event) => {
    const requirement = extractVerbatimRequirement(session, event)
    if (requirement === undefined) return
    try {
      const result = appendVerbatimRequirement(handoffPathForSession(rootDir, session.id), requirement)
      if (result.written) {
        budget?.advanceBaselineIfUnedited(String(session.id), result.beforeMtimeMs, result.afterMtimeMs)
      }
    } catch (error) {
      ctx.logger.warn(`dsh-continuity: failed to append verbatim requirement: ${messageOf(error)}`)
    }
  })
}
