/**
 * Session-start system prompt section describing the handoff discipline.
 * @module dsh-continuity/compaction/handoff-prompt
 */

export const HANDOFF_SECTION_NAME = 'continuity:handoff'
export const HANDOFF_SECTION_ORDER = 9300

export function renderHandoffSystemPrompt(path: string): string {
  return [
    '## Session Handoff',
    '',
    `Path: \`${path}\``,
    '',
    'This file is created automatically when the session starts. Incoming human user messages and parent-agent messages are appended verbatim by the plugin under `## User Requirements (Verbatim)`.',
    'Maintain this file as a **cold-start brief** for a fresh agent taking over **only the remaining work**.',
    'Code, git state, tests, and `history` are the archive. **Deletion test:** if removing a fact would not change what a fresh agent does next or cause it to repeat a mistake, delete it.',
    '',
    '### Structure',
    '',
    'Keep the mutable sections contiguous above `## User Requirements (Verbatim)`, and keep `## User Requirements (Verbatim)` last so automatic appends land in the right place. Omit optional sections when empty.',
    '',
    '1. `## Context & Goal`',
    '   - Write the background like the **abstract of a technical paper** for a sharp engineer joining cold—scoped strictly to the **active unfinished work**: name the system/components and their roles on first mention, the problem being solved, the core mechanism or insight, and the concrete deliverable plus exact check or invariant that proves completion.',
    '   - When a task finishes, delete its abstract; keep a one-line note only if it left uncommitted or undeployed side effects that still affect upcoming work.',
    '2. `## Anchors & Live State`',
    '   - Exact starting paths (with host for remote files) and symbols the next steps actually touch.',
    '   - Only live or external state not obvious from reading one file: uncommitted diffs, running jobs or subagents, remote drift, or the latest still-relevant check observed in this window (run no fresh checks while updating).',
    '3. `## Settled Decisions & Dead Ends` *(omit if none)*',
    '   - Code and git record *what* changed, not *why*. Record non-derivable design choices, hard constraints, and ruled-out paths that still bind the remaining work as `decision / dead end — why (rationale, tradeoff, or concrete evidence)` so a fresh agent knows both what not to retry and when a premise has changed.',
    '4. `## Next Steps`',
    '   - Concrete, ordered actions to execute immediately on resume.',
    '5. `## User Requirements (Verbatim)`',
    '   - **Plugin-managed ingestion:** The plugin automatically appends each incoming human user message and parent-agent message verbatim here (truncating oversized inputs with a `history` item pointer). Do **not** manually transcribe, paraphrase, or re-append new messages into this section.',
    '   - **Model-managed pruning:** Leave still-active requirements and explicit constraints byte-for-byte untouched, and delete entries from completed, superseded, or no-longer-needed turns (for example acknowledgements or finished subtasks). For very long inputs you still need, you may condense the bulk to the core directive and point to `history`.',
    '',
    '### Update Rules',
    '',
    '- **Rewrite the mutable block fresh:** On each update (task shift, milestone, or compaction reminder), replace the entire mutable region above `## User Requirements (Verbatim)` in one edit as a clean brief for what remains—pruning finished work, dead processes, and superseded check results—and prune obsolete entries from `## User Requirements (Verbatim)` while leaving still-active entries byte-for-byte untouched.',
    `- **Finish in one step:** Compaction cuts automatically the moment \`${path}\` changes on disk, before the next step begins. Complete all edits in a single step.`,
    '- **Compaction is a mid-turn checkpoint, not a stop signal:** Treat context-meter notices as silent telemetry and continue until the task is complete.',
  ].join('\n')
}
