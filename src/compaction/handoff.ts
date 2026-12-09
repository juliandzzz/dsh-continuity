/**
 * Session-scoped handoff documents stored under `<rootDir>/handoffs/<scope>.md`.
 *
 * The document is the session's persistent working memory: the plugin creates
 * it at session start and appends incoming human user and parent-agent messages
 * verbatim under `## User Requirements (Verbatim)`, while the agent maintains
 * the mutable cold-start brief above and prunes obsolete verbatim entries.
 * @module dsh-continuity/compaction/handoff
 */

import { randomUUID } from 'node:crypto'
import { mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent, SessionHeader } from '@deepseek-ai/dsh-session'
import { scopeOfSessionId } from '../scope.js'

/** Subdirectory under the plugin root directory that holds per-session handoff notes. */
export const HANDOFFS_DIRNAME = 'handoffs'

/** Summary of the single write-then-cut reminder the plugin injects. */
export const HANDOFF_UPDATE_SUMMARY = 'Update the handoff now: compaction threshold reached'

/** Heading under which the plugin appends incoming user and parent-agent messages verbatim. */
export const VERBATIM_SECTION_HEADING = '## User Requirements (Verbatim)'

/** Maximum Unicode code points kept verbatim per auto-ingested message before linking to `history`. */
export const MAX_VERBATIM_ENTRY_CHARS = 8_000

/** Skeleton written when a session handoff file does not yet exist on disk. */
export const INITIAL_HANDOFF_TEMPLATE = [
  '## Context & Goal',
  '',
  '## Anchors & Live State',
  '',
  '## Settled Decisions & Dead Ends',
  '',
  '## Next Steps',
  '',
  VERBATIM_SECTION_HEADING,
  '',
].join('\n')

/** Observed state of one handoff document on disk. */
export interface HandoffFile {
  readonly path: string
  readonly exists: boolean
  readonly hasContent: boolean
  readonly bytes: number
  readonly mtimeMs: number
  readonly content: string | undefined
}

/** One incoming user or parent-agent message normalized for verbatim handoff ingestion. */
export interface VerbatimRequirementInput {
  readonly text: string
  readonly role: 'user' | 'parent'
  readonly seq?: number | undefined
}

export function handoffDirOf(rootDir: string): string {
  return join(rootDir, HANDOFFS_DIRNAME)
}

export function handoffPathForSession(rootDir: string, sessionId: unknown): string {
  return join(handoffDirOf(rootDir), `${scopeOfSessionId(sessionId)}.md`)
}

/** Create `<rootDir>/handoffs/` so the agent's file write can succeed; false on failure. */
export function ensureHandoffDir(rootDir: string): boolean {
  try {
    mkdirSync(handoffDirOf(rootDir), { recursive: true })
    return true
  } catch {
    return false
  }
}

/** Read one handoff document, treating a missing file (`ENOENT`) as absent and propagating I/O failures. */
export function readHandoff(path: string): HandoffFile {
  try {
    const stats = statSync(path)
    if (!stats.isFile()) return missingHandoff(path)
    const content = readFileSync(path, 'utf8')
    return {
      path,
      exists: stats.size > 0,
      hasContent: content.trim().length > 0,
      bytes: stats.size,
      mtimeMs: stats.mtimeMs,
      content,
    }
  } catch (error) {
    if (isEnoent(error)) return missingHandoff(path)
    throw error
  }
}

/** Atomically write a session handoff document to disk with a trailing newline and return its mtimeMs. */
export function writeHandoff(path: string, content: string): number {
  const dir = dirname(path)
  mkdirSync(dir, { recursive: true })
  const normalized = `${content.trimEnd()}\n`
  const tmp = join(dir, `.handoff-${process.pid}-${randomUUID()}.tmp`)
  try {
    writeFileSync(tmp, normalized, 'utf8')
    renameSync(tmp, path)
  } catch (error) {
    rmSync(tmp, { force: true })
    throw error
  }
  return statSync(path).mtimeMs
}

/** Remove per-session Markdown handoff files whose mtime is older than `cutoffMs`. */
export function pruneExpiredHandoffs(rootDir: string, cutoffMs: number): number {
  const dir = handoffDirOf(rootDir)
  let entries
  try {
    entries = readdirSync(dir, { withFileTypes: true })
  } catch (error) {
    if (isEnoent(error)) return 0
    throw error
  }

  let removed = 0
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.md')) continue
    const filePath = join(dir, entry.name)
    try {
      const stats = statSync(filePath)
      if (stats.mtimeMs < cutoffMs) {
        unlinkSync(filePath)
        removed++
      }
    } catch (error) {
      if (isEnoent(error)) continue
      throw error
    }
  }
  return removed
}

/** Create `<rootDir>/handoffs/<scope>.md` from the initial skeleton if missing or empty; never overwrites existing content. */
export function ensureHandoffFile(path: string): { readonly created: boolean; readonly mtimeMs: number } {
  const existing = readHandoff(path)
  if (existing.hasContent) return { created: false, mtimeMs: existing.mtimeMs }
  return { created: true, mtimeMs: writeHandoff(path, INITIAL_HANDOFF_TEMPLATE) }
}

/** Extract a human user or parent-agent requirement from one live `session/event`, or `undefined` when ineligible. */
export function extractVerbatimRequirement(
  session: Session,
  event: SessionEvent,
): VerbatimRequirementInput | undefined {
  if (event.type !== 'user/message') return undefined
  const role = resolveRequirementRole(session.header, event)
  if (role === undefined) return undefined

  const text = extractTextBlocks(event.data.content, role === 'parent')
  if (text.length === 0) return undefined
  const seq = Number(event.seq)
  return {
    text,
    role,
    ...(Number.isSafeInteger(seq) ? { seq } : {}),
  }
}

/** Format one verbatim requirement as a self-contained Markdown list item. */
export function formatVerbatimEntry(input: VerbatimRequirementInput): string | undefined {
  const trimmed = input.text.trim()
  if (trimmed.length === 0) return undefined

  const { text: bounded, truncated } = truncateCodePoints(trimmed, MAX_VERBATIM_ENTRY_CHARS)
  const suffix = !truncated
    ? ''
    : input.seq !== undefined && Number.isSafeInteger(input.seq)
      ? `\n… [truncated; full message in history item i${input.seq}]`
      : '\n… [truncated]'
  const payload = `${bounded.trimEnd()}${suffix}`
  const prefix = input.role === 'parent' ? '- [parent] ' : '- '
  const lines = payload.split(/\r?\n/)
  return lines
    .map((line, index) => (index === 0 ? `${prefix}${line}` : line.length === 0 ? '' : `  ${line}`))
    .join('\n')
}

/** Insert a formatted entry into `## User Requirements (Verbatim)` without disturbing other sections. */
export function insertVerbatimEntry(document: string, entry: string): string {
  if (document.trim().length === 0) {
    return `${INITIAL_HANDOFF_TEMPLATE.trimEnd()}\n\n${entry}\n`
  }
  const headingMatch = VERBATIM_HEADING_RE.exec(document)
  if (!headingMatch) {
    return `${document.trimEnd()}\n\n${VERBATIM_SECTION_HEADING}\n\n${entry}\n`
  }

  const headingEnd = headingMatch.index + headingMatch[0].length
  const afterHeading = document.slice(headingEnd)
  const nextSectionMatch = NEXT_H2_RE.exec(afterHeading)
  if (!nextSectionMatch) {
    const body = afterHeading.trim()
    if (body.length === 0) {
      return `${document.slice(0, headingEnd)}\n\n${entry}\n`
    }
    return `${document.trimEnd()}\n${entry}\n`
  }

  const sectionSlice = afterHeading.slice(0, nextSectionMatch.index)
  const trailing = afterHeading.slice(nextSectionMatch.index)
  const body = sectionSlice.trim()
  const prefix = document.slice(0, headingEnd)
  const updatedSection = body.length === 0 ? `\n\n${entry}` : `\n\n${body}\n${entry}`
  return `${prefix}${updatedSection}\n\n${trailing.trimEnd()}\n`
}

/** Atomically append a user or parent-agent message verbatim under `## User Requirements (Verbatim)`. */
export function appendVerbatimRequirement(
  path: string,
  input: VerbatimRequirementInput,
): { readonly written: boolean; readonly beforeMtimeMs: number; readonly afterMtimeMs: number } {
  const entry = formatVerbatimEntry(input)
  if (entry === undefined) return { written: false, beforeMtimeMs: 0, afterMtimeMs: 0 }

  const existing = readHandoff(path)
  const beforeMtimeMs = existing.exists ? existing.mtimeMs : 0
  const next = insertVerbatimEntry(existing.hasContent ? (existing.content ?? '') : '', entry)
  const afterMtimeMs = writeHandoff(path, next)
  return { written: true, beforeMtimeMs, afterMtimeMs }
}

const VERBATIM_HEADING_RE = new RegExp(`^${escapeRegExp(VERBATIM_SECTION_HEADING)}[ \\t]*$`, 'm')
const NEXT_H2_RE = /^## /m
const AGENT_RELAY_PREFIX_RE = /^Agent \S+ sent a message: /
const RESULT_DELIVERY_GUIDANCE_PREFIX = 'Your final answer is delivered automatically if your parent is still online.'

function missingHandoff(path: string): HandoffFile {
  return { path, exists: false, hasContent: false, bytes: 0, mtimeMs: 0, content: undefined }
}

function isEnoent(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

function resolveRequirementRole(
  header: SessionHeader,
  event: SessionEvent<'user/message'>,
): 'user' | 'parent' | undefined {
  const source = event.data.source
  if (source.kind === 'user') return 'user'
  const isSubagent = header.origin === 'subagent' || (header.delegationDepth ?? 0) > 0
  if (!isSubagent || header.parentSession === undefined) return undefined
  const relay: { readonly kind: string; readonly senderSessionId?: unknown } = source
  if (relay.kind === 'agent-message' && relay.senderSessionId === header.parentSession) return 'parent'
  return undefined
}

function extractTextBlocks(content: readonly ContentBlock[], stripParentWrapper: boolean): string {
  const texts: string[] = []
  for (const block of content) {
    if (block.type !== 'text') continue
    if (stripParentWrapper && block.text.startsWith(RESULT_DELIVERY_GUIDANCE_PREFIX)) continue
    texts.push(block.text)
  }
  if (texts.length === 0) return ''
  if (stripParentWrapper && AGENT_RELAY_PREFIX_RE.test(texts[0]!)) {
    const stripped = texts[0]!.replace(AGENT_RELAY_PREFIX_RE, '')
    if (stripped.length > 0) {
      texts[0] = stripped
    } else {
      texts.shift()
    }
  }
  return texts.join('\n').trim()
}

function truncateCodePoints(text: string, maxChars: number): { readonly text: string; readonly truncated: boolean } {
  if (text.length <= maxChars) return { text, truncated: false }
  let end = 0
  let count = 0
  for (const ch of text) {
    if (count === maxChars) return { text: text.slice(0, end), truncated: true }
    count += 1
    end += ch.length
  }
  return { text, truncated: false }
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}
