import { existsSync, mkdirSync, readFileSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { SessionId } from '@deepseek-ai/dsh-session'
import { createTestSession } from '../fixtures/test-session.js'
import {
  INITIAL_HANDOFF_TEMPLATE,
  MAX_VERBATIM_ENTRY_CHARS,
  VERBATIM_SECTION_HEADING,
  appendVerbatimRequirement,
  ensureHandoffDir,
  ensureHandoffFile,
  extractVerbatimRequirement,
  formatVerbatimEntry,
  handoffDirOf,
  handoffPathForSession,
  insertVerbatimEntry,
  pruneExpiredHandoffs,
  readHandoff,
  writeHandoff,
} from '../../src/compaction/handoff.js'
import { scopeOfSessionId } from '../../src/scope.js'
import { tempRoot } from '../fixtures/temp-root.js'

describe('session handoff documents', () => {
  it('resolves sanitized per-session paths under <rootDir>/handoffs/', async () => {
    const dir = await tempRoot('dsh-handoff-path-')
    expect(handoffPathForSession(dir, 'sess-123')).toBe(join(dir, 'handoffs', 'sess-123.md'))
    expect(handoffPathForSession(dir, 'dir/traversal/../evil')).toBe(
      join(dir, 'handoffs', `${scopeOfSessionId('dir/traversal/../evil')}.md`),
    )
  })

  it('creates the handoffs directory for the agent to write into', async () => {
    const dir = await tempRoot('dsh-handoff-prepare-')
    expect(existsSync(handoffDirOf(dir))).toBe(false)
    expect(ensureHandoffDir(dir)).toBe(true)
    expect(existsSync(handoffDirOf(dir))).toBe(true)
    expect(readHandoff(handoffPathForSession(dir, 'sess-a')).exists).toBe(false)
  })

  it('reports a blocked handoffs directory instead of throwing', async () => {
    const dir = await tempRoot('dsh-handoff-blocked-')
    writeFileSync(handoffDirOf(dir), 'not a directory', 'utf8')
    expect(ensureHandoffDir(dir)).toBe(false)
  })

  it('reports a missing document without throwing', async () => {
    const dir = await tempRoot('dsh-handoff-read-')
    const path = handoffPathForSession(dir, 'missing')
    expect(readHandoff(path)).toEqual({
      path,
      exists: false,
      hasContent: false,
      bytes: 0,
      mtimeMs: 0,
      content: undefined,
    })
  })

  it('reads the exact content and mtime the agent wrote', async () => {
    const dir = await tempRoot('dsh-handoff-write-')
    const path = handoffPathForSession(dir, 'sess-write')
    mkdirSync(handoffDirOf(dir), { recursive: true })
    writeFileSync(path, '## User Requirements (Verbatim)\n\nkeep me\n', 'utf8')

    const first = readHandoff(path)
    expect(first.exists).toBe(true)
    expect(first.content).toBe('## User Requirements (Verbatim)\n\nkeep me\n')
    expect(first.mtimeMs).toBe(statSync(path).mtimeMs)

    writeFileSync(path, '', 'utf8')
    expect(first.hasContent).toBe(true)
    expect(readHandoff(path)).toMatchObject({ exists: false, hasContent: false })

    writeFileSync(path, '   \n\t  ', 'utf8')
    expect(readHandoff(path)).toMatchObject({ exists: true, hasContent: false })

    const writtenMtime = writeHandoff(path, '## Context & Goal\n\nUpdated')
    expect(writtenMtime).toBe(statSync(path).mtimeMs)
    expect(readHandoff(path)).toMatchObject({ exists: true, hasContent: true, mtimeMs: writtenMtime })
  })

  it('prunes only expired markdown files in <rootDir>/handoffs/', async () => {
    const dir = await tempRoot('dsh-handoff-prune-')
    const old = join(handoffDirOf(dir), 'old.md')
    const fresh = join(handoffDirOf(dir), 'fresh.md')
    const ignored = join(handoffDirOf(dir), 'notes.txt')
    mkdirSync(handoffDirOf(dir), { recursive: true })
    for (const path of [old, fresh, ignored]) writeFileSync(path, 'x', 'utf8')
    const twoDaysAgo = (Date.now() - 2 * 24 * 60 * 60 * 1000) / 1000
    utimesSync(old, twoDaysAgo, twoDaysAgo)

    const removed = pruneExpiredHandoffs(dir, Date.now() - 24 * 60 * 60 * 1000)
    expect(removed).toBe(1)
    expect(existsSync(old)).toBe(false)
    expect(existsSync(fresh)).toBe(true)
    expect(existsSync(ignored)).toBe(true)
  })

  it('creates an initial skeleton once and never overwrites an existing handoff', async () => {
    const dir = await tempRoot('dsh-handoff-init-')
    const path = handoffPathForSession(dir, 'sess-init')

    const first = ensureHandoffFile(path)
    expect(first.created).toBe(true)
    expect(first.mtimeMs).toBeGreaterThan(0)
    expect(readFileSync(path, 'utf8')).toBe(INITIAL_HANDOFF_TEMPLATE)
    expect(INITIAL_HANDOFF_TEMPLATE).toContain('## Settled Decisions & Dead Ends')

    writeFileSync(path, '## Context & Goal\n\nCustom state.\n', 'utf8')
    const second = ensureHandoffFile(path)
    expect(second.created).toBe(false)
    expect(readFileSync(path, 'utf8')).toBe('## Context & Goal\n\nCustom state.\n')

    // A 0-byte empty file is treated as absent and re-seeded.
    writeFileSync(path, '', 'utf8')
    const third = ensureHandoffFile(path)
    expect(third.created).toBe(true)
    expect(readFileSync(path, 'utf8')).toBe(INITIAL_HANDOFF_TEMPLATE)
  })

  it('re-seeds a whitespace-only handoff and propagates non-ENOENT read errors', async () => {
    const dir = await tempRoot('dsh-handoff-ws-err-')
    const path = handoffPathForSession(dir, 'sess-ws')
    mkdirSync(handoffDirOf(dir), { recursive: true })
    writeFileSync(path, '   \n', 'utf8')

    const seeded = ensureHandoffFile(path)
    expect(seeded.created).toBe(true)
    expect(readFileSync(path, 'utf8')).toBe(INITIAL_HANDOFF_TEMPLATE)

    const blockedFile = join(dir, 'not-a-dir')
    writeFileSync(blockedFile, 'x', 'utf8')
    expect(() => readHandoff(join(blockedFile, 'child.md'))).toThrow()
  })

  it('formats single-line, multiline, parent, and oversized verbatim entries cleanly', () => {
    expect(formatVerbatimEntry({ text: '   ', role: 'user' })).toBeUndefined()
    expect(formatVerbatimEntry({ text: 'Fix parser bug', role: 'user' })).toBe('- Fix parser bug')
    expect(formatVerbatimEntry({ text: 'Line 1\n\n## Heading\nLine 3', role: 'user' })).toBe(
      '- Line 1\n\n  ## Heading\n  Line 3',
    )
    expect(formatVerbatimEntry({ text: 'Audit auth.ts\nDo not edit.', role: 'parent' })).toBe(
      '- [parent] Audit auth.ts\n  Do not edit.',
    )

    const huge = 'x'.repeat(MAX_VERBATIM_ENTRY_CHARS + 200)
    const formatted = formatVerbatimEntry({ text: huge, role: 'user', seq: 42 })!
    expect(formatted).toContain('… [truncated; full message in history item i42]')
    expect(formatted.startsWith(`- ${'x'.repeat(MAX_VERBATIM_ENTRY_CHARS)}\n`)).toBe(true)
    expect(formatted.length).toBeLessThan(huge.length)
  })

  it('inserts verbatim entries into the verbatim section across document layouts', () => {
    const fromEmpty = insertVerbatimEntry('', '- First task')
    expect(fromEmpty).toBe(`${INITIAL_HANDOFF_TEMPLATE}\n- First task\n`)

    const second = insertVerbatimEntry(fromEmpty, '- Second task')
    expect(second).toBe(`${INITIAL_HANDOFF_TEMPLATE}\n- First task\n- Second task\n`)

    // Missing heading is recreated at the end without disturbing existing notes.
    const recovered = insertVerbatimEntry('## Context & Goal\n\nWorking.\n', '- Keep this')
    expect(recovered).toBe(`## Context & Goal\n\nWorking.\n\n${VERBATIM_SECTION_HEADING}\n\n- Keep this\n`)

    // Even if another section appears after the verbatim heading, new entries land inside verbatim.
    const reordered = [
      '## Context & Goal',
      '',
      'Active.',
      '',
      VERBATIM_SECTION_HEADING,
      '',
      '- First',
      '',
      '## Trailing Notes',
      '',
      'Extra.',
      '',
    ].join('\n')
    const inserted = insertVerbatimEntry(reordered, '- Second')
    expect(inserted).toContain('- First\n- Second\n\n## Trailing Notes')
  })

  it('extracts human user and direct parent-agent messages while ignoring non-parent and harness traffic', () => {
    const parentId = SessionId('parent-sess')
    const childId = SessionId('child-sess')
    const siblingId = SessionId('sibling-sess')

    const root = createTestSession(parentId)
    const child = createTestSession(childId, undefined, {
      version: 4,
      id: childId,
      createdAt: Date.now(),
      isSeeded: false,
      origin: 'subagent',
      delegationDepth: 1,
      parentSession: parentId,
    })

    const humanEvent = root.append(
      'user/message',
      createUserMessage({ content: [{ type: 'text', text: 'Ship the fix' }], source: { kind: 'user' } }),
      { surfaceOp: 'append' },
    )
    expect(extractVerbatimRequirement(root, humanEvent)).toEqual({
      text: 'Ship the fix',
      role: 'user',
      seq: Number(humanEvent.seq),
    })

    // Subagent initial delegation: strips DSH relay prefix and automatic result-delivery boilerplate.
    const parentTaskEvent = child.append(
      'user/message',
      createUserMessage({
        content: [
          { type: 'text', text: 'Agent lead sent a message: ' },
          { type: 'text', text: 'Inspect src/index.ts\nReport findings.' },
          {
            type: 'text',
            text: 'Your final answer is delivered automatically if your parent is still online. Include the result.',
          },
        ],
        source: { kind: 'agent-message', form: 'relay', senderSessionId: parentId } as never,
      }),
      { surfaceOp: 'append' },
    )
    expect(extractVerbatimRequirement(child, parentTaskEvent)).toEqual({
      text: 'Inspect src/index.ts\nReport findings.',
      role: 'parent',
      seq: Number(parentTaskEvent.seq),
    })

    // Child -> parent send_message must NOT enter the parent's verbatim requirements.
    const childReportEvent = root.append(
      'user/message',
      createUserMessage({
        content: [
          { type: 'text', text: 'Agent worker-1 sent a message: ' },
          { type: 'text', text: 'Done auditing.' },
        ],
        source: { kind: 'agent-message', form: 'relay', senderSessionId: childId } as never,
      }),
      { surfaceOp: 'append' },
    )
    expect(extractVerbatimRequirement(root, childReportEvent)).toBeUndefined()

    // Sibling -> child send_message is not from the parent and is ignored.
    const siblingEvent = child.append(
      'user/message',
      createUserMessage({
        content: [{ type: 'text', text: 'Peer note' }],
        source: { kind: 'agent-message', form: 'relay', senderSessionId: siblingId } as never,
      }),
      { surfaceOp: 'append' },
    )
    expect(extractVerbatimRequirement(child, siblingEvent)).toBeUndefined()

    // Harness/runtime notices are ignored.
    for (const kind of ['subagent-settled', 'continuity', 'time-context', 'retry', 'user-question-reply']) {
      const ignored = root.append(
        'user/message',
        createUserMessage({ content: [{ type: 'text', text: 'Notice' }], source: { kind } as never }),
        { surfaceOp: 'append' },
      )
      expect(extractVerbatimRequirement(root, ignored)).toBeUndefined()
    }
  })

  it('appends verbatim requirements atomically and reports before/after mtime', async () => {
    const dir = await tempRoot('dsh-handoff-append-')
    const path = handoffPathForSession(dir, 'sess-append')

    const first = appendVerbatimRequirement(path, { text: 'First requirement', role: 'user' })
    expect(first.written).toBe(true)
    expect(first.beforeMtimeMs).toBe(0)
    expect(first.afterMtimeMs).toBeGreaterThan(0)

    const second = appendVerbatimRequirement(path, { text: 'Parent steer', role: 'parent' })
    expect(second.written).toBe(true)
    expect(second.beforeMtimeMs).toBe(first.afterMtimeMs)
    expect(readFileSync(path, 'utf8')).toBe(
      `${INITIAL_HANDOFF_TEMPLATE}\n- First requirement\n- [parent] Parent steer\n`,
    )
  })
})
