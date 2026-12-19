import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { type Agent } from '@deepseek-ai/dsh-agent'
import { SessionId } from '@deepseek-ai/dsh-session'
import { createTestSession as createSession, TestSessionDataService } from './fixtures/test-session.js'
import SystemPrompt, { renderPrompt } from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import * as HistoryNotes from '../src/index.js'
import { PRIVATE_STATE_POLICY, PRIVATE_STATE_SECTION_NAME } from '../src/history/private-state.js'
import { MEMORY_GUIDANCE_SECTION_NAME } from '../src/memory/index.js'
import { settle } from './fixtures/fixtures.js'
import { onTempCleanup, tempRoot } from './fixtures/temp-root.js'

describe('Private-State Policy & Lifecycle Invariants', () => {
  async function createHarness(
    config: Record<string, unknown> = {},
    systemPromptOptions: Record<string, unknown> = {},
  ) {
    const dir = await tempRoot('dsh-private-state-test-')
    const { rootDir: _, ...restConfig } = config
    const ctx = new Context()
    onTempCleanup(() => ctx.fiber.dispose())
    await ctx.plugin(TestSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt, systemPromptOptions)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)
    await ctx.plugin(HistoryNotes, { ...restConfig, rootDir: dir })
    return { ctx, dir }
  }

  function createTestSession(id = 'sess-test-private-state') {
    const sessionId = SessionId(id)
    const session = createSession(sessionId)
    const agent = {
      id: sessionId,
      session,
      inbox: { nextStep: [] },
      inject: () => {},
    } as unknown as Agent
    return { session, agent }
  }

  it('Default: history tools yes, static privacy yes, dynamic notes hint absent', async () => {
    const { ctx } = await createHarness()
    const { session, agent } = createTestSession()

    // Announce session
    ctx.emit('session/created', session)
    await settle()

    const assembly = await ctx.systemPrompt.assemble({ agent })

    // 1. Static privacy policy present with exact expected metadata
    const privateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)
    expect(privateSection).toBeDefined()
    expect(privateSection!.text).toBe(PRIVATE_STATE_POLICY)
    expect(privateSection!.text).toContain('## Session History')

    // Relative ordering: continuity:memory (9200) precedes continuity:history (9250)
    const sectionNames = assembly.sections.map(s => s.name)
    const privateIdx = sectionNames.indexOf(PRIVATE_STATE_SECTION_NAME)
    const memoryIdx = sectionNames.indexOf(MEMORY_GUIDANCE_SECTION_NAME)
    expect(memoryIdx).toBeGreaterThan(-1)
    expect(privateIdx).toBeGreaterThan(memoryIdx)

    // 2. History tools registered, no notes tools
    expect(assembly.tools.some(t => t.name === 'history')).toBe(true)
    expect(assembly.tools.some(t => t.name.startsWith('notes_'))).toBe(false)
    expect(assembly.tools.some(t => t.name.startsWith('history_'))).toBe(false)

    // 3. Dynamic thread hint absent
    const hint = assembly.contexts.find(c => c.name === 'notes:thread_hint')
    expect(hint).toBeUndefined()

    const rendered = renderPrompt(assembly)
    expect(rendered).toContain('## Session History')
  })

  it('history disabled (history.enabled=false): history tools absent, static privacy absent', async () => {
    const { ctx } = await createHarness({
      history: { enabled: false },
    })
    const { session, agent } = createTestSession()
    ctx.emit('session/created', session)
    await settle()

    const assembly = await ctx.systemPrompt.assemble({ agent })

    // Static privacy section absent
    const privateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)
    expect(privateSection).toBeUndefined()

    // History tools absent
    expect(assembly.tools.some(t => t.name === 'history' || t.name.startsWith('history_'))).toBe(false)
    expect(assembly.tools.some(t => t.name.startsWith('notes_'))).toBe(false)
  })

  it('record disabled (record.enabled=false): history tools absent, static privacy absent', async () => {
    const { ctx } = await createHarness({
      record: { enabled: false },
    })
    const { session, agent } = createTestSession()
    ctx.emit('session/created', session)
    await settle()

    const assembly = await ctx.systemPrompt.assemble({ agent })

    // Static privacy section absent
    const privateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)
    expect(privateSection).toBeUndefined()

    // History tools absent
    expect(assembly.tools.some(t => t.name === 'history' || t.name.startsWith('history_'))).toBe(false)
  })

  it('Runtime-context suppressed (includeRuntimeContext=false): tools yes, static privacy yes, dynamic hint absent', async () => {
    const { ctx } = await createHarness({}, { includeRuntimeContext: false })
    const { session, agent } = createTestSession()
    ctx.emit('session/created', session)
    await settle()

    const assembly = await ctx.systemPrompt.assemble({ agent })

    // Tools available
    expect(assembly.tools.some(t => t.name === 'history')).toBe(true)
    expect(assembly.tools.some(t => t.name.startsWith('history_'))).toBe(false)
    expect(assembly.tools.some(t => t.name.startsWith('notes_'))).toBe(false)

    // Static privacy section remains present
    const privateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)
    expect(privateSection).toBeDefined()
    expect(privateSection!.text).toBe(PRIVATE_STATE_POLICY)

    // Dynamic contexts completely absent
    expect(assembly.contexts.length).toBe(0)
  })

  it('memory.language=none: private-state policy unaffected', async () => {
    const { ctx } = await createHarness({
      memory: { enabled: true, language: 'none' },
    })
    const { session, agent } = createTestSession()
    ctx.emit('session/created', session)
    await settle()

    const assembly = await ctx.systemPrompt.assemble({ agent })

    // Private state policy present
    const privateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)
    expect(privateSection).toBeDefined()

    // Memory guidance absent
    const memorySection = assembly.sections.find(s => s.name === MEMORY_GUIDANCE_SECTION_NAME)
    expect(memorySection).toBeUndefined()
  })

  it('memory.enabled=false: private-state policy unaffected', async () => {
    const { ctx } = await createHarness({
      memory: { enabled: false },
    })
    const { session, agent } = createTestSession()
    ctx.emit('session/created', session)
    await settle()

    const assembly = await ctx.systemPrompt.assemble({ agent })

    // Private state policy present
    const privateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)
    expect(privateSection).toBeDefined()

    // Memory guidance absent
    const memorySection = assembly.sections.find(s => s.name === MEMORY_GUIDANCE_SECTION_NAME)
    expect(memorySection).toBeUndefined()
  })

  describe('Exhaustive Configuration Matrix Table-Driven Regression Test', () => {
    const booleanOptions = [false, true]
    const matrix: Array<{
      historyEnabled: boolean
      recordEnabled: boolean
      includeRuntimeContext: boolean
    }> = []

    for (const historyEnabled of booleanOptions) {
      for (const recordEnabled of booleanOptions) {
        for (const includeRuntimeContext of booleanOptions) {
          matrix.push({
            historyEnabled,
            recordEnabled,
            includeRuntimeContext,
          })
        }
      }
    }

    it.each(matrix)(
      'Matrix case: hist=$historyEnabled, rec=$recordEnabled, rtCtx=$includeRuntimeContext',
      async ({ historyEnabled, recordEnabled, includeRuntimeContext }) => {
        const { ctx } = await createHarness(
          {
            history: { enabled: historyEnabled },
            record: { enabled: recordEnabled },
          },
          {
            includeRuntimeContext,
          },
        )

        const { session, agent } = createTestSession(
          `sess-matrix-${historyEnabled}-${recordEnabled}-${includeRuntimeContext}`,
        )
        ctx.emit('session/created', session)
        await settle()

        const assembly = await ctx.systemPrompt.assemble({ agent })

        const isHistoryTool = (t: { name: string }) => t.name === 'history' || t.name.startsWith('history_')

        const privateTools = assembly.tools.filter(isHistoryTool)
        const privateStateSection = assembly.sections.find(s => s.name === PRIVATE_STATE_SECTION_NAME)

        // Core Primary Property:
        // AnyPrivateToolExposed => PrivateStatePolicyVisible
        if (privateTools.length > 0) {
          expect(privateStateSection).toBeDefined()
          expect(privateStateSection!.text).toBe(PRIVATE_STATE_POLICY)
        } else {
          expect(privateStateSection).toBeUndefined()
        }

        // Prompt visibility check: rendered prompt contains private state policy iff private tools are exposed
        const rendered = renderPrompt(assembly)
        if (privateTools.length > 0) {
          expect(rendered).toContain('## Session History')
        } else {
          expect(rendered).not.toContain('## Session History')
        }

        // Dynamic hint suppression check: notes hint must never exist
        const hintContext = assembly.contexts.find(c => c.name === 'notes:thread_hint')
        expect(hintContext).toBeUndefined()
      },
    )
  })
})
