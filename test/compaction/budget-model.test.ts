/**
 * Closed-system verification for the compaction budget state machine:
 * 1. Exact regressions for production stale-pressure / restart / abort incidents.
 * 2. Implementation-level bounded explicit-state model checking (BFS) over the
 *    real `compactionProjectionDefinition` and `CompactionBudgetState`.
 * 3. Seeded stateful property-based testing driving the full mounted Cordis
 *    plugin, real Session journal, filesystem handoffs, and host restarts.
 */

import { describe, expect, it } from 'vitest'
import { mkdirSync, utimesSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { agentEvents, type Agent } from '@deepseek-ai/dsh-agent'
import type { CommandInvocation } from '@deepseek-ai/dsh-commands'
import {
  createAssistantMessage,
  createSystemMessage,
  createUserMessage,
  type Message,
  type UserMessage,
} from '@deepseek-ai/dsh-llm'
import { SessionId, type Session, type SessionEvent } from '@deepseek-ai/dsh-session'
import * as HistoryNotes from '../../src/index.js'
import {
  compactionProjectionDefinition,
  hasFreshPressureSample,
  pressureSampleKey,
  type CompactionProjectionState,
} from '../../src/compaction/compaction-projection.js'
import { handoffPathForSession } from '../../src/compaction/handoff.js'
import { createCompactionBudgetState } from '../../src/compaction/state.js'
import { createTestSession } from '../fixtures/test-session.js'
import {
  announce,
  fakeAgent,
  mountPlugins,
  publish,
  say,
  testModelSelection,
  testSignal,
  testTokenMeter,
} from '../fixtures/fixtures.js'
import { installSessionLogs } from '../fixtures/session-log-fixture.js'
import { tempRoot } from '../fixtures/temp-root.js'

const contentText = (message: Message): string =>
  (message.content as readonly { type: string; text?: string }[]).map(block => block.text ?? '').join('')

function handoffDoc(marker: string): string {
  return [
    '## Context & Goal',
    '',
    `Cold-start brief ${marker}.`,
    '',
    '## Anchors & Live State',
    '',
    'Active anchors.',
    '',
    '## Next Steps',
    '',
    'Continue.',
    '',
    '## User Requirements (Verbatim)',
    '',
    marker,
  ].join('\n')
}

interface MountedRuntime {
  readonly ctx: Context
  readonly agent: Agent
  readonly runCompactCommand: (rawInput?: string) => Promise<{ kind: string; text?: string }>
  readonly updateThresholdRatio: (ratio: number) => Promise<void>
}

interface SimulationHarness {
  readonly dir: string
  readonly session: Session
  readonly handoffPath: string
  readonly settleUsage: (tokens: number, kind?: 'message' | 'attempt-stream') => void
  readonly abortAttemptWithoutUsage: () => void
  readonly writeHandoff: () => void
  readonly appendSteer: (text: string) => void
  readonly endTurn: () => void
  readonly runCompact: (rawInput?: string) => Promise<{ kind: string; text?: string }>
  readonly stepEnter: () => Promise<{ notices: UserMessage[]; compacted: boolean }>
  readonly stepReject: () => Promise<{ compacted: boolean }>
  readonly restartHost: () => Promise<void>
  readonly switchWindow: (window: number) => void
  readonly updateThresholdRatio: (ratio: number) => Promise<void>
  readonly summaryCount: () => number
  readonly getState: () => {
    readonly pressureTokens: number | undefined
    readonly contextWindow: number
    readonly thresholdRatio: number
    readonly hasCompacted: boolean
    readonly hasFreshUsage: boolean
  }
}

let simCounter = 0

async function createSimulationHarness(
  options: {
    readonly initialWindow?: number
    readonly initialThresholdRatio?: number
  } = {},
): Promise<SimulationHarness> {
  const dir = await tempRoot('dsh-continuity-model-')
  const id = `sess-model-${++simCounter}`
  const session = createTestSession(SessionId(id))
  const handoffPath = handoffPathForSession(dir, session.id)

  const env = {
    pressureTokens: undefined as number | undefined,
    contextWindow: options.initialWindow ?? 1_000_000,
    thresholdRatio: options.initialThresholdRatio ?? 0.4,
    hasCompacted: false,
    hasFreshUsage: false,
    turn: 1,
    step: 0,
    mtimeBumpMs: 2_000,
  }

  const mount = async (): Promise<MountedRuntime> => {
    const ctx = new Context()
    installSessionLogs(ctx, dir)
    const registered: Array<{ name: string; handler: (invocation: CommandInvocation) => unknown }> = []
    ctx.provide('commands', {
      register(definition: { name: string; handler: (invocation: CommandInvocation) => unknown }) {
        registered.push(definition)
        return () => undefined
      },
    })
    ctx.provide(
      'tokenMeter',
      testTokenMeter(
        () => env.pressureTokens ?? 0,
        (message: Message) => Math.ceil(contentText(message).length / 4) + 8,
        () => env.pressureTokens,
      ),
    )
    ctx.provide('llm', {
      resolveModelInfo: async () => ({ context: { contextWindow: env.contextWindow } }),
      stream: async function* () {
        yield { type: 'text-delta' as const, index: 0, text: handoffDoc('SYNTH') }
        yield { type: 'finish' as const, reason: { kind: 'stop' as const } }
      },
    })
    await mountPlugins(ctx, dir, {
      memory: { enabled: false },
      record: { enabled: false },
      tokenBudget: { enabled: true, thresholdRatio: env.thresholdRatio },
    })
    announce(ctx, session)

    const agent = Object.assign(fakeAgent(id), {
      session,
      options: { provider: 'test', model: 'test-model' },
      ctx,
      runMaintenance: async (task: (signal: AbortSignal) => Promise<unknown>) => task(new AbortController().signal),
    }) as unknown as Agent
    await ctx.serial('agent/created', { agent, source: 'startup' })

    return {
      ctx,
      agent,
      runCompactCommand: async (rawInput = '') => {
        const compact = registered.find(candidate => candidate.name === 'compact')
        if (!compact) throw new Error('expected /compact command')
        return (await compact.handler({
          agent,
          rawInput,
          attachments: [],
          signal: testSignal,
          commandId: 'cmd-sim',
        } as unknown as CommandInvocation)) as { kind: string; text?: string }
      },
      updateThresholdRatio: async ratio => {
        const [fiber] = ctx.registry.get(HistoryNotes)?.fibers ?? []
        if (!fiber) throw new Error('expected HistoryNotes fiber')
        const raw = (fiber.rawConfig ?? {}) as Record<string, unknown>
        await fiber.update(
          { ...raw, tokenBudget: { ...(raw.tokenBudget as Record<string, unknown>), thresholdRatio: ratio } },
          true,
        )
      },
    }
  }

  let runtime = await mount()

  // Seed initial working surface.
  session.append('turn/start', { turn: 1 })
  session.append('step/start', { turn: 1, step: 1 })
  const sys = session.append(
    'system/message',
    { turn: 1, step: 1, message: createSystemMessage('System.') },
    { surfaceOp: 'append' },
  )
  publish(runtime.ctx, session, sys)
  say(runtime.ctx, session, 'Start task.')

  const summaryCount = (): number =>
    session.snapshotEvents().filter(event => event.type === 'compaction/summary').length

  const settleUsage = (tokens: number, kind: 'message' | 'attempt-stream' = 'message'): void => {
    env.step += 1
    env.pressureTokens = tokens
    env.hasFreshUsage = true
    if (kind === 'attempt-stream') {
      const attempt = session.append('assistant/attempt', {
        turn: env.turn,
        step: env.step,
        stream: [
          {
            type: 'chunk',
            time: Date.now(),
            chunk: { type: 'usage', usage: { inputTokens: tokens, outputTokens: 1, totalTokens: tokens + 1 } },
          },
        ],
      } as never)
      publish(runtime.ctx, session, attempt)
      return
    }
    const msg = session.append(
      'assistant/message',
      {
        turn: env.turn,
        step: env.step,
        message: createAssistantMessage({
          source: { provider: 'test', model: 'test-model' },
          content: [{ type: 'text', text: `Reply ${env.step}.` }],
        }),
        stream: [],
        usage: { inputTokens: tokens, outputTokens: 1, totalTokens: tokens + 1 },
      },
      { surfaceOp: 'append' },
    )
    publish(runtime.ctx, session, msg)
  }

  const abortAttemptWithoutUsage = (): void => {
    env.step += 1
    const attempt = session.append('assistant/attempt', {
      turn: env.turn,
      step: env.step,
      stream: [],
    } as never)
    publish(runtime.ctx, session, attempt)
  }

  const writeHandoff = (): void => {
    env.mtimeBumpMs += 5_000
    mkdirSync(dirname(handoffPath), { recursive: true })
    writeFileSync(handoffPath, handoffDoc(`UPDATE-${env.mtimeBumpMs}`), 'utf8')
    const stamp = (Date.now() + env.mtimeBumpMs) / 1000
    utimesSync(handoffPath, stamp, stamp)
  }

  const appendSteer = (text: string): void => {
    say(runtime.ctx, session, text)
  }

  const endTurn = (): void => {
    const ev = session.append('turn/end', { turn: env.turn, reason: { kind: 'completed' } } as never)
    publish(runtime.ctx, session, ev)
    env.turn += 1
    env.step = 0
  }

  const runCompact = async (rawInput = ' --now'): Promise<{ kind: string; text?: string }> => {
    const before = summaryCount()
    const res = await runtime.runCompactCommand(rawInput)
    if (summaryCount() > before) {
      env.hasCompacted = true
      env.hasFreshUsage = false
    }
    return res
  }

  const stepEnter = async (): Promise<{ notices: UserMessage[]; compacted: boolean }> => {
    env.step += 1
    const before = summaryCount()
    const input = [createUserMessage({ content: [{ type: 'text', text: 'Step.' }], source: { kind: 'user' } })]
    const decision = await agentEvents(runtime.ctx, runtime.agent).waterfall(
      'agent/pre-step',
      {
        agent: runtime.agent,
        messages: input,
        turn: env.turn,
        step: env.step,
        signal: testSignal,
        modelSelection: testModelSelection,
      } as never,
      async () => ({ kind: 'enter' as const, messages: input }),
    )
    const compacted = summaryCount() > before
    if (compacted) {
      env.hasCompacted = true
      env.hasFreshUsage = false
    }
    const entered = decision as { kind: string; messages?: UserMessage[] }
    const notices = (entered.messages ?? []).slice(input.length)
    return { notices, compacted }
  }

  const stepReject = async (): Promise<{ compacted: boolean }> => {
    const before = summaryCount()
    const input = [createUserMessage({ content: [{ type: 'text', text: 'Rejected.' }], source: { kind: 'user' } })]
    await agentEvents(runtime.ctx, runtime.agent).waterfall(
      'agent/pre-step',
      {
        agent: runtime.agent,
        messages: input,
        turn: env.turn,
        step: env.step + 1,
        signal: testSignal,
        modelSelection: testModelSelection,
      } as never,
      async () => ({ kind: 'reject' as const }),
    )
    const compacted = summaryCount() > before
    if (compacted) {
      env.hasCompacted = true
      env.hasFreshUsage = false
    }
    return { compacted }
  }

  const restartHost = async (): Promise<void> => {
    await runtime.ctx.fiber.dispose()
    // Persisted session log and sticky contextPressure survive; all in-memory budget state is lost.
    runtime = await mount()
  }

  return {
    dir,
    session,
    handoffPath,
    settleUsage,
    abortAttemptWithoutUsage,
    writeHandoff,
    appendSteer,
    endTurn,
    runCompact,
    stepEnter,
    stepReject,
    restartHost,
    switchWindow: window => {
      env.contextWindow = window
    },
    updateThresholdRatio: async ratio => {
      env.thresholdRatio = ratio
      await runtime.updateThresholdRatio(ratio)
    },
    summaryCount,
    getState: () => ({
      pressureTokens: env.pressureTokens,
      contextWindow: env.contextWindow,
      thresholdRatio: env.thresholdRatio,
      hasCompacted: env.hasCompacted,
      hasFreshUsage: env.hasFreshUsage,
    }),
  }
}

function noticeKindOf(message: UserMessage): 'gauge' | 'arm' | 'fallback' | 'failure' | 'other' {
  const summary = (message.source as { summary?: string }).summary ?? ''
  if (summary === 'Context budget gauge') return 'gauge'
  if (summary === 'Update the handoff now: compaction threshold reached') return 'arm'
  if (summary === 'Compaction waiting for the handoff update') return 'fallback'
  if (summary === 'Automatic compaction failed') return 'failure'
  return 'other'
}

function parseGaugePercent(message: UserMessage): number {
  const match = /Context meter: (\d+)%/.exec(contentText(message))
  if (!match) throw new Error(`expected Context meter percent in: ${contentText(message)}`)
  return Number(match[1])
}

describe('production incident regressions (stale pressure, restart, abort)', () => {
  it('replays SEG 17: manual /compact --now at 40% followed by host restart never re-arms or double-compacts', async () => {
    const sim = await createSimulationHarness({ initialWindow: 1_000_000, initialThresholdRatio: 0.4 })
    sim.settleUsage(401_156)
    sim.writeHandoff()
    expect((await sim.runCompact(' --now')).kind).toBe('success')
    expect(sim.summaryCount()).toBe(1)

    // Host restart wipes in-memory state while contextPressure keeps 401,156.
    await sim.restartHost()

    // Step 1 after restart must not arm, gauge, or compact.
    const first = await sim.stepEnter()
    expect(first.notices).toHaveLength(0)
    expect(first.compacted).toBe(false)
    expect(sim.summaryCount()).toBe(1)

    // New window settles at 30k (~3%): still silent, never double-compacts.
    sim.settleUsage(30_399)
    sim.writeHandoff()
    const second = await sim.stepEnter()
    expect(second.notices).toHaveLength(0)
    expect(second.compacted).toBe(false)
    expect(sim.summaryCount()).toBe(1)
  })

  it('replays SEG 12: auto-compact at 40% + aborted attempt without usage + host restart never re-arms', async () => {
    const sim = await createSimulationHarness({ initialWindow: 1_000_000, initialThresholdRatio: 0.4 })
    sim.settleUsage(402_097)
    const arm = await sim.stepEnter()
    expect(arm.notices.map(noticeKindOf)).toEqual(['arm'])
    sim.writeHandoff()
    const cut = await sim.stepEnter()
    expect(cut.compacted).toBe(true)
    expect(sim.summaryCount()).toBe(1)

    // Next step aborts before usage arrives, turn ends, then host restarts.
    sim.abortAttemptWithoutUsage()
    sim.endTurn()
    await sim.restartHost()

    const resume = await sim.stepEnter()
    expect(resume.notices).toHaveLength(0)
    expect(resume.compacted).toBe(false)
    expect(sim.summaryCount()).toBe(1)
  })

  it('replays SEG 6 & SEG 4: manual /compact --now below threshold (13% / 39%) never emits stale gauge or poisons buckets', async () => {
    const sim = await createSimulationHarness({ initialWindow: 1_000_000, initialThresholdRatio: 0.4 })
    sim.settleUsage(395_000)
    const pre = await sim.stepEnter()
    expect(pre.notices.map(noticeKindOf)).toEqual(['gauge'])
    expect(parseGaugePercent(pre.notices[0]!)).toBe(39)

    sim.writeHandoff()
    expect((await sim.runCompact(' --now')).kind).toBe('success')

    // Step 1 before any post-compaction LLM response: stale 395k must not fire or poison buckets 2..7.
    const step1 = await sim.stepEnter()
    expect(step1.notices).toHaveLength(0)

    // Post-compaction response settles at 2.6% -> silent; later grows to 13% -> bucket 2 fires accurately.
    sim.settleUsage(26_365)
    expect((await sim.stepEnter()).notices).toHaveLength(0)
    sim.settleUsage(134_229)
    const step3 = await sim.stepEnter()
    expect(step3.notices.map(noticeKindOf)).toEqual(['gauge'])
    expect(parseGaugePercent(step3.notices[0]!)).toBe(13)
  })

  it('recognizes provider usage embedded in assistant/attempt stream chunks (1-for-1 with dsh-token-meter)', async () => {
    const sim = await createSimulationHarness({ initialWindow: 1_000_000, initialThresholdRatio: 0.4 })
    sim.settleUsage(200_000)
    expect((await sim.runCompact(' --now')).kind).toBe('success')

    // Attempt without usage leaves sample stale.
    sim.abortAttemptWithoutUsage()
    expect((await sim.stepEnter()).notices).toHaveLength(0)

    // Attempt with stream usage chunk makes the sample fresh again.
    sim.settleUsage(150_000, 'attempt-stream')
    const step = await sim.stepEnter()
    expect(step.notices.map(noticeKindOf)).toEqual(['gauge'])
    expect(parseGaugePercent(step.notices[0]!)).toBe(15)
  })
})

describe('explicit-state bounded model checking (BFS over real projection + CompactionBudgetState)', () => {
  type UsageLevel = 'none' | 'low' | 'mid' | 'above' | 'hard'
  type WindowSize = 'small' | 'large'
  type BfsAction =
    | 'UsageLow'
    | 'UsageMid'
    | 'UsageAbove'
    | 'UsageHard'
    | 'AbortNoUsage'
    | 'HandoffWrite'
    | 'ManualCompact'
    | 'StepEnter'
    | 'StepReject'
    | 'TurnEnd'
    | 'HostRestart'
    | 'SwitchWindowSmall'
    | 'SwitchWindowLarge'

  interface BfsState {
    readonly seq: number
    readonly proj: CompactionProjectionState
    readonly pressureTokens: number | undefined
    readonly window: WindowSize
    readonly handoffMtime: number
    readonly armed:
      | { readonly baselineMtimeMs: number; readonly armedSteps: number; readonly fallbackNoticeSent: boolean }
      | undefined
    readonly spentSample: string | undefined
    readonly lastBucket: number
    readonly sawUsageSinceCompaction: boolean
  }

  const WINDOW_TOKENS: Record<WindowSize, number> = { small: 200_000, large: 1_000_000 }
  const THRESHOLD_RATIO = 0.4
  const USAGE_TOKENS: Record<Exclude<UsageLevel, 'none'>, number> = {
    low: 10_000, // 5% of small, 1% of large
    mid: 150_000, // 75% of small (>= 40%), 15% of large (< 40%)
    above: 420_000, // >= 40% of both
    hard: 920_000, // >= 90% hard pressure of both
  }

  function canonicalKey(s: BfsState): string {
    const fresh = hasFreshPressureSample(s.proj)
    const handoffUpdated = s.armed !== undefined && s.handoffMtime > s.armed.baselineMtimeMs
    const spentCurrent = s.pressureTokens !== undefined && s.spentSample === pressureSampleKey(s.proj, s.pressureTokens)
    return JSON.stringify([
      s.proj.lastCompactionSeq !== null,
      fresh,
      s.pressureTokens ?? -1,
      s.window,
      s.armed === undefined ? null : [s.armed.armedSteps, s.armed.fallbackNoticeSent, handoffUpdated],
      spentCurrent,
      s.lastBucket,
    ])
  }

  function hydrateBudget(s: BfsState) {
    const budget = createCompactionBudgetState()
    if (s.armed !== undefined) {
      budget.arm('s', s.armed.baselineMtimeMs)
      for (let i = 0; i < s.armed.armedSteps; i++) {
        budget.recordWaitStep('s', s.armed.fallbackNoticeSent && i === s.armed.armedSteps - 1)
      }
    }
    if (s.spentSample !== undefined) {
      budget.recordCut('s', s.spentSample, false)
      if (s.armed !== undefined) {
        budget.arm('s', s.armed.baselineMtimeMs)
        for (let i = 0; i < s.armed.armedSteps; i++) {
          budget.recordWaitStep('s', s.armed.fallbackNoticeSent && i === s.armed.armedSteps - 1)
        }
      }
    }
    if (s.lastBucket >= 0) budget.recordNotifiedBucket('s', s.lastBucket)
    return budget
  }

  function snapshotBudget(
    budget: ReturnType<typeof createCompactionBudgetState>,
    prev: BfsState,
  ): Pick<BfsState, 'armed' | 'spentSample' | 'lastBucket'> {
    const armed = budget.getArmed('s')
    const currentKey = prev.pressureTokens !== undefined ? pressureSampleKey(prev.proj, prev.pressureTokens) : undefined
    const spentSample =
      currentKey !== undefined && budget.isSampleSpent('s', currentKey)
        ? currentKey
        : prev.spentSample !== undefined && budget.isSampleSpent('s', prev.spentSample)
          ? prev.spentSample
          : undefined
    let lastBucket = -1
    for (let b = 20; b >= 0; b--) {
      if (!budget.shouldNotifyBucket('s', b)) {
        lastBucket = b
        break
      }
    }
    return {
      armed: armed ? { ...armed } : undefined,
      spentSample,
      lastBucket,
    }
  }

  function applyAction(
    s: BfsState,
    action: BfsAction,
  ): { next: BfsState; notice: 'none' | 'gauge' | 'arm' | 'fallback'; compacted: boolean } {
    const budget = hydrateBudget(s)
    let seq = s.seq
    let proj = s.proj
    let pressureTokens = s.pressureTokens
    let window = s.window
    let handoffMtime = s.handoffMtime
    let sawUsageSinceCompaction = s.sawUsageSinceCompaction
    let notice: 'none' | 'gauge' | 'arm' | 'fallback' = 'none'
    let compacted = false

    const commitCompactionEvent = (): void => {
      seq += 1
      proj = compactionProjectionDefinition.apply(proj, {
        seq,
        time: seq * 1000,
        type: 'compaction/summary',
        data: {
          compactionId: `c-${seq}`,
          summary: [],
          shadowedRange: { start: 0, end: seq - 1 },
          shadowedSeqs: [],
          shadowedTokenCount: 1000,
          provider: 't',
          model: 'm',
        },
      } as unknown as SessionEvent)
      budget.recordCut('s', undefined, true)
      sawUsageSinceCompaction = false
      compacted = true
    }

    const commitUsage = (tokens: number): void => {
      seq += 1
      proj = compactionProjectionDefinition.apply(proj, {
        seq,
        time: seq * 1000,
        type: 'assistant/message',
        data: { usage: { inputTokens: tokens, outputTokens: 1, totalTokens: tokens + 1 }, stream: [] },
      } as unknown as SessionEvent)
      pressureTokens = tokens
      sawUsageSinceCompaction = true
    }

    if (action === 'UsageLow') commitUsage(USAGE_TOKENS.low)
    else if (action === 'UsageMid') commitUsage(USAGE_TOKENS.mid)
    else if (action === 'UsageAbove') commitUsage(USAGE_TOKENS.above)
    else if (action === 'UsageHard') commitUsage(USAGE_TOKENS.hard)
    else if (action === 'AbortNoUsage') {
      seq += 1
      proj = compactionProjectionDefinition.apply(proj, {
        seq,
        time: seq * 1000,
        type: 'assistant/attempt',
        data: { stream: [] },
      } as unknown as SessionEvent)
    } else if (action === 'HandoffWrite') {
      handoffMtime += 1
    } else if (action === 'ManualCompact') {
      commitCompactionEvent()
    } else if (action === 'TurnEnd') {
      budget.disarm('s')
    } else if (action === 'HostRestart') {
      budget.forget('s')
    } else if (action === 'SwitchWindowSmall') {
      window = 'small'
    } else if (action === 'SwitchWindowLarge') {
      window = 'large'
    } else if (action === 'StepEnter' || action === 'StepReject') {
      const enter = action === 'StepEnter'
      const ctxWindow = WINDOW_TOKENS[window]
      const threshold = Math.floor(ctxWindow * THRESHOLD_RATIO)
      if (!hasFreshPressureSample(proj)) {
        if (enter && budget.getArmed('s') !== undefined) budget.disarm('s')
      } else if (pressureTokens !== undefined) {
        const sampleKey = pressureSampleKey(proj, pressureTokens)
        const armed = budget.getArmed('s')
        if (pressureTokens < threshold) {
          const percent = Math.floor((pressureTokens * 100) / ctxWindow)
          const bucket = Math.floor(percent / 5)
          const shouldGauge = bucket >= 2 && budget.shouldNotifyBucket('s', bucket)
          if (enter) {
            if (armed !== undefined) budget.disarm('s')
            budget.clearSpentSample('s')
            if (shouldGauge) {
              budget.recordNotifiedBucket('s', bucket)
              notice = 'gauge'
            }
          }
        } else if (armed !== undefined) {
          const updated = handoffMtime > armed.baselineMtimeMs
          const hard = Math.floor(ctxWindow * 0.9)
          const forced = !updated && (armed.armedSteps >= 5 || pressureTokens >= hard)
          if (updated || forced) {
            budget.disarm('s')
            if (!budget.isSampleSpent('s', sampleKey)) {
              commitCompactionEvent()
            }
          } else if (enter) {
            const sentFallback = !armed.fallbackNoticeSent && armed.armedSteps + 1 >= 2
            budget.recordWaitStep('s', sentFallback)
            if (sentFallback) notice = 'fallback'
          }
        } else if (!budget.isSampleSpent('s', sampleKey)) {
          if (enter) {
            budget.arm('s', handoffMtime)
            notice = 'arm'
          }
        }
      }
    }

    const next: BfsState = {
      seq,
      proj,
      pressureTokens,
      window,
      handoffMtime,
      sawUsageSinceCompaction,
      ...snapshotBudget(budget, { ...s, proj, pressureTokens }),
    }
    return { next, notice, compacted }
  }

  it('satisfies all safety invariants across the exhaustive reachable state space', () => {
    const actions: readonly BfsAction[] = [
      'UsageLow',
      'UsageMid',
      'UsageAbove',
      'UsageHard',
      'AbortNoUsage',
      'HandoffWrite',
      'ManualCompact',
      'StepEnter',
      'StepReject',
      'TurnEnd',
      'HostRestart',
      'SwitchWindowSmall',
      'SwitchWindowLarge',
    ]
    const initial: BfsState = {
      seq: 0,
      proj: compactionProjectionDefinition.init(),
      pressureTokens: undefined,
      window: 'large',
      handoffMtime: 1,
      armed: undefined,
      spentSample: undefined,
      lastBucket: -1,
      sawUsageSinceCompaction: false,
    }

    const visited = new Set<string>([canonicalKey(initial)])
    const queue: Array<{ state: BfsState; trace: readonly BfsAction[] }> = [{ state: initial, trace: [] }]
    let transitions = 0
    const MAX_STATES = 6_000

    for (let head = 0; head < queue.length; head++) {
      const { state, trace } = queue[head]!
      for (const action of actions) {
        const { next, notice, compacted } = applyAction(state, action)
        transitions += 1
        const fullTrace = [...trace, action]
        const staleBefore = state.proj.lastCompactionSeq !== null && !state.sawUsageSinceCompaction
        const threshold = Math.floor(WINDOW_TOKENS[state.window] * THRESHOLD_RATIO)

        // Invariant 1: Never gauge, arm, fallback, or auto-compact on a stale post-compaction sample.
        if ((action === 'StepEnter' || action === 'StepReject') && staleBefore) {
          if (notice !== 'none' || compacted) {
            throw new Error(`Invariant 1 violated (stale sample acted on) via ${fullTrace.join(' -> ')}`)
          }
        }

        // Invariant 2: Never arm or auto-compact when fresh pressure is below threshold.
        if (action === 'StepEnter' && state.pressureTokens !== undefined && state.pressureTokens < threshold) {
          if (notice === 'arm' || compacted) {
            throw new Error(`Invariant 2 violated (armed/cut below threshold) via ${fullTrace.join(' -> ')}`)
          }
        }

        // Invariant 3: Gauge only fires on fresh below-threshold pressure with strictly increasing bucket >= 2.
        if (notice === 'gauge') {
          const pct = Math.floor((state.pressureTokens! * 100) / WINDOW_TOKENS[state.window])
          const bucket = Math.floor(pct / 5)
          if (staleBefore || state.pressureTokens! >= threshold || bucket < 2 || bucket <= state.lastBucket) {
            throw new Error(`Invariant 3 violated (invalid gauge) via ${fullTrace.join(' -> ')}`)
          }
        }

        // Invariant 4: StepReject without a cut never mutates in-memory budget state.
        if (action === 'StepReject' && !compacted) {
          if (
            JSON.stringify(next.armed) !== JSON.stringify(state.armed) ||
            next.lastBucket !== state.lastBucket ||
            next.spentSample !== state.spentSample
          ) {
            throw new Error(`Invariant 4 violated (StepReject mutated state) via ${fullTrace.join(' -> ')}`)
          }
        }

        // Invariant 5: No repeated arm notice while already armed.
        if (state.armed !== undefined && notice === 'arm') {
          throw new Error(`Invariant 5 violated (double arm notice) via ${fullTrace.join(' -> ')}`)
        }

        const key = canonicalKey(next)
        if (!visited.has(key) && visited.size < MAX_STATES) {
          visited.add(key)
          queue.push({ state: next, trace: fullTrace })
        }
      }
    }

    // Sanity check: the BFS actually explored a rich state space.
    expect(visited.size).toBeGreaterThan(200)
    expect(transitions).toBeGreaterThan(2_000)
  })
})

describe('stateful property-based testing (real Cordis plugin + Session + filesystem + HostRestart)', () => {
  function makeRng(seed: number): () => number {
    let x = seed >>> 0
    return () => {
      x ^= x << 13
      x ^= x >>> 17
      x ^= x << 5
      return (x >>> 0) / 0x1_0000_0000
    }
  }

  it('preserves all compaction and gauge invariants across 20 seeded adversarial traces', async () => {
    const usageChoices = [20_000, 120_000, 260_000, 410_000, 920_000] as const
    const windowChoices = [200_000, 1_000_000] as const
    const ratioChoices = [0.4, 0.8] as const

    for (let seed = 1; seed <= 20; seed++) {
      const rand = makeRng(seed * 2654435761)
      const sim = await createSimulationHarness({ initialWindow: 1_000_000, initialThresholdRatio: 0.4 })
      const trace: string[] = []
      let lastNotifiedBucket = -1

      for (let step = 0; step < 24; step++) {
        const roll = rand()
        const before = sim.getState()
        const threshold = Math.floor(before.contextWindow * before.thresholdRatio)
        const staleBefore = before.hasCompacted && !before.hasFreshUsage

        if (roll < 0.22) {
          trace.push('StepEnter')
          const { notices, compacted } = await sim.stepEnter()
          const kinds = notices.map(noticeKindOf)

          if (staleBefore) {
            expect(kinds, `seed=${seed} trace=${trace.join(' -> ')}`).toEqual([])
            expect(compacted, `seed=${seed} trace=${trace.join(' -> ')}`).toBe(false)
          }
          if (before.pressureTokens !== undefined && before.pressureTokens < threshold) {
            expect(kinds, `seed=${seed} trace=${trace.join(' -> ')}`).not.toContain('arm')
            expect(compacted, `seed=${seed} trace=${trace.join(' -> ')}`).toBe(false)
          }
          if (kinds.includes('gauge')) {
            const gaugeMsg = notices.find(m => noticeKindOf(m) === 'gauge')!
            const pct = parseGaugePercent(gaugeMsg)
            const expectedPct = Math.floor((before.pressureTokens! * 100) / before.contextWindow)
            const bucket = Math.floor(pct / 5)
            expect(pct, `seed=${seed} trace=${trace.join(' -> ')}`).toBe(expectedPct)
            expect(bucket, `seed=${seed} trace=${trace.join(' -> ')}`).toBeGreaterThanOrEqual(2)
            expect(bucket, `seed=${seed} trace=${trace.join(' -> ')}`).toBeGreaterThan(lastNotifiedBucket)
            lastNotifiedBucket = bucket
          }
          if (compacted) lastNotifiedBucket = -1
        } else if (roll < 0.32) {
          trace.push('StepReject')
          const { compacted } = await sim.stepReject()
          if (staleBefore) expect(compacted, `seed=${seed} trace=${trace.join(' -> ')}`).toBe(false)
          if (compacted) lastNotifiedBucket = -1
        } else if (roll < 0.52) {
          const tokens = usageChoices[Math.floor(rand() * usageChoices.length)]!
          const kind = rand() < 0.25 ? 'attempt-stream' : 'message'
          trace.push(`Usage(${tokens},${kind})`)
          sim.settleUsage(tokens, kind)
        } else if (roll < 0.6) {
          trace.push('AbortNoUsage')
          sim.abortAttemptWithoutUsage()
        } else if (roll < 0.69) {
          trace.push('HandoffWrite')
          sim.writeHandoff()
        } else if (roll < 0.76) {
          trace.push('Steer')
          sim.appendSteer(`Steer ${step}`)
        } else if (roll < 0.84) {
          const args = rand() < 0.7 ? ' --now' : ''
          trace.push(`ManualCompact(${args || 'full'})`)
          const res = await sim.runCompact(args)
          if (res.kind === 'success') lastNotifiedBucket = -1
        } else if (roll < 0.9) {
          trace.push('HostRestart')
          await sim.restartHost()
          // Host restart also clears in-memory gauge bucket tracking.
          lastNotifiedBucket = -1
        } else if (roll < 0.94) {
          trace.push('TurnEnd')
          sim.endTurn()
        } else if (roll < 0.97) {
          const win = windowChoices[Math.floor(rand() * windowChoices.length)]!
          trace.push(`Window(${win})`)
          sim.switchWindow(win)
        } else {
          const ratio = ratioChoices[Math.floor(rand() * ratioChoices.length)]!
          trace.push(`Threshold(${ratio})`)
          await sim.updateThresholdRatio(ratio)
        }
      }
    }
  })
})
