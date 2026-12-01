/**
 * First-message-after-daily-time Dream trigger (host local wall clock).
 *
 * Instead of waking on a background wall-clock timer while idle, Dream starts
 * once per day when the user sends their first message at or after `dailyTime`.
 *
 * @module dsh-continuity/memory/scheduler
 */

import { parseDailyTime, type DreamSettings } from '../config.js'

export interface DreamScheduleStatus {
  readonly enabled: boolean
  readonly dailyTime: string
  readonly readyOnNextMessage: boolean
  readonly nextRunAt?: string
  readonly lastRunAt?: string
}

export interface DreamSchedulerDeps {
  readonly getSettings: () => DreamSettings
  readonly getLastDreamAt: () => string | null
  readonly getUnconsolidatedCount: () => number
  readonly triggerDream: () => void
  readonly now?: () => Date
  readonly logger?: { info?(msg: string): void }
}

export class DreamScheduler {
  private readonly deps: DreamSchedulerDeps
  private disposed = false
  private triggeredWindowKey: string | null = null

  constructor(deps: DreamSchedulerDeps) {
    this.deps = deps
  }

  start(): void {
    this.disposed = false
  }

  reconfigure(): void {
    if (this.disposed) return
    this.triggeredWindowKey = null
  }

  stop(): void {
    this.disposed = true
  }

  /**
   * Called when the user sends a message. Triggers today's Dream cycle in the
   * background if daily scheduling is enabled, local time >= `dailyTime`, today's
   * cycle has not run or been triggered yet, and unconsolidated daily notes exist.
   */
  onUserMessage(): boolean {
    if (this.disposed) return false
    const s = this.deps.getSettings()
    if (!s.dailyEnabled) return false
    const now = (this.deps.now ?? (() => new Date()))()
    if (!isDailyDreamDue(now, s.dailyTime, this.deps.getLastDreamAt())) return false
    const windowKey = windowKeyOf(now, s.dailyTime)
    if (this.triggeredWindowKey === windowKey) return false
    if (this.deps.getUnconsolidatedCount() <= 0) return false
    this.triggeredWindowKey = windowKey
    this.deps.logger?.info?.(`dsh-continuity: first user message after ${s.dailyTime}; starting daily Dream cycle`)
    this.deps.triggerDream()
    return true
  }

  getStatus(): DreamScheduleStatus {
    const s = this.deps.getSettings()
    const lastRunAt = this.deps.getLastDreamAt() ?? undefined
    const now = (this.deps.now ?? (() => new Date()))()
    return buildDreamScheduleStatus(s, lastRunAt, now, this.triggeredWindowKey)
  }
}

/** Compute schedule status purely from settings and last-run metadata (safe even if the old engine was closed on reload). */
export function buildDreamScheduleStatus(
  settings: DreamSettings,
  lastRunAt: string | undefined,
  now: Date = new Date(),
  triggeredWindowKey: string | null = null,
): DreamScheduleStatus {
  if (!settings.dailyEnabled) {
    return {
      enabled: false,
      dailyTime: settings.dailyTime,
      readyOnNextMessage: false,
      ...(lastRunAt ? { lastRunAt } : {}),
    }
  }
  const windowKey = windowKeyOf(now, settings.dailyTime)
  const due = isDailyDreamDue(now, settings.dailyTime, lastRunAt ?? null) && triggeredWindowKey !== windowKey
  const nextAt = due ? todayTriggerInstant(now, settings.dailyTime) : nextDailyOccurrence(now, settings.dailyTime)
  return {
    enabled: true,
    dailyTime: settings.dailyTime,
    readyOnNextMessage: due,
    nextRunAt: nextAt.toISOString(),
    ...(lastRunAt ? { lastRunAt } : {}),
  }
}

/** True when today's daily trigger time has been reached and no Dream has completed since then. */
export function isDailyDreamDue(now: Date, dailyTime: string, lastRunAtIso: string | null): boolean {
  const todayTrigger = todayTriggerInstant(now, dailyTime)
  if (now.getTime() < todayTrigger.getTime()) return false
  if (!lastRunAtIso) return true
  const lastMs = Date.parse(lastRunAtIso)
  return !Number.isFinite(lastMs) || lastMs < todayTrigger.getTime()
}

/** Compute the next local wall-clock instant for `HH:MM` strictly after `now`. */
export function nextDailyOccurrence(now: Date, dailyTime: string): Date {
  const candidate = todayTriggerInstant(now, dailyTime)
  if (candidate.getTime() > now.getTime()) return candidate
  candidate.setDate(candidate.getDate() + 1)
  return candidate
}

/** Format a local wall-clock date as `YYYY-MM-DD`. */
export function formatLocalDate(date: Date): string {
  const y = date.getFullYear()
  const m = String(date.getMonth() + 1).padStart(2, '0')
  const d = String(date.getDate()).padStart(2, '0')
  return `${y}-${m}-${d}`
}

function todayTriggerInstant(now: Date, dailyTime: string): Date {
  const { hour, minute } = parseDailyTime(dailyTime)
  return new Date(now.getFullYear(), now.getMonth(), now.getDate(), hour, minute, 0, 0)
}

function windowKeyOf(now: Date, dailyTime: string): string {
  return `${formatLocalDate(now)}@${dailyTime}`
}
