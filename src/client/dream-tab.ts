/** Organize (Dream) tab: status polling, manual/advanced runs, daily schedule, and last report. */

import type { ContinuityLocaleKey, TranslateFn } from './locales.js'
import type { ContinuityRpcClient } from './rpc.js'
import type {
  DreamPhase,
  DreamReportDto,
  DreamRunParamsDto,
  DreamStatusDto,
  ReactRuntimeLike,
  ScheduleStatusDto,
  StatusPayloadDto,
} from './types.js'
import type {
  BannerState,
  BusyAction,
  ChangeEventLike,
  FormEventLike,
  RunActionFn,
  UiPrimitives,
} from './ui-primitives.js'

export interface DreamTabProps {
  readonly status: StatusPayloadDto
  readonly rpc: ContinuityRpcClient
  readonly t: TranslateFn
  readonly busyAction: BusyAction | null
  readonly dreamStatusUnavailable: boolean
  readonly bumpObservationEpoch: () => void
  readonly runAction: RunActionFn
  readonly setStatus: (updater: (prev: StatusPayloadDto | null) => StatusPayloadDto | null) => void
  readonly setBanner: (next: BannerState | null) => void
}

export function createDreamModule(React: ReactRuntimeLike, ui: UiPrimitives) {
  return {
    useDreamPolling: createDreamPollingHook(React),
    DreamTab: createDreamTab(React, ui),
  }
}

export function resolveDreamRunStateKey(input: {
  readonly dreamStatusUnavailable: boolean
  readonly starting: boolean
  readonly stopping: boolean
  readonly dream: DreamStatusDto | undefined
}): ContinuityLocaleKey {
  if (input.dreamStatusUnavailable) return 'dreamStatusUnavailable'
  if (input.starting) return 'dreamStarting'
  if (input.stopping) return 'dreamStopping'
  if (input.dream?.running) return 'stateRunning'
  if (input.dream?.lastError) return 'dreamFailed'
  if (input.dream?.lastReport?.cancelled) return 'reportCancelled'
  if (input.dream?.lastReport && input.dream.lastReport.errors.length > 0) return 'dreamFinishedWithErrors'
  if (input.dream?.lastReport) return 'dreamFinished'
  return 'stateIdle'
}

function createDreamPollingHook(React: ReactRuntimeLike) {
  return function useDreamPolling(options: {
    readonly observe: boolean
    readonly rpc: ContinuityRpcClient
    readonly setStatus: (updater: (prev: StatusPayloadDto | null) => StatusPayloadDto | null) => void
  }) {
    const { observe, rpc, setStatus } = options
    const [dreamStatusUnavailable, setDreamStatusUnavailable] = React.useState(false)
    const observationEpoch = React.useRef(0)

    React.useEffect(() => {
      if (!observe) return
      let observing = true
      let timer: ReturnType<typeof setTimeout> | undefined
      async function poll() {
        const epoch = observationEpoch.current
        try {
          const res = await rpc.getDreamStatus()
          if (!observing) return
          if (epoch === observationEpoch.current) {
            setDreamStatusUnavailable(false)
            setStatus(prev => (prev ? { ...prev, ...res } : prev))
          }
        } catch {
          if (!observing) return
          setDreamStatusUnavailable(true)
        }
        timer = setTimeout(() => void poll(), 1500)
      }
      void poll()
      return () => {
        observing = false
        clearTimeout(timer)
      }
    }, [observe, rpc, setStatus])

    const bumpObservationEpoch = React.useCallback(() => {
      observationEpoch.current++
      setDreamStatusUnavailable(false)
    }, [])

    return { dreamStatusUnavailable, bumpObservationEpoch }
  }
}

function createDreamTab(React: ReactRuntimeLike, ui: UiPrimitives) {
  return function DreamTab(props: DreamTabProps) {
    const { status, rpc, t, busyAction, dreamStatusUnavailable, bumpObservationEpoch, runAction } = props
    const { setStatus, setBanner } = props
    const dream = status.dreamStatus
    const report = dream.lastReport

    const [stoppingRunId, setStoppingRunId] = React.useState<string | undefined>(undefined)
    const [dailyEnabled, setDailyEnabled] = React.useState<boolean>(() => status.config.dream.dailyEnabled)
    const [dailyTime, setDailyTime] = React.useState<string>(() => status.config.dream.dailyTime)
    const [batchSize, setBatchSize] = React.useState<number>(() => status.config.dream.defaultBatchSize)
    const [maxUnits, setMaxUnits] = React.useState<number>(() => status.config.dream.maxUnits)
    const [forceAll, setForceAll] = React.useState<boolean>(false)
    const [hint, setHint] = React.useState<string>('')

    React.useEffect(() => {
      if (!dream.running && stoppingRunId !== undefined) setStoppingRunId(undefined)
    }, [dream.running, stoppingRunId])

    async function handleRunDream(params: DreamRunParamsDto = {}) {
      await runAction('dream.run', async () => {
        const { runId } = await rpc.runDream(params)
        bumpObservationEpoch()
        setStatus(prev =>
          prev ? { ...prev, dreamStatus: optimisticRunningDreamStatus(prev.dreamStatus, runId) } : prev,
        )
        setBanner({ kind: 'ok', text: t('dreamStarted') })
      })
    }

    async function handleCancelDream() {
      await runAction('dream.cancel', async () => {
        const { cancelled } = await rpc.cancelDream()
        if (cancelled) setStoppingRunId(dream.runId)
        setBanner({ kind: 'ok', text: t(cancelled ? 'dreamCancelled' : 'dreamCannotStop') })
      })
    }

    async function handleSaveSchedule() {
      await runAction('schedule.save', async () => {
        const res = await rpc.updateConfig({ dream: { dailyEnabled, dailyTime } })
        setStatus(prev => (prev ? { ...prev, config: res.config, scheduleStatus: res.scheduleStatus } : prev))
        setDailyEnabled(res.config.dream.dailyEnabled)
        setDailyTime(res.config.dream.dailyTime)
        setBanner({ kind: 'ok', text: t('scheduleSaved') })
      })
    }

    const busy = busyAction !== null
    const stopping = dream.running && stoppingRunId !== undefined && dream.runId === stoppingRunId

    return React.createElement(
      'section',
      { className: 'ln-stack' },
      renderDreamStatusCard(React, ui, {
        dream,
        t,
        busy,
        stopping,
        starting: busyAction === 'dream.run',
        dreamStatusUnavailable,
        onRun: () => void handleRunDream(),
        onCancel: () => void handleCancelDream(),
      }),
      renderDreamScheduleForm(React, ui, {
        schedule: status.scheduleStatus,
        t,
        busy,
        saving: busyAction === 'schedule.save',
        dailyEnabled,
        dailyTime,
        onDailyEnabledChange: setDailyEnabled,
        onDailyTimeChange: setDailyTime,
        onSubmit: () => void handleSaveSchedule(),
      }),
      renderDreamAdvancedForm(React, ui, {
        t,
        disabled: busy || dream.running,
        batchSize,
        maxUnits,
        forceAll,
        hint,
        onBatchSizeChange: setBatchSize,
        onMaxUnitsChange: setMaxUnits,
        onForceAllChange: setForceAll,
        onHintChange: setHint,
        onSubmit: () => {
          const trimmedHint = hint.trim()
          void handleRunDream({ batchSize, maxUnits, forceAll, ...(trimmedHint ? { hint: trimmedHint } : {}) })
        },
      }),
      report ? renderDreamLastReport(React, report, t) : null,
    )
  }
}

function optimisticRunningDreamStatus(prev: DreamStatusDto, runId: string): DreamStatusDto {
  return {
    running: true,
    runId,
    phase: 'selecting',
    completedPackages: 0,
    totalPackages: 0,
    ...(prev.lastReport ? { lastReport: prev.lastReport } : {}),
  }
}

function renderDreamStatusCard(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  props: {
    readonly dream: DreamStatusDto
    readonly t: TranslateFn
    readonly busy: boolean
    readonly stopping: boolean
    readonly starting: boolean
    readonly dreamStatusUnavailable: boolean
    readonly onRun: () => void
    readonly onCancel: () => void
  },
) {
  const { dream, t, busy, stopping, starting, dreamStatusUnavailable, onRun, onCancel } = props
  const report = dream.lastReport
  const runErrors = Array.from(
    new Set([...(dream.lastError ? [dream.lastError] : []), ...(report?.errors ?? [])].filter(Boolean)),
  )
  const runState = resolveDreamRunStateKey({ dreamStatusUnavailable, starting, stopping, dream })

  return React.createElement(
    'section',
    { className: 'ln-card' },
    React.createElement('h2', { className: 'ln-card-title' }, t('dreamRunTitle')),
    React.createElement('p', { className: 'ln-card-desc' }, t('dreamRunDesc')),
    React.createElement(
      'div',
      { className: 'ln-row-between' },
      React.createElement(
        'div',
        { className: 'ln-stack-tight', role: 'status' },
        React.createElement('span', { className: 'ln-status' }, t(runState)),
        dream.running && !dreamStatusUnavailable
          ? React.createElement(
              'span',
              { className: 'ln-card-desc' },
              dream.totalPackages > 0
                ? `${t(phaseLocaleKey(dream.phase))} · ${dream.completedPackages}/${dream.totalPackages}`
                : t(phaseLocaleKey(dream.phase)),
            )
          : report
            ? React.createElement(
                'span',
                { className: 'ln-card-desc' },
                `${t('dreamLastRun')}: ${formatDreamTime(report.finishedAt)}`,
              )
            : null,
      ),
      dream.running
        ? React.createElement(
            'button',
            {
              type: 'button',
              className: 'ln-btn',
              disabled: busy || stopping || dream.phase === 'committing',
              onClick: onCancel,
            },
            t('dreamCancel'),
          )
        : React.createElement(
            'button',
            {
              type: 'button',
              className: 'ln-btn ln-btn-primary',
              disabled: busy,
              onClick: onRun,
            },
            t('dreamRunNow'),
          ),
    ),
    !dream.running ? React.createElement(ui.ErrorBox, { title: t('reportErrors'), errors: runErrors }) : null,
  )
}

function phaseLocaleKey(phase: DreamPhase): ContinuityLocaleKey {
  return `phase.${phase}`
}

function formatDreamTime(iso?: string): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString()
}

function renderDreamScheduleForm(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  props: {
    readonly schedule: ScheduleStatusDto
    readonly t: TranslateFn
    readonly busy: boolean
    readonly saving: boolean
    readonly dailyEnabled: boolean
    readonly dailyTime: string
    readonly onDailyEnabledChange: (next: boolean) => void
    readonly onDailyTimeChange: (next: string) => void
    readonly onSubmit: () => void
  },
) {
  const { schedule, t, busy, saving, dailyEnabled, dailyTime, onDailyEnabledChange, onDailyTimeChange, onSubmit } =
    props

  return React.createElement(
    'form',
    {
      className: 'ln-section',
      onSubmit: (e: FormEventLike) => {
        e.preventDefault()
        if (!busy) onSubmit()
      },
    },
    React.createElement('h2', { className: 'ln-card-title' }, t('dreamScheduleTitle')),
    React.createElement(
      'p',
      { className: 'ln-card-desc' },
      !schedule.enabled
        ? t('scheduleDisabled')
        : schedule.readyOnNextMessage
          ? t('scheduleReadyNextMessage')
          : `${t('scheduleNextAfter')}: ${formatDreamTime(schedule.nextRunAt)}`,
    ),
    React.createElement(ui.Checkbox, {
      checked: dailyEnabled,
      label: t('dreamDailyEnable'),
      onChange: onDailyEnabledChange,
    }),
    React.createElement(
      'label',
      { className: 'ln-field ln-time' },
      React.createElement('span', { className: 'ln-label' }, t('dreamDailyTime')),
      React.createElement('input', {
        className: 'ln-input',
        type: 'time',
        value: dailyTime,
        required: dailyEnabled,
        disabled: !dailyEnabled,
        onChange: (e: ChangeEventLike) => onDailyTimeChange(e.target.value),
      }),
    ),
    React.createElement('p', { className: 'ln-card-desc' }, t('dreamDailyHint')),
    React.createElement(
      'div',
      null,
      React.createElement(
        'button',
        { type: 'submit', className: 'ln-btn', disabled: busy },
        t(saving ? 'saving' : 'saveSchedule'),
      ),
    ),
  )
}

function renderDreamAdvancedForm(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  props: {
    readonly t: TranslateFn
    readonly disabled: boolean
    readonly batchSize: number
    readonly maxUnits: number
    readonly forceAll: boolean
    readonly hint: string
    readonly onBatchSizeChange: (next: number) => void
    readonly onMaxUnitsChange: (next: number) => void
    readonly onForceAllChange: (next: boolean) => void
    readonly onHintChange: (next: string) => void
    readonly onSubmit: () => void
  },
) {
  const {
    t,
    disabled,
    batchSize,
    maxUnits,
    forceAll,
    hint,
    onBatchSizeChange,
    onMaxUnitsChange,
    onForceAllChange,
    onHintChange,
    onSubmit,
  } = props

  return React.createElement(
    'form',
    {
      className: 'ln-section',
      onSubmit: (e: FormEventLike) => {
        e.preventDefault()
        if (!disabled) onSubmit()
      },
    },
    React.createElement('h2', { className: 'ln-card-title' }, t('dreamAdvanced')),
    React.createElement(
      'div',
      { className: 'ln-grid-3' },
      React.createElement(ui.NumberField, {
        label: t('dreamBatchSize'),
        value: batchSize,
        min: 1,
        max: 200,
        integer: true,
        onChange: onBatchSizeChange,
      }),
      React.createElement(ui.NumberField, {
        label: t('dreamMaxUnits'),
        value: maxUnits,
        min: 1,
        max: 20,
        integer: true,
        onChange: onMaxUnitsChange,
      }),
      React.createElement(
        'label',
        { className: 'ln-field' },
        React.createElement('span', { className: 'ln-label' }, t('dreamHint')),
        React.createElement('input', {
          className: 'ln-input',
          type: 'text',
          placeholder: t('dreamHintPlaceholder'),
          value: hint,
          onChange: (e: ChangeEventLike) => onHintChange(e.target.value),
        }),
      ),
    ),
    React.createElement(ui.Checkbox, { checked: forceAll, label: t('dreamForceAll'), onChange: onForceAllChange }),
    React.createElement(
      'div',
      null,
      React.createElement('button', { type: 'submit', className: 'ln-btn', disabled }, t('dreamRunCustom')),
    ),
  )
}

function renderDreamLastReport(React: ReactRuntimeLike, report: DreamReportDto, t: TranslateFn) {
  return React.createElement(
    'section',
    { className: 'ln-section' },
    React.createElement('h2', { className: 'ln-card-title' }, t('lastReportTitle')),
    React.createElement(
      'div',
      { className: 'ln-stack' },
      React.createElement(
        'div',
        { className: 'ln-grid-3' },
        React.createElement(
          'div',
          null,
          React.createElement('div', { className: 'ln-label' }, t('reportModel')),
          React.createElement('div', { className: 'ln-mono' }, report.model),
        ),
        React.createElement(
          'div',
          null,
          React.createElement('div', { className: 'ln-label' }, t('reportScanned')),
          React.createElement('div', null, String(report.scannedDailyCount)),
        ),
        React.createElement(
          'div',
          null,
          React.createElement('div', { className: 'ln-label' }, t('reportPackages')),
          React.createElement('div', null, String(report.packagesProcessed)),
        ),
        React.createElement(
          'div',
          null,
          React.createElement('div', { className: 'ln-label' }, t('reportUnits')),
          React.createElement('div', null, String(report.unitsExtracted)),
        ),
        React.createElement(
          'div',
          null,
          React.createElement('div', { className: 'ln-label' }, t('reportActions')),
          React.createElement('div', null, `${report.actionsExecuted} / ${report.actionsFailed}`),
        ),
        report.cancelled
          ? React.createElement('span', { className: 'ln-badge ln-badge-warn' }, t('reportCancelled'))
          : null,
      ),
      report.writtenNoteIds.length > 0
        ? React.createElement(
            'div',
            { className: 'ln-stack-tight' },
            React.createElement('span', { className: 'ln-label' }, t('reportWritten')),
            React.createElement(
              'div',
              { className: 'ln-chips' },
              ...report.writtenNoteIds.map(id => React.createElement('span', { key: id, className: 'ln-chip' }, id)),
            ),
          )
        : null,
    ),
  )
}
