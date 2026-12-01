/** Database maintenance section: SQLite health metrics, index repair, embedding migration, and history reset. */

import type { TranslateFn } from './locales.js'
import type { ContinuityRpcClient } from './rpc.js'
import type { HealthReportDto, MigrationStatsDto, ReactRuntimeLike, RepairReportDto } from './types.js'
import type { BannerState, BusyAction, RunActionFn, UiPrimitives } from './ui-primitives.js'

export interface MaintenanceSectionProps {
  readonly health: HealthReportDto
  readonly rpc: ContinuityRpcClient
  readonly t: TranslateFn
  readonly busyAction: BusyAction | null
  readonly runAction: RunActionFn
  readonly onHealthUpdate: (health: HealthReportDto) => void
  readonly onRefreshAll: () => Promise<void>
  readonly setBanner: (next: BannerState | null) => void
}

export function createMaintenanceSection(React: ReactRuntimeLike, ui: UiPrimitives) {
  function MaintenanceSection(props: MaintenanceSectionProps) {
    const { health, rpc, t, busyAction, runAction, onHealthUpdate, onRefreshAll, setBanner } = props
    const [resetConfirmed, setResetConfirmed] = React.useState<boolean>(false)
    const [maintSummary, setMaintSummary] = React.useState<string | null>(null)

    async function handleRepairIndex() {
      await runAction('maint.repair', async () => {
        const res = await rpc.repairIndex()
        setMaintSummary(formatRepairSummary(res.repair, t))
        setBanner({ kind: 'ok', text: t('maintRepairDone') })
        await onRefreshAll()
      })
    }

    async function handleMigrateEmbeddings() {
      await runAction('maint.migrate', async () => {
        const res = await rpc.migrateEmbeddings(64)
        onHealthUpdate(res.health)
        setMaintSummary(formatMigrationSummary(res.stats, t))
        setBanner({ kind: 'ok', text: t('maintMigrateDone') })
      })
    }

    async function handleResetHistory() {
      if (!resetConfirmed) return
      await runAction('maint.reset', async () => {
        await rpc.resetHistoryTables()
        setResetConfirmed(false)
        setBanner({ kind: 'ok', text: t('maintResetDone') })
        await onRefreshAll()
      })
    }

    return React.createElement(
      'section',
      { className: 'ln-section' },
      React.createElement('h2', { className: 'ln-card-title' }, t('tabMaintenance')),
      renderMaintenanceMetrics(React, health, maintSummary, t),
      ...renderMaintenanceActions(React, ui, {
        health,
        t,
        busy: busyAction !== null,
        resetConfirmed,
        onResetConfirmedChange: setResetConfirmed,
        onRepair: () => void handleRepairIndex(),
        onMigrate: () => void handleMigrateEmbeddings(),
        onReset: () => void handleResetHistory(),
      }),
    )
  }

  return MaintenanceSection
}

export type MaintenanceSectionComponent = ReturnType<typeof createMaintenanceSection>

export function formatRepairSummary(repair: RepairReportDto, t: TranslateFn): string {
  return [
    `${t('maintStatOrphanCalls')}: ${repair.orphan_calls}`,
    `${t('maintStatDanglingResults')}: ${repair.dangling_result_seq}`,
    `${t('maintStatOrphanLocators')}: ${repair.orphan_locators}`,
  ].join(' · ')
}

export function formatMigrationSummary(stats: MigrationStatsDto, t: TranslateFn): string {
  return [
    `${t('maintStatTotalNotes')}: ${stats.totalNotes}`,
    `${t('maintStatNewlyEmbedded')}: ${stats.newlyEmbedded}`,
    `${t('maintStatBatches')}: ${stats.batchesSent}`,
    `${t('maintStatElapsed')}: ${stats.elapsedMs} ms`,
  ].join(' · ')
}

function renderMaintenanceMetrics(
  React: ReactRuntimeLike,
  health: HealthReportDto,
  maintSummary: string | null,
  t: TranslateFn,
) {
  const hist = health.history
  return React.createElement(
    'div',
    { className: 'ln-stack-tight' },
    React.createElement('h3', { className: 'ln-subheading' }, t('maintDbTitle')),
    React.createElement(
      'div',
      { className: 'ln-grid-2' },
      React.createElement(
        'div',
        null,
        React.createElement('div', { className: 'ln-label' }, t('maintPath')),
        React.createElement('div', { className: 'ln-mono' }, health.dbPath),
      ),
      React.createElement(
        'div',
        null,
        React.createElement('div', { className: 'ln-label' }, t('maintSize')),
        React.createElement('div', null, formatDbBytes(health.dbSizeBytes)),
      ),
      React.createElement(
        'div',
        null,
        React.createElement('div', { className: 'ln-label' }, t('maintHistoryItems')),
        React.createElement('div', null, String(hist.items)),
      ),
      React.createElement(
        'div',
        null,
        React.createElement('div', { className: 'ln-label' }, t('maintOrphans')),
        React.createElement(
          'div',
          null,
          `${hist.orphan_calls} / ${hist.dangling_result_seq} / ${hist.orphan_locators}`,
        ),
      ),
    ),
    maintSummary ? React.createElement('pre', { className: 'ln-pre' }, maintSummary) : null,
  )
}

function formatDbBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function renderMaintenanceActions(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  props: {
    readonly health: HealthReportDto
    readonly t: TranslateFn
    readonly busy: boolean
    readonly resetConfirmed: boolean
    readonly onResetConfirmedChange: (next: boolean) => void
    readonly onRepair: () => void
    readonly onMigrate: () => void
    readonly onReset: () => void
  },
) {
  const { health, t, busy, resetConfirmed, onResetConfirmedChange, onRepair, onMigrate, onReset } = props
  return [
    React.createElement(
      'div',
      { key: 'repair', className: 'ln-row-between ln-maint-row' },
      React.createElement(
        'div',
        { className: 'ln-stack-tight' },
        React.createElement('h3', { className: 'ln-subheading' }, t('maintRepairTitle')),
        React.createElement('p', { className: 'ln-card-desc' }, t('maintRepairDesc')),
      ),
      React.createElement(
        'button',
        { type: 'button', className: 'ln-btn', disabled: busy, onClick: onRepair },
        t('maintRepairBtn'),
      ),
    ),
    React.createElement(
      'div',
      { key: 'migrate', className: 'ln-row-between ln-maint-row' },
      React.createElement(
        'div',
        { className: 'ln-stack-tight' },
        React.createElement('h3', { className: 'ln-subheading' }, t('maintMigrateTitle')),
        React.createElement('p', { className: 'ln-card-desc' }, t('maintMigrateDesc')),
      ),
      React.createElement(
        'button',
        {
          type: 'button',
          className: 'ln-btn',
          disabled: busy || !health.denseConfigured,
          onClick: onMigrate,
        },
        t('maintMigrateBtn'),
      ),
    ),
    React.createElement(
      'div',
      { key: 'reset', className: 'ln-stack-tight ln-maint-row' },
      React.createElement('h3', { className: 'ln-subheading' }, t('maintResetTitle')),
      React.createElement('p', { className: 'ln-card-desc' }, t('maintResetDesc')),
      React.createElement(ui.Checkbox, {
        checked: resetConfirmed,
        label: t('maintResetConfirmLabel'),
        onChange: onResetConfirmedChange,
      }),
      React.createElement(
        'div',
        { className: 'ln-row' },
        React.createElement(
          'button',
          {
            type: 'button',
            className: 'ln-btn ln-btn-danger',
            disabled: !resetConfirmed || busy,
            onClick: onReset,
          },
          t('maintResetBtn'),
        ),
      ),
    ),
  ]
}
