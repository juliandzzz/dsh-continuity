/**
 * Native DSH WebUI shell for dsh-continuity (Organize & Settings).
 * Built with React.createElement and styled exclusively with `--dsw-alias-*` tokens.
 */

import { createDreamModule } from './dream-tab.js'
import type { TranslateFn } from './locales.js'
import { createMaintenanceSection } from './maintenance-section.js'
import type { ContinuityRpcClient } from './rpc.js'
import { createSettingsTab } from './settings-tab.js'
import { CONTINUITY_STYLES } from './styles.js'
import type { ReactRuntimeLike, StatusPayloadDto } from './types.js'
import {
  createUiPrimitives,
  errorMessage,
  type BannerState,
  type BusyAction,
  type RunActionFn,
} from './ui-primitives.js'

export interface ContinuityPageProps {
  readonly rpc: ContinuityRpcClient
  readonly t: TranslateFn
}

export function createContinuityUi(React: ReactRuntimeLike) {
  const ui = createUiPrimitives(React)
  const { useDreamPolling, DreamTab } = createDreamModule(React, ui)
  const MaintenanceSection = createMaintenanceSection(React, ui)
  const SettingsTab = createSettingsTab(React, ui, MaintenanceSection)
  const ContinuityPanelIcon = createContinuityPanelIcon(React)

  function ContinuityPage(props: ContinuityPageProps) {
    const { rpc, t } = props
    const [tab, setTab] = React.useState<TabId>('dream')
    const [status, setStatus] = React.useState<StatusPayloadDto | null>(null)
    const [loading, setLoading] = React.useState<boolean>(true)
    const [banner, setBanner] = React.useState<BannerState | null>(null)
    const [busyAction, setBusyAction] = React.useState<BusyAction | null>(null)

    const refreshAll = React.useCallback(async () => {
      setLoading(true)
      try {
        setStatus(await rpc.getStatus())
      } catch (err) {
        setBanner({ kind: 'err', text: errorMessage(err) })
      } finally {
        setLoading(false)
      }
    }, [rpc])

    React.useEffect(() => {
      void refreshAll()
    }, [refreshAll])

    const runAction = React.useCallback<RunActionFn>(async (action, fn) => {
      setBusyAction(action)
      setBanner(null)
      try {
        await fn()
      } catch (err) {
        setBanner({ kind: 'err', text: errorMessage(err) })
      } finally {
        setBusyAction(null)
      }
    }, [])

    const isDreamRunning = status?.dreamStatus.running === true
    const { dreamStatusUnavailable, bumpObservationEpoch } = useDreamPolling({
      observe: status !== null && (tab === 'dream' || isDreamRunning),
      rpc,
      setStatus,
    })

    const body = status
      ? tab === 'dream'
        ? React.createElement(DreamTab, {
            status,
            rpc,
            t,
            busyAction,
            dreamStatusUnavailable,
            bumpObservationEpoch,
            runAction,
            setStatus,
            setBanner,
          })
        : React.createElement(SettingsTab, {
            status,
            rpc,
            t,
            busyAction,
            runAction,
            setStatus,
            setBanner,
            onRefreshAll: refreshAll,
          })
      : loading
        ? React.createElement('p', { role: 'status', className: 'ln-card-desc' }, t('loading'))
        : React.createElement(
            'button',
            { type: 'button', className: 'ln-btn', onClick: () => void refreshAll() },
            t('retry'),
          )

    return renderContinuityShell(React, {
      tab,
      isDreamRunning,
      banner,
      t,
      body,
      onSelectTab: setTab,
      onDismissBanner: () => setBanner(null),
    })
  }

  return { ContinuityPanelIcon, ContinuityPage, ModelRoutePicker: ui.ModelRoutePicker }
}

type TabId = 'dream' | 'settings'

function createContinuityPanelIcon(React: ReactRuntimeLike) {
  return function ContinuityPanelIcon(props: { readonly size?: number }) {
    const size = typeof props.size === 'number' ? props.size : 18
    return React.createElement(
      'svg',
      {
        width: size,
        height: size,
        viewBox: '0 0 24 24',
        fill: 'none',
        stroke: 'currentColor',
        strokeWidth: 1.8,
        strokeLinecap: 'round',
        strokeLinejoin: 'round',
        'aria-hidden': true,
      },
      React.createElement('rect', { x: 4, y: 3, width: 16, height: 18, rx: 3 }),
      React.createElement('circle', { cx: 9.5, cy: 9.5, r: 1.4, fill: 'currentColor', stroke: 'none' }),
      React.createElement('circle', { cx: 14.5, cy: 12, r: 1.4, fill: 'currentColor', stroke: 'none' }),
      React.createElement('circle', { cx: 10, cy: 15, r: 1.3, fill: 'currentColor', stroke: 'none' }),
      React.createElement('path', { d: 'M10.7 10.1L13.3 11.4M13.3 12.7L11.1 14.3' }),
    )
  }
}

function renderContinuityShell(
  React: ReactRuntimeLike,
  props: {
    readonly tab: TabId
    readonly isDreamRunning: boolean
    readonly banner: BannerState | null
    readonly t: TranslateFn
    readonly body: unknown
    readonly onSelectTab: (next: TabId) => void
    readonly onDismissBanner: () => void
  },
) {
  const { tab, isDreamRunning, banner, t, body, onSelectTab, onDismissBanner } = props
  const tabs: readonly { readonly id: TabId; readonly label: string }[] = [
    { id: 'dream', label: t('tabDream') },
    { id: 'settings', label: t('tabSettings') },
  ]

  return React.createElement(
    'div',
    { className: 'ln-root' },
    React.createElement('style', null, CONTINUITY_STYLES),
    React.createElement(
      'div',
      { className: 'ln-shell' },
      React.createElement(
        'header',
        { className: 'ln-header' },
        React.createElement('h1', { className: 'ln-title' }, t('title')),
        isDreamRunning && tab !== 'dream'
          ? React.createElement(
              'button',
              { type: 'button', className: 'ln-btn ln-btn-quiet', onClick: () => onSelectTab('dream') },
              t('dreamInBackground'),
            )
          : null,
      ),
      React.createElement(
        'nav',
        { className: 'ln-tabs', 'aria-label': t('title') },
        ...tabs.map(item =>
          React.createElement(
            'button',
            {
              key: item.id,
              type: 'button',
              'aria-current': tab === item.id ? 'page' : undefined,
              className: tab === item.id ? 'ln-tab ln-tab-active' : 'ln-tab',
              onClick: () => onSelectTab(item.id),
            },
            item.label,
          ),
        ),
      ),
      banner
        ? React.createElement(
            'div',
            {
              className: banner.kind === 'err' ? 'ln-banner ln-banner-err' : 'ln-banner ln-banner-ok',
            },
            React.createElement('span', { role: banner.kind === 'err' ? 'alert' : 'status' }, banner.text),
            React.createElement(
              'button',
              { type: 'button', className: 'ln-btn', onClick: onDismissBanner },
              t('dismiss'),
            ),
          )
        : null,
      body,
    ),
  )
}
