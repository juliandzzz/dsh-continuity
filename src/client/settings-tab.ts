/** Settings tab: grouped memory preferences, model route, Voyage credentials, and maintenance. */

import type { TranslateFn } from './locales.js'
import type { MaintenanceSectionComponent } from './maintenance-section.js'
import type { ContinuityRpcClient } from './rpc.js'
import type {
  ConfigDto,
  ConfigPatchDto,
  MemoryLanguage,
  ModelRouteDto,
  ProviderOptionDto,
  ReactRuntimeLike,
  StatusPayloadDto,
  VoyageCredentialDto,
} from './types.js'
import {
  errorMessage,
  type BannerState,
  type BusyAction,
  type ChangeEventLike,
  type FormEventLike,
  type RunActionFn,
  type UiPrimitives,
} from './ui-primitives.js'

export interface SettingsTabProps {
  readonly status: StatusPayloadDto
  readonly rpc: ContinuityRpcClient
  readonly t: TranslateFn
  readonly busyAction: BusyAction | null
  readonly runAction: RunActionFn
  readonly setStatus: (updater: (prev: StatusPayloadDto | null) => StatusPayloadDto | null) => void
  readonly setBanner: (next: BannerState | null) => void
  readonly onRefreshAll: () => Promise<void>
}

export function createSettingsTab(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  MaintenanceSection: MaintenanceSectionComponent,
) {
  function SettingsTab(props: SettingsTabProps) {
    const { status, rpc, t, busyAction, runAction, setStatus, setBanner, onRefreshAll } = props
    const [form, setForm] = React.useState<SettingsFormState>(() => settingsFormFromConfig(status.config))
    const [providers, setProviders] = React.useState<readonly ProviderOptionDto[]>([])
    const [voyageKeyInput, setVoyageKeyInput] = React.useState<string>('')

    React.useEffect(() => {
      let current = true
      void rpc
        .listModels()
        .then(models => {
          if (current) setProviders(models)
        })
        .catch((err: unknown) => {
          if (current) setBanner({ kind: 'err', text: errorMessage(err) })
        })
      return () => {
        current = false
      }
    }, [rpc, setBanner])

    function patchForm(partial: Partial<SettingsFormState>) {
      setForm(prev => ({ ...prev, ...partial }))
    }

    async function handleSaveSettings() {
      await runAction('settings.save', async () => {
        const res = await rpc.updateConfig(buildSettingsConfigPatch(form))
        setStatus(prev => (prev ? { ...prev, config: res.config, scheduleStatus: res.scheduleStatus } : prev))
        setForm(settingsFormFromConfig(res.config))
        setBanner({ kind: 'ok', text: t('settingsSaved') })
      })
    }

    async function handleSaveVoyageKey() {
      const trimmed = voyageKeyInput.trim()
      if (!trimmed) return
      await runAction('voyage.set', async () => {
        const res = await rpc.setVoyageKey(trimmed)
        setVoyageKeyInput('')
        setStatus(prev => (prev ? { ...prev, voyage: res.voyage, health: res.health } : prev))
        setBanner({ kind: 'ok', text: t('voyageSaved') })
      })
    }

    async function handleClearVoyageKey() {
      await runAction('voyage.clear', async () => {
        const res = await rpc.clearVoyageKey()
        setStatus(prev => (prev ? { ...prev, voyage: res.voyage, health: res.health } : prev))
        setBanner({ kind: 'ok', text: t('voyageCleared') })
      })
    }

    const busy = busyAction !== null

    return React.createElement(
      'section',
      { className: 'ln-stack' },
      renderSettingsForm(React, ui, {
        form,
        providers,
        t,
        busy,
        saving: busyAction === 'settings.save',
        onPatch: patchForm,
        onSubmit: () => void handleSaveSettings(),
      }),
      renderVoyageForm(React, {
        voyage: status.voyage,
        voyageKeyInput,
        t,
        busy,
        onKeyInputChange: setVoyageKeyInput,
        onSave: () => void handleSaveVoyageKey(),
        onClear: () => void handleClearVoyageKey(),
      }),
      React.createElement(MaintenanceSection, {
        health: status.health,
        rpc,
        t,
        busyAction,
        runAction,
        onHealthUpdate: health => setStatus(prev => (prev ? { ...prev, health } : prev)),
        onRefreshAll,
        setBanner,
      }),
    )
  }

  return SettingsTab
}

export function parseMemoryLanguage(raw: string): MemoryLanguage | null {
  if (raw === 'en' || raw === 'zh' || raw === 'none') return raw
  return null
}

interface SettingsFormState {
  readonly dreamModel: ModelRouteDto
  readonly extractModel: ModelRouteDto
  readonly autoMemory: boolean
  readonly language: MemoryLanguage
  readonly searchLimit: number
  readonly rerank: boolean
  readonly denseMinSim: number
  readonly concurrency: number
  readonly rpm: number
}

function settingsFormFromConfig(config: ConfigDto): SettingsFormState {
  return {
    dreamModel: config.dreamModel,
    extractModel: config.extractModel,
    autoMemory: config.memoryAutoMemoryEnabled,
    language: config.memoryLanguage,
    searchLimit: config.memorySearchLimit,
    rerank: config.retrieval.rerank,
    denseMinSim: config.retrieval.denseMinSimilarity,
    concurrency: config.dream.domainConcurrency,
    rpm: config.dream.requestsPerMinute,
  }
}

function buildSettingsConfigPatch(form: SettingsFormState): ConfigPatchDto {
  return {
    memory: {
      autoMemoryEnabled: form.autoMemory,
      language: form.language,
      searchLimit: form.searchLimit,
      dreamModel: {
        provider: form.dreamModel.provider ?? '',
        model: form.dreamModel.model ?? '',
        reasoningEffort: form.dreamModel.reasoningEffort ?? '',
      },
      extractModel: {
        provider: form.extractModel.provider ?? '',
        model: form.extractModel.model ?? '',
        reasoningEffort: form.extractModel.reasoningEffort ?? '',
      },
    },
    retrieval: { rerank: form.rerank, denseMinSimilarity: form.denseMinSim },
    dream: { domainConcurrency: form.concurrency, requestsPerMinute: form.rpm },
  }
}

function renderSettingsForm(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  props: {
    readonly form: SettingsFormState
    readonly providers: readonly ProviderOptionDto[]
    readonly t: TranslateFn
    readonly busy: boolean
    readonly saving: boolean
    readonly onPatch: (partial: Partial<SettingsFormState>) => void
    readonly onSubmit: () => void
  },
) {
  const { form, providers, t, busy, saving, onPatch, onSubmit } = props

  return React.createElement(
    'form',
    {
      className: 'ln-stack',
      onSubmit: (e: FormEventLike) => {
        e.preventDefault()
        if (!busy) onSubmit()
      },
    },
    React.createElement(
      'section',
      { className: 'ln-section' },
      React.createElement('h2', { className: 'ln-card-title' }, t('settingsBehaviorTitle')),
      React.createElement(ui.Checkbox, {
        checked: form.autoMemory,
        label: t('autoMemoryLabel'),
        onChange: autoMemory => onPatch({ autoMemory }),
      }),
      React.createElement(
        'label',
        { className: 'ln-field ln-compact-field' },
        React.createElement('span', { className: 'ln-label' }, t('languageLabel')),
        React.createElement(
          'select',
          {
            className: 'ln-select',
            value: form.language,
            onChange: (e: ChangeEventLike) => {
              const next = parseMemoryLanguage(e.target.value)
              if (next !== null) onPatch({ language: next })
            },
          },
          React.createElement('option', { value: 'en' }, 'English (en)'),
          React.createElement('option', { value: 'zh' }, '简体中文 (zh)'),
          React.createElement('option', { value: 'none' }, t('languageUnspecified')),
        ),
      ),
    ),
    React.createElement(
      'section',
      { className: 'ln-section' },
      React.createElement('h2', { className: 'ln-card-title' }, t('settingsModelsTitle')),
      React.createElement(ui.ModelRoutePicker, {
        title: t('settingsDreamModel'),
        emptyLabel: t('routeAutoSelect'),
        providers,
        value: form.dreamModel,
        onChange: dreamModel => onPatch({ dreamModel }),
        t,
      }),
      React.createElement(ui.ModelRoutePicker, {
        title: t('settingsExtractModel'),
        emptyLabel: t('routeSkipGemini'),
        providers,
        value: form.extractModel,
        onChange: extractModel => onPatch({ extractModel }),
        t,
      }),
    ),
    renderSettingsTuningSection(React, ui, form, t, onPatch),
    React.createElement(
      'div',
      null,
      React.createElement(
        'button',
        { type: 'submit', className: 'ln-btn ln-btn-primary', disabled: busy },
        t(saving ? 'saving' : 'saveSettings'),
      ),
    ),
  )
}

function renderSettingsTuningSection(
  React: ReactRuntimeLike,
  ui: UiPrimitives,
  form: SettingsFormState,
  t: TranslateFn,
  onPatch: (partial: Partial<SettingsFormState>) => void,
) {
  return React.createElement(
    'section',
    { className: 'ln-section' },
    React.createElement('h2', { className: 'ln-card-title' }, t('settingsTuning')),
    React.createElement(ui.Checkbox, {
      checked: form.rerank,
      label: t('rerankLabel'),
      onChange: rerank => onPatch({ rerank }),
    }),
    React.createElement(
      'div',
      { className: 'ln-grid-3' },
      React.createElement(ui.NumberField, {
        label: t('searchLimitLabel'),
        value: form.searchLimit,
        min: 1,
        max: 50,
        integer: true,
        onChange: searchLimit => onPatch({ searchLimit }),
      }),
      React.createElement(ui.NumberField, {
        label: t('denseMinSimLabel'),
        value: form.denseMinSim,
        min: 0,
        max: 1,
        step: 'any',
        onChange: denseMinSim => onPatch({ denseMinSim }),
      }),
      React.createElement(ui.NumberField, {
        label: t('concurrencyLabel'),
        value: form.concurrency,
        min: 1,
        max: 32,
        integer: true,
        onChange: concurrency => onPatch({ concurrency }),
      }),
      React.createElement(ui.NumberField, {
        label: t('rpmLabel'),
        value: form.rpm,
        min: 1,
        max: 600,
        integer: true,
        onChange: rpm => onPatch({ rpm }),
      }),
    ),
  )
}

function renderVoyageForm(
  React: ReactRuntimeLike,
  props: {
    readonly voyage: VoyageCredentialDto
    readonly voyageKeyInput: string
    readonly t: TranslateFn
    readonly busy: boolean
    readonly onKeyInputChange: (next: string) => void
    readonly onSave: () => void
    readonly onClear: () => void
  },
) {
  const { voyage, voyageKeyInput, t, busy, onKeyInputChange, onSave, onClear } = props

  return React.createElement(
    'form',
    {
      className: 'ln-section',
      onSubmit: (e: FormEventLike) => {
        e.preventDefault()
        if (!busy) onSave()
      },
    },
    React.createElement('h2', { className: 'ln-card-title' }, t('voyageTitle')),
    React.createElement(
      'p',
      { className: 'ln-card-desc' },
      voyage.configured ? t('voyageConfigured') : t('voyageMissing'),
    ),
    React.createElement(
      'label',
      { className: 'ln-field ln-compact-field' },
      React.createElement('span', { className: 'ln-label' }, t('voyageKeyLabel')),
      React.createElement('input', {
        className: 'ln-input',
        type: 'password',
        required: true,
        autoComplete: 'off',
        value: voyageKeyInput,
        onChange: (e: ChangeEventLike) => onKeyInputChange(e.target.value),
      }),
    ),
    React.createElement(
      'div',
      { className: 'ln-row' },
      React.createElement(
        'button',
        { type: 'submit', className: 'ln-btn', disabled: !voyageKeyInput.trim() || busy },
        t('voyageSave'),
      ),
      voyage.configured && voyage.writable
        ? React.createElement(
            'button',
            {
              type: 'button',
              className: 'ln-btn ln-btn-danger',
              disabled: busy,
              onClick: onClear,
            },
            t('voyageClear'),
          )
        : null,
    ),
  )
}
