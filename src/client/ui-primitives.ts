/** Shared browser UI primitives and form helpers for the dsh-continuity WebUI client. */

import type { TranslateFn } from './locales.js'
import type { ModelRouteDto, ProviderOptionDto, ReactRuntimeLike } from './types.js'

export interface ChangeEventLike {
  readonly target: { readonly value: string }
}

export interface CheckEventLike {
  readonly target: { readonly checked: boolean }
}

export interface FormEventLike {
  preventDefault(): void
}

export type BusyAction =
  | 'dream.run'
  | 'dream.cancel'
  | 'schedule.save'
  | 'settings.save'
  | 'voyage.set'
  | 'voyage.clear'
  | 'maint.repair'
  | 'maint.migrate'
  | 'maint.reset'

export interface BannerState {
  readonly kind: 'ok' | 'err'
  readonly text: string
}

export type RunActionFn = (action: BusyAction, fn: () => Promise<void>) => Promise<void>

export interface NumberFieldProps {
  readonly label: string
  readonly value: number
  readonly min: number
  readonly max: number
  readonly step?: number | 'any'
  readonly integer?: boolean
  readonly onChange: (next: number) => void
}

export interface ModelRoutePickerProps {
  readonly title: string
  readonly emptyLabel: string
  readonly providers: readonly ProviderOptionDto[]
  readonly value: ModelRouteDto
  readonly onChange: (next: ModelRouteDto) => void
  readonly t: TranslateFn
}

export function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

export function createUiPrimitives(React: ReactRuntimeLike) {
  return {
    Checkbox: createCheckbox(React),
    ErrorBox: createErrorBox(React),
    NumberField: createNumberField(React),
    ModelRoutePicker: createModelRoutePicker(React),
  }
}

export type UiPrimitives = ReturnType<typeof createUiPrimitives>

function createCheckbox(React: ReactRuntimeLike) {
  return function Checkbox(props: {
    readonly checked: boolean
    readonly label: string
    readonly onChange: (next: boolean) => void
  }) {
    return React.createElement(
      'label',
      { className: 'ln-checkbox' },
      React.createElement('input', {
        type: 'checkbox',
        checked: props.checked,
        onChange: (e: CheckEventLike) => props.onChange(e.target.checked),
      }),
      props.label,
    )
  }
}

function createErrorBox(React: ReactRuntimeLike) {
  return function ErrorBox(props: { readonly title: string; readonly errors: readonly string[] }) {
    if (props.errors.length === 0) return null
    return React.createElement(
      'div',
      { className: 'ln-error-box', role: 'alert' },
      React.createElement('div', { className: 'ln-error-title' }, `${props.title} (${props.errors.length})`),
      React.createElement('pre', { className: 'ln-pre' }, props.errors.join('\n')),
    )
  }
}

function createNumberField(React: ReactRuntimeLike) {
  return function NumberField(props: NumberFieldProps) {
    const [draft, setDraft] = React.useState<string | null>(null)

    function clamp(raw: number): number {
      const bounded = Math.min(props.max, Math.max(props.min, raw))
      return props.integer ? Math.round(bounded) : bounded
    }

    function handleChange(e: ChangeEventLike) {
      const nextText = e.target.value
      setDraft(nextText)
      const trimmed = nextText.trim()
      if (trimmed === '') return
      const parsed = Number(trimmed)
      if (!Number.isFinite(parsed)) return
      const clamped = clamp(parsed)
      if (clamped !== props.value) props.onChange(clamped)
    }

    function handleBlur() {
      if (draft === null) return
      const trimmed = draft.trim()
      const parsed = trimmed === '' ? Number.NaN : Number(trimmed)
      if (Number.isFinite(parsed)) {
        const clamped = clamp(parsed)
        if (clamped !== props.value) props.onChange(clamped)
      }
      setDraft(null)
    }

    return React.createElement(
      'label',
      { className: 'ln-field' },
      React.createElement('span', { className: 'ln-label' }, props.label),
      React.createElement('input', {
        className: 'ln-input',
        type: 'number',
        min: props.min,
        max: props.max,
        ...(props.step !== undefined ? { step: props.step } : {}),
        value: draft ?? String(props.value),
        onChange: handleChange,
        onBlur: handleBlur,
      }),
    )
  }
}

function createModelRoutePicker(React: ReactRuntimeLike) {
  return function ModelRoutePicker(props: ModelRoutePickerProps) {
    const selectedProvider = props.providers.find(p => p.id === (props.value.provider ?? ''))
    const models = selectedProvider?.models ?? []
    const selectedModel = models.find(m => m.id === (props.value.model ?? ''))
    const efforts = selectedModel?.reasoningEfforts ?? []
    const defaultEffortLabel = selectedModel?.defaultReasoningEffort
      ? `${props.t('effortDefault')} (${selectedModel.defaultReasoningEffort})`
      : props.t('effortDefault')

    return React.createElement(
      'fieldset',
      { className: 'ln-fieldset' },
      React.createElement('legend', { className: 'ln-label' }, props.title),
      React.createElement(
        'div',
        { className: 'ln-grid-3' },
        React.createElement(
          'label',
          { className: 'ln-field' },
          React.createElement('span', { className: 'ln-label' }, props.t('providerLabel')),
          React.createElement(
            'select',
            {
              className: 'ln-select',
              value: props.value.provider ?? '',
              onChange: (e: ChangeEventLike) => {
                const provider = e.target.value
                const matched = props.providers.find(item => item.id === provider)
                const firstModel = matched?.models[0]?.id ?? ''
                props.onChange(provider ? { provider, model: firstModel, reasoningEffort: '' } : {})
              },
            },
            React.createElement('option', { value: '' }, props.emptyLabel),
            ...props.providers.map(p => React.createElement('option', { key: p.id, value: p.id }, p.name || p.id)),
          ),
        ),
        React.createElement(
          'label',
          { className: 'ln-field' },
          React.createElement('span', { className: 'ln-label' }, props.t('modelLabel')),
          React.createElement(
            'select',
            {
              className: 'ln-select',
              disabled: !props.value.provider,
              value: props.value.model ?? '',
              onChange: (e: ChangeEventLike) => {
                props.onChange({ ...props.value, model: e.target.value, reasoningEffort: '' })
              },
            },
            React.createElement('option', { value: '' }, props.emptyLabel),
            ...models.map(m => React.createElement('option', { key: m.id, value: m.id }, m.name || m.id)),
          ),
        ),
        React.createElement(
          'label',
          { className: 'ln-field' },
          React.createElement('span', { className: 'ln-label' }, props.t('effortLabel')),
          React.createElement(
            'select',
            {
              className: 'ln-select',
              disabled: efforts.length === 0,
              value: props.value.reasoningEffort ?? '',
              onChange: (e: ChangeEventLike) => {
                props.onChange({ ...props.value, reasoningEffort: e.target.value })
              },
            },
            React.createElement('option', { value: '' }, defaultEffortLabel),
            ...efforts.map(ef => React.createElement('option', { key: ef, value: ef }, ef)),
          ),
        ),
      ),
    )
  }
}
