/**
 * Browser entry for the dsh-continuity WebUI Client plugin.
 * Registers the sidebar entry (`sidebar.panellist`) and main workspace page (`main`).
 */

import { CLIENT_LOCALES, CONTINUITY_LOCALE_NS, type TranslateFn } from './locales.js'
import { createContinuityUi } from './panels.js'
import { createContinuityRpcClient } from './rpc.js'
import type { ClientContextLike, ReactRuntimeLike } from './types.js'

export const CONTINUITY_PANEL_ID = 'continuity'

export function createContinuityClientPlugin(React: ReactRuntimeLike) {
  const { ContinuityPanelIcon, ContinuityPage } = createContinuityUi(React)

  return {
    inject: ['slots', 'locale', 'connection'],
    apply(ctx: ClientContextLike): void {
      const fallbackDict = CLIENT_LOCALES.en
      let t: TranslateFn = key => fallbackDict[key]
      if (ctx.locale) {
        const locale = ctx.locale
        ctx.effect(() => locale.register(CONTINUITY_LOCALE_NS, CLIENT_LOCALES), 'dsh-continuity: locales')
        const bound = locale.bind(CONTINUITY_LOCALE_NS)
        t = key => bound(key)
      }

      const rpc = createContinuityRpcClient(() => ctx.connection?.rpc)

      ctx.slots.inject('main', () =>
        ctx.slots.register(
          {
            name: 'main',
            key: CONTINUITY_PANEL_ID,
            locale: CONTINUITY_LOCALE_NS,
            inject: () => ({ rpc, t }),
          },
          ContinuityPage,
        ),
      )

      ctx.slots.inject('sidebar.panellist', () =>
        ctx.slots.register(
          {
            name: 'sidebar.panellist',
            id: CONTINUITY_PANEL_ID,
            order: 40,
            label: () => t('panel'),
            locale: CONTINUITY_LOCALE_NS,
          },
          ContinuityPanelIcon,
        ),
      )
    },
  }
}
