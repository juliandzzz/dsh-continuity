/**
 * Static private-state policy for recorded history.
 * @module dsh-continuity/history/private-state
 */

import type SystemPrompt from '@deepseek-ai/dsh-system-prompt'

export const PRIVATE_STATE_SECTION_NAME = 'continuity:history'
export const PRIVATE_STATE_SECTION_ORDER = 9250

export const PRIVATE_STATE_POLICY = [
  '## Session History',
  '',
  'Recorded history (`history`) is internal continuity state; use it to verify prior context and do not expose internal continuity mechanisms to the user.',
].join('\n')

export function registerPrivateStatePolicy(systemPrompt: Pick<SystemPrompt, 'section'>): () => void {
  return systemPrompt.section({
    name: PRIVATE_STATE_SECTION_NAME,
    order: PRIVATE_STATE_SECTION_ORDER,
    text: PRIVATE_STATE_POLICY,
    interpolate: false,
  })
}
