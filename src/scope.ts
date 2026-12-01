/**
 * Storage identity validation.
 * @module dsh-continuity/scope
 */

import { createHash } from 'node:crypto'

export function sessionScopeOf(target: unknown): string {
  if (typeof target === 'string') return sanitizeId(target)
  if (typeof target !== 'object' || target === null) return sanitizeId(undefined)
  const { id, session } = target as ScopeTarget
  return sanitizeId(id ?? session?.id)
}

export function scopeOfSessionId(id: unknown): string {
  return sanitizeId(id)
}

/** A session, its id, or a wrapper such as an event payload carrying neither directly. */
interface ScopeTarget {
  readonly id?: unknown
  readonly session?: { readonly id?: unknown }
}

const KEY_PATTERN = /^[A-Za-z0-9._-]{1,64}$/

function sanitizeId(id: unknown): string {
  if (id === undefined) return 'shared'
  // Session ids are strings at runtime; `unknown` only tolerates untyped JS callers,
  // so this is the intended stringification boundary.
  const raw = String(id as string)
  // Reserve the missing-session sentinel: a real session literally named
  // "shared" is brandable as a SessionId, so it must not collapse onto it.
  if (raw === 'shared' || !KEY_PATTERN.test(raw)) {
    return `h-${createHash('sha256').update(raw).digest('hex').slice(0, 32)}`
  }
  return raw
}
