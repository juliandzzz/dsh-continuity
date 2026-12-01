import { describe, expect, it } from 'vitest'
import { scopeOfSessionId, sessionScopeOf } from '../src/scope.js'

describe('scope identity', () => {
  it('keeps a real "shared" session id distinct from the missing-session sentinel', () => {
    const sentinel = scopeOfSessionId(undefined)
    expect(sentinel).toBe('shared')
    const real = scopeOfSessionId('shared')
    expect(real).not.toBe(sentinel)
    // Stable and consistent through both entry points.
    expect(scopeOfSessionId('shared')).toBe(real)
    expect(sessionScopeOf({ id: 'shared' })).toBe(real)
    expect(sessionScopeOf({})).toBe(sentinel)
    // Ordinary ids are unaffected.
    expect(scopeOfSessionId('session-1')).toBe('session-1')
  })
})
