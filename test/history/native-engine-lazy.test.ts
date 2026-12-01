import { expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  existsSync: vi.fn(() => false),
  readdirSync: vi.fn(() => []),
  load: vi.fn(() => ({ NativeContinuityEngine: class {} })),
}))

vi.mock('node:fs', () => ({ existsSync: mocks.existsSync, readdirSync: mocks.readdirSync }))
vi.mock('node:module', async importOriginal => ({
  ...(await importOriginal<typeof import('node:module')>()),
  createRequire: () => mocks.load,
}))

import { loadNativeModule } from '../../src/native-engine.js'

it('does not probe fallback directories when the first candidate loads', () => {
  expect(loadNativeModule('/some/fallback/root')?.NativeContinuityEngine).toBeDefined()
  expect(mocks.load).toHaveBeenCalledTimes(1)
  expect(mocks.existsSync).not.toHaveBeenCalled()
  expect(mocks.readdirSync).not.toHaveBeenCalled()
})
