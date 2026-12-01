import { copyFileSync, existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import {
  findNodeFiles,
  getNativeModuleLoadErrors,
  loadNativeModule,
  platformBinaryNames,
  resolveNativeModuleCandidates,
} from '../../src/native-engine.js'

const ENGINE_ENV = 'DSH_CONTINUITY_ENGINE'

let savedEngine: string | undefined

function saveEnv(): void {
  savedEngine = process.env[ENGINE_ENV]
}

function restoreEnv(): void {
  if (savedEngine === undefined) delete process.env[ENGINE_ENV]
  else process.env[ENGINE_ENV] = savedEngine
}

function clearEnv(): void {
  delete process.env[ENGINE_ENV]
}

function makeTempDir(prefix: string): string {
  const dir = join(tmpdir(), `${prefix}-${process.pid}-${Math.floor(Math.random() * 1_000_000)}`)
  mkdirSync(dir, { recursive: true })
  return dir
}

function removeTempDirIgnoringWinDllLock(dir: string): void {
  try {
    rmSync(dir, { recursive: true, force: true })
  } catch (err) {
    // Windows locks loaded .node DLLs until the process exits.
    const code = (err as NodeJS.ErrnoException).code
    if (process.platform !== 'win32' || (code !== 'EPERM' && code !== 'EBUSY')) throw err
  }
}

function findBuiltAddon(): string | undefined {
  const candidates = [
    resolve(import.meta.dirname ?? '.', '../../lib/continuity.node'),
    resolve(import.meta.dirname ?? '.', '../../../lib/continuity.node'),
  ]
  for (const c of candidates) {
    if (existsSync(c)) return c
  }
  // Fall back to whatever the default resolution would load.
  const mod = loadNativeModule()
  if (mod) {
    for (const c of resolveNativeModuleCandidates()) {
      if (existsSync(c)) return c
    }
  }
  return undefined
}

afterEach(() => {
  restoreEnv()
})

describe('native-engine loader', () => {
  it('lists every .node file in a directory and tolerates a missing one', () => {
    const dir = makeTempDir('dsh-native-sort')
    try {
      writeFileSync(join(dir, 'z.node'), '')
      writeFileSync(join(dir, 'a.node'), '')
      writeFileSync(join(dir, 'notes.txt'), 'not-an-addon')
      // Every .node file is a candidate in sorted order: a directory may hold
      // one build per platform, and a failed load falls through to the next.
      expect(findNodeFiles(dir)).toEqual([resolve(dir, 'a.node'), resolve(dir, 'z.node')])
      expect(findNodeFiles(join(dir, 'missing'))).toEqual([])
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('resolves candidates with rootDir last, deduped, and distinct per rootDir', () => {
    saveEnv()
    try {
      clearEnv()
      const base = resolveNativeModuleCandidates()
      expect(new Set(base).size).toBe(base.length)
      const withA = resolveNativeModuleCandidates('/tmp/root-a')
      const withB = resolveNativeModuleCandidates('/tmp/root-b')
      expect(withA[withA.length - 1]).toBe(resolve('/tmp/root-a', 'continuity.node'))
      expect(withB[withB.length - 1]).toBe(resolve('/tmp/root-b', 'continuity.node'))
      expect(withA).not.toEqual(withB)

      // Env-forced duplicate collapses to one entry and stays first.
      const libCandidate = resolve(import.meta.dirname ?? '.', '../../lib/continuity.node')
      process.env[ENGINE_ENV] = libCandidate
      const deduped = resolveNativeModuleCandidates()
      expect(deduped[0]).toBe(resolve(libCandidate))
      expect(new Set(deduped).size).toBe(deduped.length)
    } finally {
      restoreEnv()
    }
  })

  it('keeps underlying load errors available and retryable across calls', () => {
    saveEnv()
    try {
      clearEnv()
      const missing = join(tmpdir(), `dsh-missing-${process.pid}-${Date.now()}.node`)
      process.env[ENGINE_ENV] = missing
      loadNativeModule()
      const first = getNativeModuleLoadErrors()
      expect(first.some(e => e.path === resolve(missing))).toBe(true)

      // A second call re-attempts instead of returning a permanent cached failure.
      loadNativeModule()
      const second = getNativeModuleLoadErrors()
      expect(second.some(e => e.path === resolve(missing))).toBe(true)
    } finally {
      restoreEnv()
    }
  })

  it('does not let a previous location block a later valid location', () => {
    saveEnv()
    const source = findBuiltAddon()
    if (!source) {
      // No built addon available; candidate/error tests above still cover the fix.
      return
    }
    const dir = makeTempDir('dsh-native-perpath')
    try {
      clearEnv()
      const fileA = join(dir, 'a.node')
      const fileB = join(dir, 'b.node')
      copyFileSync(source, fileA)
      copyFileSync(source, fileB)

      process.env[ENGINE_ENV] = fileA
      const modA = loadNativeModule()
      expect(modA?.NativeContinuityEngine).toBeTruthy()

      process.env[ENGINE_ENV] = fileB
      const modB = loadNativeModule()
      expect(modB?.NativeContinuityEngine).toBeTruthy()
      // Distinct file paths must not collapse to the first cached module.
      expect(modB).not.toBe(modA)
    } finally {
      restoreEnv()
      removeTempDirIgnoringWinDllLock(dir)
    }
  })

  it('maps platform and architecture to expected N-API binary names', () => {
    expect(platformBinaryNames('darwin', 'arm64')).toEqual([
      'continuity.darwin-arm64.node',
      'continuity.darwin-universal.node',
    ])
    expect(platformBinaryNames('linux', 'x64')).toEqual([
      'continuity.linux-x64-gnu.node',
      'continuity.linux-x64-musl.node',
    ])
    expect(platformBinaryNames('win32', 'x64')).toEqual([
      'continuity.win32-x64-msvc.node',
      'continuity.win32-x64-gnu.node',
    ])
    saveEnv()
    try {
      clearEnv()
      const candidates = resolveNativeModuleCandidates()
      const platformIdx = candidates.findIndex(c => c.endsWith(platformBinaryNames()[0]!))
      const genericIdx = candidates.findIndex(c => c.endsWith(resolve('lib/continuity.node').slice(-19)))
      expect(platformIdx).toBeGreaterThanOrEqual(0)
      expect(genericIdx).toBeGreaterThan(platformIdx)
    } finally {
      restoreEnv()
    }
  })
})
