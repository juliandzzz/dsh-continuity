import test from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

const PROJECT_ROOT = resolve(import.meta.dirname, '../..')
const MANIFEST = JSON.parse(readFileSync(join(PROJECT_ROOT, 'package.json'), 'utf8'))

function packFiles(cwd) {
  const result = spawnSync('pnpm', ['pack', '--dry-run', '--json'], { cwd, encoding: 'utf8' })
  if (result.error || result.status !== 0) {
    return { error: 'pnpm pack failed:\n' + result.stdout + '\n' + result.stderr, files: null }
  }
  return { error: null, files: JSON.parse(result.stdout).files.map(file => file.path) }
}

// Follow a compiler sourcemap back to the source module it was compiled from. A
// missing source proves the output is stale; outputs without a map (e.g. the
// native addon or hand-written assets) are not TypeScript-generated and ignored.
function isStaleTsOutput(root, relativePath) {
  const absolutePath = join(root, relativePath)
  const mapPath = absolutePath.endsWith('.map') ? absolutePath : absolutePath + '.map'
  if (!existsSync(mapPath)) return false

  let sources
  try {
    sources = JSON.parse(readFileSync(mapPath, 'utf8')).sources
  } catch {
    return false
  }
  if (!Array.isArray(sources)) return false

  return sources
    .filter(source => typeof source === 'string')
    .some(source => !existsSync(resolve(dirname(mapPath), source)))
}

test('package manifest ships the built plugin without pruning hooks', () => {
  assert.ok(MANIFEST.files.includes('lib'))
  assert.ok(MANIFEST.files.includes('README.md'))
  assert.ok(MANIFEST.files.includes('cordis.patch.yml'))
  // Packaging must stay read-only: no prepack pruning/deletion hook, and no
  // module-specific exclusions left over from earlier layouts.
  assert.equal(MANIFEST.scripts.prepack, undefined)
  assert.equal(
    MANIFEST.files.some(entry => entry.startsWith('!')),
    false,
  )
  assert.equal(MANIFEST.scripts['build:ts'], 'node scripts/build.mjs --ts')
})

test('the real package contains no stale compiled outputs', t => {
  if (!existsSync(join(PROJECT_ROOT, 'lib'))) {
    t.skip('lib/ is not built in this checkout')
    return
  }
  const probe = spawnSync('pnpm', ['--version'], { encoding: 'utf8' })
  if (probe.status !== 0) {
    t.skip('pnpm CLI unavailable')
    return
  }

  const { error, files } = packFiles(PROJECT_ROOT)
  assert.equal(error, null, error ?? '')
  const stale = files.filter(file => file.startsWith('lib/') && isStaleTsOutput(PROJECT_ROOT, file))
  assert.deepEqual(
    stale,
    [],
    'stale compiled modules are packaged; run "pnpm run clean && pnpm run build": ' + stale.join(', '),
  )
})
