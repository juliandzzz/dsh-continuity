#!/usr/bin/env node
/**
 * Full project build pipeline for dsh-continuity workspace.
 *
 * Compiles:
 * 1. N-API native module (crates/continuity -> lib/continuity.node)
 * 2. TypeScript Host plugin (src/ -> lib/)
 * 3. WebUI Client bundle (src/client/ -> lib/client.js)
 */

import { execSync } from 'node:child_process'
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import { delimiter, join, resolve } from 'node:path'

const ROOT = resolve(import.meta.dirname, '..')
const TS_OUTPUT_SUFFIXES = ['.js', '.js.map', '.d.ts', '.d.ts.map']
const CLIENT_MODULES_ORDER = [
  'locales.js',
  'styles.js',
  'rpc.js',
  'ui-primitives.js',
  'dream-tab.js',
  'maintenance-section.js',
  'settings-tab.js',
  'panels.js',
  'index.js',
]
const RUST_TARGET_TO_NAPI_PREFIX = {
  'aarch64-apple-darwin': 'continuity.darwin-arm64',
  'x86_64-apple-darwin': 'continuity.darwin-x64',
  'x86_64-unknown-linux-gnu': 'continuity.linux-x64-gnu',
  'aarch64-unknown-linux-gnu': 'continuity.linux-arm64-gnu',
  'x86_64-unknown-linux-musl': 'continuity.linux-x64-musl',
  'aarch64-unknown-linux-musl': 'continuity.linux-arm64-musl',
  'x86_64-pc-windows-msvc': 'continuity.win32-x64-msvc',
  'aarch64-pc-windows-msvc': 'continuity.win32-arm64-msvc',
}

function main() {
  const { rustTarget, doNapi, doTs, doClient } = parseBuildArgs(process.argv.slice(2))
  const startTime = Date.now()
  const artifacts = []

  console.log('\x1b[1m\x1b[34m========================================\x1b[0m')
  console.log('\x1b[1m\x1b[34m  dsh-continuity Full Workspace Build  \x1b[0m')
  console.log('\x1b[1m\x1b[34m========================================\x1b[0m\n')

  if (doNapi) artifacts.push(buildNapiAddon(rustTarget))
  if (doTs) {
    const artifact = buildHostPlugin()
    if (artifact) artifacts.push(artifact)
  }
  if (doClient) artifacts.push(buildClientArtifact())

  const elapsed = ((Date.now() - startTime) / 1000).toFixed(2)
  console.log('\x1b[1m\x1b[32m✔ Build finished successfully in ' + elapsed + 's\x1b[0m')
  console.log('\n\x1b[1mArtifacts:\x1b[0m')
  for (const art of artifacts) {
    console.log(`  - \x1b[33m${art.name.padEnd(24)}\x1b[0m ${art.path} (\x1b[36m${formatBytes(art.size)}\x1b[0m)`)
  }
}

function parseBuildArgs(args) {
  let rustTarget
  const buildFlags = []
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === '--target') {
      const value = args[++i]
      if (!value || value.startsWith('--')) throw new Error('Missing value for --target')
      rustTarget = value
    } else if (arg === '--all' || arg === '--napi' || arg === '--ts' || arg === '--client') {
      buildFlags.push(arg)
    } else {
      throw new Error(`Unknown build flag: ${arg}`)
    }
  }
  const buildAll = buildFlags.length === 0 || buildFlags.includes('--all')
  return {
    rustTarget,
    doNapi: buildAll || buildFlags.includes('--napi'),
    doTs: buildAll || buildFlags.includes('--ts'),
    doClient: buildAll || buildFlags.includes('--client'),
  }
}

function buildNapiAddon(rustTarget) {
  const targetArg = rustTarget ? ` --target ${rustTarget}` : ''
  console.log(
    `\x1b[33m[1/3] Building Rust N-API Native Addon (crates/continuity${rustTarget ? ` @ ${rustTarget}` : ''})...\x1b[0m`,
  )
  const crateDir = join(ROOT, 'crates/continuity')
  run(`napi build --platform --release${targetArg}`, { cwd: crateDir, name: 'napi' })

  mkdirSync(join(ROOT, 'lib'), { recursive: true })
  const prefix = resolveNapiPrefix(rustTarget)
  const candidates = readdirSync(crateDir)
    .filter(f => f.startsWith(prefix) && f.endsWith('.node'))
    .map(f => ({ name: f, mtime: statSync(join(crateDir, f)).mtimeMs }))
    .sort((a, b) => b.mtime - a.mtime)
  const nodeFile = candidates[0]?.name
  if (!nodeFile) {
    throw new Error(`No built .node binary matching "${prefix}*.node" found in ${crateDir}`)
  }
  const srcNode = join(crateDir, nodeFile)
  const dstNode = join(ROOT, 'lib/continuity.node')
  copyFileSync(srcNode, dstNode)
  if (process.platform === 'darwin' && (!rustTarget || rustTarget.includes('apple-darwin'))) {
    try {
      execSync(`codesign -s - -f "${dstNode}"`, { stdio: 'ignore' })
    } catch (error) {
      console.warn(
        `Warning: ad-hoc codesign skipped for ${dstNode}: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }
  const size = statSync(dstNode).size
  console.log()
  return { name: 'N-API Addon', path: 'lib/continuity.node', size }
}

function resolveNapiPrefix(target) {
  if (target && RUST_TARGET_TO_NAPI_PREFIX[target]) return RUST_TARGET_TO_NAPI_PREFIX[target]
  return `continuity.${process.platform}-${process.arch}`
}

function buildHostPlugin() {
  cleanTsOutputs()
  console.log('\x1b[33m[2/3] Compiling TypeScript Host Plugin (src/ -> lib/)...\x1b[0m')
  run('pnpm exec tsrs -p tsconfig.json', { name: 'tsrs' })
  let artifact
  if (existsSync(join(ROOT, 'lib/index.js'))) {
    artifact = {
      name: 'DSH Host Plugin JS',
      path: 'lib/index.js',
      size: statSync(join(ROOT, 'lib/index.js')).size,
    }
  }
  console.log()
  return artifact
}

/** Remove Host TypeScript outputs from lib/, preserving native addons and client.js. */
function cleanTsOutputs() {
  const lib = join(ROOT, 'lib')
  if (!existsSync(lib)) return

  const visit = dir => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name)
      if (entry.isDirectory()) {
        visit(path)
        if (readdirSync(path).length === 0) rmSync(path, { recursive: true, force: true })
      } else if (
        entry.isFile() &&
        !(dir === lib && entry.name === 'client.js') &&
        TS_OUTPUT_SUFFIXES.some(suffix => entry.name.endsWith(suffix))
      ) {
        rmSync(path, { force: true })
      }
    }
  }

  visit(lib)
}

function buildClientArtifact() {
  console.log('\x1b[33m[3/3] Bundling DSH WebUI Client Plugin (src/client/ -> lib/client.js)...\x1b[0m')
  const outPath = buildClientBundle()
  console.log()
  return { name: 'DSH WebUI Client JS', path: 'lib/client.js', size: statSync(outPath).size }
}

function buildClientBundle() {
  const stageDir = join(ROOT, '.build-client')
  rmSync(stageDir, { recursive: true, force: true })
  try {
    run('pnpm exec tsrs -p tsconfig.client.json', { name: 'tsrs-client' })
    const chunks = CLIENT_MODULES_ORDER.map(name => {
      const raw = readFileSync(join(stageDir, name), 'utf8')
      return `    // --- ${name} ---\n${stripEsmSyntax(raw)}`
    })
    const bundle = [
      '/* Generated by scripts/build.mjs from src/client/*.ts */',
      'window.__ModuleLoader__.load({',
      "  id: 'dsh-continuity',",
      '  factory(require) {',
      "    const React = require('react');",
      ...chunks,
      '    return createContinuityClientPlugin(React);',
      '  },',
      '});',
      '',
    ].join('\n')
    mkdirSync(join(ROOT, 'lib'), { recursive: true })
    const outPath = join(ROOT, 'lib/client.js')
    writeFileSync(outPath, bundle, 'utf8')
    return outPath
  } finally {
    rmSync(stageDir, { recursive: true, force: true })
  }
}

/** Strip ESM import/export wrappers from compiled client submodules before concatenating inside the factory. */
function stripEsmSyntax(source) {
  const lines = source.split('\n')
  const out = []
  let skippingImport = false
  for (const line of lines) {
    if (skippingImport) {
      if (/from\s+['"][^'"]+['"]\s*;?\s*$/.test(line)) skippingImport = false
      continue
    }
    if (/^\s*import\s+/.test(line)) {
      if (!/from\s+['"][^'"]+['"]\s*;?\s*$/.test(line) && !/^\s*import\s+['"][^'"]+['"]\s*;?\s*$/.test(line)) {
        skippingImport = true
      }
      continue
    }
    if (/^\s*export\s+\{[^}]*\}\s*;?\s*$/.test(line)) continue
    out.push(line.replace(/^(\s*)export\s+(?=(?:async\s+)?(?:function|const|let|var|class)\b)/, '$1'))
  }
  return out.join('\n').trim()
}

function run(cmd, opts = {}) {
  const cwd = opts.cwd || ROOT
  console.log(`\x1b[36m▶ [${opts.name || 'exec'}]\x1b[0m ${cmd}`)
  const binDir = join(ROOT, 'node_modules/.bin')
  execSync(cmd, {
    cwd,
    stdio: 'inherit',
    env: {
      ...process.env,
      PATH: `${binDir}${delimiter}${process.env.PATH ?? ''}`,
      ...opts.env,
    },
  })
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

main()
