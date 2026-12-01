import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll } from 'vitest'

const roots: string[] = []
const cleanups: Array<() => void | Promise<void>> = []

export async function tempRoot(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  roots.push(dir)
  return dir
}

/** Register a cleanup hook (e.g. closing SQLite handles) to run before temp roots are deleted. */
export function onTempCleanup(fn: () => void | Promise<void>): void {
  cleanups.push(fn)
}

/** Remove the temp roots this test file created, whether it passed or failed. */
afterAll(async () => {
  const hooks = cleanups.splice(0).reverse()
  await Promise.allSettled(hooks.map(fn => Promise.resolve().then(fn)))
  const dirs = roots.splice(0)
  await Promise.all(dirs.map(dir => rm(dir, { recursive: true, force: true, maxRetries: 3, retryDelay: 50 })))
})
