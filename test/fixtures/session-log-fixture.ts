/**
 * Test double for the host `sessionPersistence` service.
 *
 * It writes real DSH V4 logs: a header frame followed by one checksummed zstd
 * frame per durable batch of JSONL session events. Writing is lazy and
 * incremental — exactly like the live write-behind it stands in for — so a
 * History item read sees the same append-only frame stream a real host keeps.
 *
 * @module test/fixtures/session-log-fixture
 */

import { appendFileSync, mkdirSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { constants, zstdCompressSync } from 'node:zlib'
import type { Context } from '@deepseek-ai/cordis'
import type { Session } from '@deepseek-ai/dsh-session'

/** Sessions announced to one test context's fake persistence service. */
export interface SessionLogRegistry {
  register(session: Session): void
}

interface SessionLogState {
  readonly session: Session
  readonly path: string
  written: number
}

const registries = new WeakMap<Context, SessionLogRegistry>()

/** The registry installed on a context, when the test harness installed one. */
export function sessionLogRegistry(ctx: Context): SessionLogRegistry | undefined {
  return registries.get(ctx)
}

function frameBytes(text: string): Buffer {
  return zstdCompressSync(Buffer.from(text, 'utf8'), {
    params: { [constants.ZSTD_c_checksumFlag]: 1 },
  })
}

/** Install the fake service and return its session registry. */
export function installSessionLogs(ctx: Context, dir: string): SessionLogRegistry {
  const logDir = join(dir, 'session-logs')
  mkdirSync(logDir, { recursive: true })
  const states = new Map<string, SessionLogState>()

  const sync = (state: SessionLogState): void => {
    const events = state.session.snapshotEvents()
    if (state.written === 0) {
      writeFileSync(state.path, Buffer.alloc(0))
      const header = {
        type: 'session',
        version: 4,
        id: String(state.session.id),
        createdAt: 0,
        isSeeded: false,
        delegationDepth: 0,
      }
      appendFileSync(state.path, frameBytes(JSON.stringify(header) + '\n'))
    }
    if (events.length > state.written) {
      const batch = events.slice(state.written)
      appendFileSync(state.path, frameBytes(batch.map(event => JSON.stringify(event)).join('\n') + '\n'))
      state.written = events.length
    }
  }

  const service = {
    async stat(id: unknown) {
      const state = states.get(String(id))
      if (!state) return undefined
      sync(state)
      return {
        revision: state.written,
        sizeBytes: statSync(state.path).size,
        location: { kind: 'jsonl', path: state.path },
      }
    },
    async flush(): Promise<void> {
      for (const state of states.values()) sync(state)
    },
  }
  ctx.provide('sessionPersistence', service as never)

  const registry: SessionLogRegistry = {
    register(session) {
      const id = String(session.id)
      if (!states.has(id)) {
        states.set(id, { session, path: join(logDir, `${encodeURIComponent(id)}.jsonl.zstd`), written: 0 })
      }
    },
  }
  registries.set(ctx, registry)
  return registry
}
