import {
  buildSessionHeader,
  checkSessionLog,
  SessionLogOffset,
  type Session,
  type SessionEvent,
  type SessionHeader,
  type SessionId,
} from '@deepseek-ai/dsh-session'
import { ArraySessionData } from '@deepseek-ai/dsh-session-data'
import { Session as SessionImpl } from '@deepseek-ai/dsh-session-store'

/**
 * An in-memory, unpublished Session: no Store, persistence, or `session/*` events.
 * @param id - Session identity.
 * @param seed - events copied into an unseeded log, as a restored Session would hold them.
 * @param header - complete header; defaults to an unseeded header for `id`.
 * @returns a writable Session.
 */
export function createTestSession(id: SessionId, seed?: readonly SessionEvent[], header?: SessionHeader): Session {
  const log = checkSessionLog(id, header ?? buildSessionHeader(id), seed, undefined, 'snapshot')
  return SessionImpl.fromData(new ArraySessionData(log), { mode: 'create' })
}

/**
 * A seeded child that inherits every event of `source`, as a fork at its current end.
 * @param source - parent Session.
 * @param childId - child identity.
 * @returns a writable child Session.
 */
export function forkTestSession(source: Session, childId: SessionId): Session {
  const seed = source.snapshotEvents()
  const header = buildSessionHeader(childId, { isSeeded: true, parentSession: source.id })
  const log = checkSessionLog(childId, header, seed, SessionLogOffset(seed.length), 'snapshot')
  return SessionImpl.fromData(new ArraySessionData(log), { mode: 'create' })
}
