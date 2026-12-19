import { Context } from '@deepseek-ai/cordis'
import {
  buildSessionHeader,
  checkSessionLog,
  SessionLogOffset,
  type Session,
  type SessionEvent,
  type SessionHeader,
  type SessionId,
} from '@deepseek-ai/dsh-session'
import {
  appendInheritedSeedMarker,
  ArraySessionData,
  SessionDataService,
  type ReadonlySessionData,
  type SessionData,
  type SessionDataCreateOptions,
  type SessionDataReadOptions,
  type SessionDataWriteOptions,
} from '@deepseek-ai/dsh-session-data'
import { SessionPersistenceNotFoundError } from '@deepseek-ai/dsh-session-persistence'
import SessionStore, { Session as SessionImpl } from '@deepseek-ai/dsh-session-store'

/** Minimal in-memory `sessionData` provider for unit tests. */
export class TestSessionDataService extends SessionDataService {
  protected override createData(header: SessionHeader, options: SessionDataCreateOptions): Promise<SessionData> {
    return Promise.resolve().then(() => {
      const log = checkSessionLog(header.id, header, options.seed, options.inheritedEventCount, 'snapshot')
      if (options.parentSource !== undefined) appendInheritedSeedMarker(log)
      return new ArraySessionData(log, this)
    })
  }

  override open(id: SessionId, options: SessionDataWriteOptions): Promise<SessionData>
  override open(id: SessionId, options: SessionDataReadOptions): Promise<ReadonlySessionData>
  override open(
    id: SessionId,
    _options: SessionDataWriteOptions | SessionDataReadOptions,
  ): Promise<ReadonlySessionData> {
    return Promise.resolve().then(() => {
      this.assertLive(id)
      throw new SessionPersistenceNotFoundError(id)
    })
  }
}

const defaultSessionContext = new Context()
const defaultSessionData = new TestSessionDataService(defaultSessionContext)
defaultSessionContext.plugin(SessionStore)

/**
 * An in-memory, unpublished Session: no Store, persistence, or `session/*` events.
 * @param id - Session identity.
 * @param seed - events copied into an unseeded log, as a restored Session would hold them.
 * @param header - complete header; defaults to an unseeded header for `id`.
 * @param sessionData - optional `sessionData` service to bind; defaults to a shared in-memory service.
 * @returns a writable Session.
 */
export function createTestSession(
  id: SessionId,
  seed?: readonly SessionEvent[],
  header?: SessionHeader,
  sessionData: SessionDataService = defaultSessionData,
): Session {
  const log = checkSessionLog(id, header ?? buildSessionHeader(id), seed, undefined, 'snapshot')
  return SessionImpl.fromData(new ArraySessionData(log, sessionData), { mode: 'create' })
}

/**
 * A seeded child that inherits every event of `source`, as a fork at its current end.
 * @param source - parent Session.
 * @param childId - child identity.
 * @param sessionData - optional `sessionData` service to bind; defaults to a shared in-memory service.
 * @returns a writable child Session.
 */
export function forkTestSession(
  source: Session,
  childId: SessionId,
  sessionData: SessionDataService = defaultSessionData,
): Session {
  const seed = source.snapshotEvents()
  const header = buildSessionHeader(childId, { isSeeded: true, parentSession: source.id })
  const log = checkSessionLog(childId, header, seed, SessionLogOffset(seed.length), 'snapshot')
  return SessionImpl.fromData(new ArraySessionData(log, sessionData), { mode: 'create' })
}
