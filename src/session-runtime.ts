/** Adapt the installed host's Session projection and surface APIs. */
import type { Context } from '@deepseek-ai/cordis'
import type { Agent, ModelSelection } from '@deepseek-ai/dsh-agent'
import type { Message } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent, SessionSeq, SurfaceEvent } from '@deepseek-ai/dsh-session'
import type { ProjectionDefinition, ProjectionHandle } from '@deepseek-ai/dsh-session-projection'

export type ProjectionReader<S> = Pick<ProjectionHandle<S>, 'stateOf'>

/** Resolve the selected model on both current and Desktop host runtimes. */
export function selectedModel(agent: Agent, recorded: ModelSelection | null): Readonly<ModelSelection> | undefined {
  const model = (agent as Agent & { model?: Agent['model'] }).model
  const selection = model?.current() ?? recorded ?? agent.session.requestHeader()?.config
  if (selection !== undefined && selection !== null) {
    const { provider, model: name, reasoningEffort } = selection
    return { provider, model: name, ...(reasoningEffort === undefined ? {} : { reasoningEffort }) }
  }
  const { provider, model: name, reasoningEffort } = agent.options
  if (!provider || !name) return undefined
  return { provider, model: name, ...(reasoningEffort === undefined ? {} : { reasoningEffort }) }
}

/** Desktop 0.2.1 returns a disposer; newer hosts return a projection reader. */
export async function registerProjection<S>(
  ctx: Context,
  definition: ProjectionDefinition<string, S>,
): Promise<ProjectionReader<S>> {
  const registration = await ctx.sessionProjections.register(definition)
  if (typeof registration !== 'function') return registration

  const registry = ctx.sessionProjections as unknown as {
    stateOf(session: Session, key: string): S | undefined
  }
  return {
    stateOf(session) {
      const state = registry.stateOf(session, definition.key)
      if (state === undefined) throw new Error(`session projection ${JSON.stringify(definition.key)} is not registered`)
      return state
    },
  }
}

/** Read the current surface on both the Desktop and current host APIs. */
export function surfaceEvents(session: Session): readonly SurfaceEvent[] {
  const surface = session.surface as typeof session.surface & { events?: readonly SurfaceEvent[] }
  if (surface.events !== undefined) return surface.events
  return surface.nodes.map(seq => session.eventAt(seq)).filter((event): event is SurfaceEvent => event !== undefined)
}

export interface SurfaceEntry {
  readonly seq: SessionSeq
  readonly event: SessionEvent
  readonly message: Message | null
}

export function buildEntries(session: Session, surface: readonly SessionEvent[]): SurfaceEntry[] {
  return surface.map(event => ({ seq: event.seq, event, message: session.deriveEventMessage(event) }))
}
