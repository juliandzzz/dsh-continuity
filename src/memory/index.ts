/**
 * Long-term memory subsystem exports.
 *
 * @module dsh-continuity/memory
 */

export {
  memoryGuidance,
  registerMemoryGuidance,
  MEMORY_GUIDANCE_SECTION_NAME,
  MEMORY_GUIDANCE_SECTION_ORDER,
} from './guidance.js'
export { registerMemoryTools, type MemoryQueryBackend, type MemoryToolsConfig } from './tools.js'
export {
  MEMORY_AWARENESS_SECTION,
  memoryAwarenessProjectionDefinition,
  registerMemoryAwarenessProjection,
  type MemoryAwarenessReader,
  type MemoryAwarenessState,
} from './awareness.js'
export { parseLlmJsonObject } from './json-repair.js'
export {
  listSelectableModels,
  resolveModelRoute,
  type LlmCatalogLike,
  type LlmModelOption,
  type LlmProviderOption,
} from './llm.js'
export {
  EXTERNAL_EXTRACTION_SYSTEM_PROMPT,
  buildWindowExtractMessages,
  extractDailyCardFromSession,
  isGeminiModel,
  parseExtractedCard,
  type ExtractedDailyCard,
  type ExtractionOutcome,
} from './extractor.js'
export {
  DreamRunner,
  RUNTIME_KEY_LAST_DREAM_AT,
  RUNTIME_KEY_LAST_DREAM_REPORT,
  SUBMIT_DREAM_ACTION_TOOL,
  SUBMIT_MEMORY_UNITS_TOOL,
  type DreamReport,
  type DreamRunParams,
  type DreamStatusSnapshot,
} from './dream.js'
export { DreamScheduler, isDailyDreamDue, nextDailyOccurrence, type DreamScheduleStatus } from './scheduler.js'
export {
  ContinuityMemoryService,
  VOYAGE_CREDENTIAL_REF,
  type CredentialsServiceLike,
  type TurnExtractionContext,
} from './service.js'
export { createContinuityRpcHandler, registerContinuityRpc, type RpcHandlerDeps } from './rpc.js'
