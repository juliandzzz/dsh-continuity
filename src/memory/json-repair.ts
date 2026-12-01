/**
 * Extraction and deterministic repair for JSON objects emitted by LLMs.
 *
 * @module dsh-continuity/memory/json-repair
 */

/**
 * Parse the outermost JSON object from LLM text, retrying once with deterministic repair
 * for invalid backslash escapes (such as LaTeX/regex sequences inside Markdown), raw
 * control characters inside strings, and trailing commas.
 */
export function parseLlmJsonObject(raw: string): Record<string, unknown> {
  const json = extractJsonObject(raw)
  if (json === undefined) throw new Error('model output contains no JSON object')
  let parsed: unknown
  try {
    parsed = JSON.parse(json)
  } catch (originalError) {
    try {
      parsed = JSON.parse(repairLlmJson(json))
    } catch {
      throw originalError
    }
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('model JSON output must be an object')
  }
  return parsed as Record<string, unknown>
}

/** Extract the outermost JSON object from raw model text (tolerates Markdown fences and preamble). */
export function extractJsonObject(raw: string): string | undefined {
  let trimmed = raw.trim()
  if (trimmed.startsWith('```json')) {
    const end = trimmed.lastIndexOf('```')
    if (end > 7) trimmed = trimmed.slice(7, end).trim()
  } else if (trimmed.startsWith('```')) {
    const end = trimmed.lastIndexOf('```')
    if (end > 3) trimmed = trimmed.slice(3, end).trim()
  }
  const start = trimmed.indexOf('{')
  const end = trimmed.lastIndexOf('}')
  if (start === -1 || end <= start) return undefined
  return trimmed.slice(start, end + 1)
}

const HEX_QUAD = /^[0-9a-fA-F]{4}$/
const VALID_JSON_ESCAPES = new Set(['"', '\\', '/', 'b', 'f', 'n', 'r', 't'])

function repairLlmJson(json: string): string {
  let out = ''
  let inString = false
  let i = 0
  while (i < json.length) {
    const ch = json[i]!
    if (!inString) {
      if (ch === '"') {
        inString = true
        out += ch
        i++
        continue
      }
      if (ch === ',') {
        let j = i + 1
        while (j < json.length && /\s/.test(json[j]!)) j++
        if (j < json.length && (json[j] === '}' || json[j] === ']')) {
          i++
          continue
        }
      }
      out += ch
      i++
      continue
    }
    if (ch === '"') {
      inString = false
      out += ch
      i++
      continue
    }
    if (ch === '\\') {
      const next = json[i + 1]
      if (next === undefined) {
        out += '\\\\'
        i++
        continue
      }
      if (VALID_JSON_ESCAPES.has(next)) {
        out += ch + next
        i += 2
        continue
      }
      if (next === 'u' && HEX_QUAD.test(json.slice(i + 2, i + 6))) {
        out += json.slice(i, i + 6)
        i += 6
        continue
      }
      out += '\\\\' + next
      i += 2
      continue
    }
    const code = ch.charCodeAt(0)
    if (code < 0x20) {
      if (ch === '\n') out += '\\n'
      else if (ch === '\r') out += '\\r'
      else if (ch === '\t') out += '\\t'
      else out += `\\u${code.toString(16).padStart(4, '0')}`
      i++
      continue
    }
    out += ch
    i++
  }
  return out
}
