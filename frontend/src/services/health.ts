export interface Health {
  status: 'ok'
  service: 'balletlab-backend'
  version: string
}

function isHealth(value: unknown): value is Health {
  if (typeof value !== 'object' || value === null) return false
  const body = value as Record<string, unknown>
  return (
    body.status === 'ok' &&
    body.service === 'balletlab-backend' &&
    typeof body.version === 'string'
  )
}

export async function fetchHealth(signal?: AbortSignal): Promise<Health> {
  const response = await fetch('/api/v1/health', { signal })
  if (!response.ok) throw new Error(`Health check failed (HTTP ${response.status})`)

  const body: unknown = await response.json()
  if (!isHealth(body)) throw new Error('Unexpected health response')
  return body
}
