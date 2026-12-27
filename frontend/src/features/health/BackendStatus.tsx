import { useEffect, useState } from 'react'
import { fetchHealth, type Health } from '../../services/health'

type State =
  | { kind: 'checking' }
  | { kind: 'connected'; health: Health }
  | { kind: 'unavailable'; reason: string }

export function BackendStatus() {
  const [state, setState] = useState<State>({ kind: 'checking' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    fetchHealth(controller.signal).then(
      (health) => {
        if (!controller.signal.aborted) setState({ kind: 'connected', health })
      },
      (error: unknown) => {
        if (controller.signal.aborted) return
        const reason = error instanceof Error ? error.message : 'Unknown error'
        setState({ kind: 'unavailable', reason })
      },
    )
    return () => controller.abort()
  }, [attempt])

  function retry() {
    setState({ kind: 'checking' })
    setAttempt((n) => n + 1)
  }

  return (
    <section aria-label="Backend status">
      <p role="status">
        {state.kind === 'checking' && 'Checking backend…'}
        {state.kind === 'connected' && `Backend connected (v${state.health.version})`}
        {state.kind === 'unavailable' && `Backend unavailable: ${state.reason}`}
      </p>
      {state.kind === 'unavailable' && (
        <button type="button" onClick={retry}>
          Retry
        </button>
      )}
    </section>
  )
}
