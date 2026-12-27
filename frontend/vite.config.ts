import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { loadEnv } from 'vite'
import { defineConfig } from 'vitest/config'

const repoRoot = fileURLToPath(new URL('..', import.meta.url))

export default defineConfig(({ mode }) => {
  // Shares the repository's .env with the backend. Used here only, so none of
  // these values reach the browser bundle.
  const env = loadEnv(mode, repoRoot, 'BALLETLAB_')
  const backendPort = env.BALLETLAB_BACKEND_PORT ?? '8010'

  return {
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      port: Number(env.BALLETLAB_FRONTEND_PORT ?? '5183'),
      strictPort: true,
      proxy: { '/api': `http://127.0.0.1:${backendPort}` },
    },
    test: { environment: 'happy-dom' },
  }
})
