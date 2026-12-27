import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { BackendStatus } from './BackendStatus'

const healthy = { status: 'ok', service: 'balletlab-backend', version: '9.9.9' }
const fetchMock = vi.fn<typeof fetch>()

beforeEach(() => {
  fetchMock.mockReset()
  vi.stubGlobal('fetch', fetchMock)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

test('shows the version reported by the backend', async () => {
  fetchMock.mockResolvedValue(Response.json(healthy))
  render(<BackendStatus />)

  expect(await screen.findByText('Backend connected (v9.9.9)')).toBeTruthy()
  expect(fetchMock.mock.calls[0]?.[0]).toBe('/api/v1/health')
})

test('reports an outage and recovers on retry', async () => {
  fetchMock.mockResolvedValueOnce(new Response(null, { status: 502 }))
  fetchMock.mockResolvedValueOnce(Response.json(healthy))
  render(<BackendStatus />)

  expect(await screen.findByText(/Backend unavailable.*502/)).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

  expect(await screen.findByText('Backend connected (v9.9.9)')).toBeTruthy()
})

test('does not accept a response from some other service', async () => {
  fetchMock.mockResolvedValue(Response.json({ status: 'ok' }))
  render(<BackendStatus />)

  expect(await screen.findByText(/Unexpected health response/)).toBeTruthy()
})
