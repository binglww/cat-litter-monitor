import type { BoxRuler } from './types'

export async function fetchJson<T>(url: string, opts: RequestInit = {}): Promise<T> {
  const res = await fetch(url, opts)
  if (res.status === 401) window.location.reload()
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
      }
    } catch {
      // ignore non-json error payload
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export function saveBoxRuler(ruler: BoxRuler, initialize = false) {
  return fetchJson<BoxRuler>('/api/calibration/ruler' + (initialize ? '?initialize=true' : ''), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(ruler),
  })
}
