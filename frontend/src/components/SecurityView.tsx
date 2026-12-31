import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { toast } from 'sonner'
import { ApiKeySettings } from '@/components/ApiKeySettings'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { fetchJson } from '@/lib/api'

type AuthStatus = { enabled: boolean; authenticated: boolean; site_name: string }

export function LoginGate({ children }: {
  children: (enabled: boolean, siteName: string, onSiteNameSaved: (name: string) => void) => ReactNode
}) {
  const [status, setStatus] = useState<AuthStatus>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    fetchJson<AuthStatus>('/api/auth/status').then(setStatus).catch(() => setError('无法连接监测服务'))
  }, [])

  useEffect(() => {
    if (status?.site_name) document.title = status.site_name
  }, [status?.site_name])

  async function login(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await fetchJson('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password: new FormData(event.currentTarget).get('password') }),
      })
      setStatus((current) => current && { ...current, authenticated: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : '登录失败')
    } finally {
      setBusy(false)
    }
  }

  if (status && (!status.enabled || status.authenticated)) {
    return children(status.enabled, status.site_name, (site_name) => setStatus({ ...status, site_name }))
  }

  return (
    <main className="mx-auto max-w-[420px] px-6 pt-[22vh] space-y-6 text-ui-body">
      <h1 className="break-words border-b border-black/[0.08] pb-5 text-2xl font-semibold">{status?.site_name}</h1>
      {status ? (
        <form onSubmit={login} className="space-y-5">
          <label className="block text-ui-sm">
            管理员密码
            <Input name="password" type="password" autoComplete="current-password" required autoFocus />
          </label>
          {error && <p role="alert" className="text-ui-sm text-[#d93829]">{error}</p>}
          <Button className="w-full" disabled={busy}>{busy ? '登录中…' : '登录'}</Button>
        </form>
      ) : error ? (
        <Button variant="outline" onClick={() => location.reload()}>{error}，点击重试</Button>
      ) : <p>正在连接…</p>}
    </main>
  )
}

export function SecurityView({ enabled, address }: { enabled: boolean; address: string | null | undefined }) {
  const [busy, setBusy] = useState(false)
  const [editing, setEditing] = useState(false)

  async function changePassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    if (form.get('new_password') !== form.get('confirm')) {
      toast.error('两次输入的新密码不一致')
      return
    }
    setBusy(true)
    try {
      await fetchJson('/api/auth/password', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password: form.get('password'), new_password: form.get('new_password') }),
      })
      location.reload()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : '修改失败')
      setBusy(false)
    }
  }

  async function logout() {
    try {
      await fetchJson('/api/auth/logout', { method: 'POST' })
      location.reload()
    } catch {
      toast.error('退出失败，请重试')
    }
  }

  if (!enabled) {
    return (
      <section className="space-y-3">
        <h3 className="text-ui-heading">登录鉴权未开启</h3>
        <p className="text-ui-sm text-[#73736e]">
          在服务端 .env 中设置 CLM_AUTH_ENABLED=true 并重启服务。未指定初始密码时，请查看启动日志。
        </p>
      </section>
    )
  }

  return (
    <div className="grid gap-7 lg:grid-cols-2 lg:gap-16">
      <section className="space-y-5 border-b border-black/[0.08] pb-7 lg:border-b-0 lg:pb-0">
        <div className="flex items-center justify-between">
          <h3 className="text-ui-heading">管理员账户</h3>
          <Button variant="ghost" size="sm" onClick={logout}>退出登录</Button>
        </div>
        {editing ? (
          <form className="space-y-5 text-ui-sm" onSubmit={changePassword}>
            <label className="block">当前密码
              <Input name="password" type="password" autoComplete="current-password" required />
            </label>
            <label className="block tabular">新密码（至少 8 位）
              <Input name="new_password" type="password" autoComplete="new-password" minLength={8} required />
            </label>
            <label className="block">确认新密码
              <Input name="confirm" type="password" autoComplete="new-password" required />
            </label>
            <div className="flex gap-3">
              <Button disabled={busy}>修改密码并重新登录</Button>
              <Button type="button" variant="outline" disabled={busy} onClick={() => setEditing(false)}>
                取消
              </Button>
            </div>
          </form>
        ) : (
          <Button variant="outline" onClick={() => setEditing(true)}>修改密码</Button>
        )}
      </section>
      <ApiKeySettings address={address} />
    </div>
  )
}
