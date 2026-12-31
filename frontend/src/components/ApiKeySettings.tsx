import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ChevronDown } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { fetchJson } from '@/lib/api'
import { formatTime } from '@/lib/homography'

type ApiKey = { id: number; name: string; created_at: string }

export function ApiKeySettings({ address }: { address: string | null | undefined }) {
  const [keys, setKeys] = useState<ApiKey[]>([])
  const [created, setCreated] = useState<(ApiKey & { key: string }) | null>(null)
  const [busy, setBusy] = useState(false)
  const secret = useRef<HTMLInputElement>(null)
  const endpoint = useRef<HTMLInputElement>(null)

  useEffect(() => {
    fetchJson<ApiKey[]>('/api/keys').then(setKeys).catch(() => toast.error('读取密钥失败'))
  }, [])

  async function createKey(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    setBusy(true)
    try {
      const result = await fetchJson<ApiKey & { key: string }>('/api/keys', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: new FormData(form).get('name') }),
      })
      const { id, name, created_at } = result
      setKeys((prev) => [{ id, name, created_at }, ...prev])
      setCreated(result)
      form.reset()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : '创建失败')
    } finally {
      setBusy(false)
    }
  }

  async function copyValue(input: HTMLInputElement, label: string) {
    input.select()
    try {
      if (navigator.clipboard) {
        await navigator.clipboard.writeText(input.value)
      } else if (!document.execCommand('copy')) {
        toast.error(`请手动复制选中的${label}`)
        return
      }
      toast.success(`${label}已复制`)
    } catch {
      toast.error(`请手动复制选中的${label}`)
    }
  }

  async function revoke(item: ApiKey) {
    if (!window.confirm(`吊销「${item.name}」后，使用它的小组件将立即失去访问权限。确认吊销？`)) return
    try {
      await fetchJson(`/api/keys/${item.id}`, { method: 'DELETE' })
      setKeys((prev) => prev.filter((key) => key.id !== item.id))
      if (created?.id === item.id) setCreated(null)
      toast.success('密钥已吊销')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : '吊销失败')
    }
  }

  return (
    <section className="min-w-0 space-y-5 text-ui-sm">
      <h3 className="flex h-8 items-center text-ui-heading">小组件 API Key</h3>
      <p className="text-[#686862]">仅可读取如厕汇总、最近一次现场缩略图及热力分布。</p>
      {created ? (
        <div className="space-y-3">
          <p className="font-medium break-all">「{created.name}」的密钥仅显示一次，请立即保存。</p>
          <Input ref={secret} aria-label="新密钥" value={created.key} readOnly className="font-mono tabular" />
          <div className="flex gap-3">
            <Button onClick={() => copyValue(secret.current!, '密钥')}>复制密钥</Button>
            <Button variant="outline" onClick={() => setCreated(null)}>已保存，关闭</Button>
          </div>
        </div>
      ) : (
        <form onSubmit={createKey} className="flex gap-4 items-end">
          <label className="min-w-0 flex-1">
            密钥名称
            <Input name="name" required maxLength={64} pattern=".*\S.*" placeholder="例如，卧室平板" />
          </label>
          <Button disabled={busy}>新建密钥</Button>
        </form>
      )}
      <ul className="divide-y divide-black/[0.08]">
        {keys.map((item) => (
          <li key={item.id} className="flex items-center justify-between gap-4 py-3">
            <div className="min-w-0">
              <div className="break-all font-medium">{item.name}</div>
              <div className="tabular text-[#686862]">{formatTime(item.created_at)}</div>
            </div>
            <Button size="sm" variant="ghost" className="text-[#d93829]" onClick={() => revoke(item)}>
              吊销
            </Button>
          </li>
        ))}
      </ul>
      <details className="group space-y-4 border-t border-black/[0.08]">
        <summary className="flex cursor-pointer list-none items-center justify-between pt-5 text-ui-body [&::-webkit-details-marker]:hidden">
          接入说明
          <ChevronDown className="size-4 transition-transform duration-150 group-open:rotate-180" />
        </summary>
        <p className="text-[#686862]">请求头使用 <code>X-API-Key</code> 或 <code>Authorization: Bearer</code></p>
        {address ? (
          <div className="flex items-end gap-3">
            <label className="min-w-0 flex-1">
              汇总接口地址
              <Input ref={endpoint} readOnly value={`${address}/api/widget/summary`} className="tabular" />
            </label>
            <Button variant="outline" onClick={() => copyValue(endpoint.current!, '地址')}>复制地址</Button>
          </div>
        ) : <p>请在「基础配置」中设置系统地址，接口路径为 /api/widget/summary。</p>}
      </details>
    </section>
  )
}
