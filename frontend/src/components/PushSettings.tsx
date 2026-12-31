import { useEffect, useState, type FormEvent } from 'react'
import { Plus, Send, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { Switch } from '@/components/ui/switch'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { fetchJson } from '@/lib/api'
import { formatTime } from '@/lib/homography'

const api = '/api/notifications'
const events = {
  visit: '如厕完成',
  frequent: '频繁进盆或蹲姿异常',
  no_elimination: '长时间未检测到排泄',
  offline: '摄像头离线',
  online: '摄像头恢复在线',
  camera: '画面异常或监测中断',
}
type EventKey = keyof typeof events
const eventKeys = Object.keys(events) as EventKey[]
const providers = [
  { value: 'bark', label: 'Bark' },
  { value: 'webhook', label: 'Webhook' },
] as const

const formats = {
  json: '通用 JSON',
  wecom: '企业微信机器人',
  feishu: '飞书机器人',
  dingtalk: '钉钉机器人',
  serverchan: 'Server酱',
  gotify: 'Gotify',
  ntfy: 'ntfy',
  telegram: 'Telegram Bot',
}
const hints = {
  json: '发送 JSON，包含事件、优先级、时间、标题和正文。',
  wecom: '粘贴群机器人提供的完整 Webhook 地址。',
  feishu: '使用未开启签名校验的机器人地址。',
  dingtalk: '使用无需加签的机器人地址。',
  serverchan: '填写包含 SendKey 的完整 .send 地址。',
  gotify: '填写包含应用令牌的 /message?token=… 地址。',
  ntfy: '填写主题地址，例如 https://ntfy.sh/主题名。',
  telegram: '填写机器人的 https://api.telegram.org/bot…/sendMessage 地址。',
}

interface Channel {
  id: number | null
  name: string
  kind: typeof providers[number]['value']
  format: keyof typeof formats
  chat_id: string | null
  enabled: boolean
  events: EventKey[]
  quiet_start: string | null
  quiet_end: string | null
  thumbnail: boolean
  include_link: boolean
  allow_important: boolean
  last_sent_at?: string | null
  last_error?: string | null
}

const initial: Channel = {
  id: null, name: '', kind: 'bark', format: 'json', chat_id: null, enabled: true,
  events: eventKeys, quiet_start: null, quiet_end: null, thumbnail: false, include_link: true, allow_important: false,
}

const priorityNames = { normal: '普通', reminder: '提醒', important: '重要' }

interface Preview {
  event: EventKey
  title: string
  body: string
  priority: keyof typeof priorityNames
  path: string
}

export function PushSettings({ authEnabled, address, offlineSeconds }: {
  offlineSeconds?: number
  authEnabled: boolean
  address: string | null | undefined
}) {
  const [previews, setPreviews] = useState<Preview[]>([])
  const [previewIndex, setPreviewIndex] = useState(0)
  const sample = previews[previewIndex]
  const [items, setChannels] = useState<Channel[]>()
  const [draft, setDraft] = useState(initial)
  const [endpoint, setEndpoint] = useState('')
  const [busy, setBusy] = useState<'save' | 'test' | 'delete' | null>(null)
  const [error, setError] = useState('')
  const [tested, setTested] = useState(false)

  function select(channel: Channel) {
    setDraft(channel)
    setEndpoint('')
    setError('')
    setTested(false)
  }

  useEffect(() => {
    if (!authEnabled) return
    fetchJson<Preview[]>(api + '/preview').then(setPreviews).catch(() => toast.error('读取通知预览失败'))
    fetchJson<Channel[]>(api).then((items) => {
      setChannels(items)
      select(items[0] ?? initial)
    }).catch(() => setError('读取推送渠道失败，请刷新重试。'))
  }, [authEnabled])

  if (!authEnabled) {
    return (
      <section className="space-y-3">
        <h3 className="text-ui-heading">通知推送需要管理员登录</h3>
        <p className="text-ui-sm text-[#686862]">请按「安全与接口」中的说明开启登录鉴权，再添加接收渠道。</p>
      </section>
    )
  }
  if (!items) return <p className="text-ui-sm text-[#686862]">{error || '正在读取推送渠道…'}</p>

  const channels = items
  const bark = draft.kind === 'bark'
  const quiet = draft.quiet_start !== null

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const action = (e.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'test' ? 'test' : 'save'
    setTested(false)
    setError('')
    if (!draft.events.length) return setError('请至少选择一项通知事件。')
    if (quiet && draft.quiet_start === draft.quiet_end) return setError('免打扰开始和结束时间需要不同。')
    setBusy(action)
    try {
      const body = JSON.stringify({ ...draft, name: draft.name.trim(), endpoint: endpoint.trim() || null })
      const headers = { 'Content-Type': 'application/json' }
      if (action === 'test') {
        await fetchJson(api + '/test', { method: 'POST', headers, body })
        setTested(true)
      } else {
        const saved = await fetchJson<{ id: number }>(api, { method: 'PUT', headers, body })
        const current = { ...draft, name: draft.name.trim(), id: saved.id }
        setChannels(draft.id
          ? channels.map((item) => item.id === draft.id ? current : item)
          : [...channels, current])
        select(current)
        toast.success('推送渠道已保存')
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : '操作失败，请重试。'
      setError(message.startsWith('[')
        ? bark ? '请检查 Bark 设备地址，需包含设备密钥。' : '请检查 Webhook 地址和渠道设置。'
        : message)
    } finally {
      setBusy(null)
    }
  }

  async function remove() {
    if (!window.confirm(`删除「${draft.name}」后，该渠道将停止接收通知。确认删除？`)) return
    setBusy('delete')
    try {
      await fetchJson(api + '/' + draft.id, { method: 'DELETE' })
      const items = channels.filter((item) => item.id !== draft.id)
      setChannels(items)
      select(items[0] ?? initial)
      toast.success('推送渠道已删除')
    } catch {
      setError('删除失败，请重试。')
    } finally {
      setBusy(null)
    }
  }

  return (
    <form onSubmit={submit} onChange={() => { setTested(false); setError('') }}>
      <fieldset disabled={busy !== null} className="min-w-0">
        {channels.length > 0 && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-black/[0.08] pb-5">
            <select
              aria-label="接收渠道"
              value={draft.id ?? ''}
              onChange={(e) => select(channels.find((item) => item.id === Number(e.target.value)) ?? initial)}
              className="h-9 min-w-0 max-w-full flex-1 cursor-pointer truncate bg-transparent pr-2 text-ui-body font-medium sm:max-w-xs"
            >
              {!draft.id && <option value="">新渠道</option>}
              {channels.map((item) => (
                <option key={item.id} value={item.id!}>
                  {item.name} · {item.kind === 'bark' ? 'Bark' : 'Webhook'}{!item.enabled ? '（已停用）' : ''}
                </option>
              ))}
            </select>
            {draft.id ? (
              <>
                <Button type="button" variant="ghost" size="sm" title="删除渠道" aria-label="删除渠道"
                  className="mr-auto h-9 px-2 text-[#686862] hover:text-[#bb392b] focus-visible:text-[#bb392b]"
                  onClick={remove}>
                  <Trash2 className="size-4" />
                  <span className="hidden sm:inline">删除渠道</span>
                </Button>
                <Button type="button" variant="outline" size="sm" onClick={() => select(initial)}>
                  <Plus className="size-4" />添加渠道
                </Button>
              </>
            ) : (
              <Button type="button" variant="ghost" size="sm" onClick={() => select(channels[0])}>取消添加</Button>
            )}
          </div>
        )}

        <div className="grid grid-cols-1 items-start gap-y-6 lg:grid-cols-2 lg:grid-rows-[auto_1fr] lg:gap-x-16">
          <section className="min-w-0 space-y-4 sm:space-y-5">
            <div className="flex items-center justify-between gap-4">
              <h3 className="text-ui-heading">{draft.id ? '渠道设置' : '添加推送渠道'}</h3>
              <div className="text-ui-sm">
                <Switch label="启用渠道" checked={draft.enabled} onChange={(enabled) => setDraft({ ...draft, enabled })} />
              </div>
            </div>
            {!draft.id && (
              <SegmentedControl
                layoutId="push-provider"
                options={[...providers]}
                value={draft.kind}
                className="gap-6"
                onChange={(kind) => {
                  setEndpoint('')
                  setTested(false)
                  setError('')
                  setDraft({ ...draft, kind, format: 'json', chat_id: null, thumbnail: false })
                }}
              />
            )}
            <label className="block text-ui-sm text-[#686862]">
              渠道名称
              <Input required pattern=".*\S.*" maxLength={48} value={draft.name}
                placeholder={bark ? '例如，我的 iPhone' : '例如，家庭群'}
                onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
            </label>
            {!bark && (
              <label className="block text-ui-sm text-[#686862]">
                消息格式
                <select className="block h-9 w-full border-b border-black/[0.16] bg-transparent text-ui-body text-[#121212]"
                  value={draft.format} onChange={(e) => setDraft({ ...draft, format: e.target.value as Channel['format'], chat_id: null, thumbnail: false })}>
                  {Object.entries(formats).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
                </select>
              </label>
            )}
            <label className="block text-ui-sm text-[#686862]">
              {bark ? 'Bark 设备地址' : 'Webhook 地址'}
              <Input type="password" autoComplete="new-password" required={!draft.id} value={endpoint}
                placeholder={draft.id ? '已保存，留空保留原地址' : bark ? 'https://api.day.app/设备密钥' : 'https://…'}
                onChange={(e) => setEndpoint(e.target.value)} />
            </label>
            {!bark && <p className="-mt-2 break-words text-ui-sm text-[#686862]">{hints[draft.format]}</p>}
            {draft.format === 'telegram' && (
              <label className="block text-ui-sm text-[#686862]">
                会话 ID
                <Input required maxLength={128} value={draft.chat_id ?? ''} className="tabular"
                  onChange={(e) => setDraft({ ...draft, chat_id: e.target.value })} />
              </label>
            )}
            <div className="border-t border-black/[0.08] pt-2 text-ui-body">
              <Switch label="附带详情链接" checked={draft.include_link}
                onChange={(include_link) => setDraft({ ...draft, include_link })} />
              {draft.format === 'json' && draft.events.includes('visit') && (
                <Switch label="附带如厕缩略图" checked={draft.thumbnail}
                  onChange={(thumbnail) => setDraft({ ...draft, thumbnail })} />
              )}
              {(draft.include_link || (bark && draft.thumbnail)) && (
                <p className="mt-1 break-all text-ui-sm text-[#686862] tabular">
                  {address ? `系统地址　${address}` : '请在「基础配置」中保存系统地址，详情链接和 Bark 缩略图才会生效。'}
                </p>
              )}
              {draft.thumbnail && (
                <p className="mt-1 text-ui-sm text-[#686862] tabular">
                  {bark ? '缩略图用作通知图标，链接 5 分钟后失效。' : '现场缩略图将随消息发送到此 Webhook。'}
                </p>
              )}
            </div>
            <div className="border-t border-black/[0.08] pt-2">
              <Switch label="免打扰" checked={quiet} onChange={(checked) => setDraft({
                ...draft, quiet_start: checked ? '22:00' : null, quiet_end: checked ? '07:00' : null,
              })} />
              {quiet && (
                <div className="mt-2 space-y-3 text-ui-sm text-[#686862]">
                  <div className="grid grid-cols-2 gap-6 tabular">
                    <label>开始时间
                      <Input type="time" required value={draft.quiet_start ?? ''}
                        onChange={(e) => setDraft({ ...draft, quiet_start: e.target.value })} />
                    </label>
                    <label>结束时间
                      <Input type="time" required value={draft.quiet_end ?? ''}
                        onChange={(e) => setDraft({ ...draft, quiet_end: e.target.value })} />
                    </label>
                  </div>
                  <div className="text-ui-body text-[#121212]">
                    <Switch label="允许重要提醒" checked={draft.allow_important}
                      onChange={(allow_important) => setDraft({ ...draft, allow_important })} />
                  </div>
                  <p>{draft.allow_important
                    ? '免打扰期间仍发送已订阅的排尿异常、频繁进盆和长时间未如厕提醒。'
                    : '按主机时间暂停自动推送，结束后不补发。'}</p>
                </div>
              )}
            </div>
          </section>

          <section className="min-w-0 lg:col-start-2 lg:row-span-2 lg:row-start-1">
            <h3 className="flex h-10 items-center text-ui-heading">通知事件</h3>
            <div className="mt-2 divide-y divide-black/[0.08] border-y border-black/[0.08] text-ui-body tabular [&>label]:py-3 sm:[&>label]:py-3.5">
              {eventKeys.map((key) => (
                <Switch key={key} label={key === 'offline' && offlineSeconds ? `摄像头离线达 ${offlineSeconds} 秒` : events[key]} checked={draft.events.includes(key)}
                  onChange={(on) => setDraft({
                    ...draft,
                    events: on ? [...draft.events, key] : draft.events.filter((item) => item !== key),
                    ...(key === 'visit' && !on && { thumbnail: false }),
                  })} />
              ))}
            </div>
            {sample && (
              <section className="mt-6 space-y-3">
                <div className="flex items-center justify-between gap-3">
                  <h3 className="shrink-0 text-ui-heading">通知预览</h3>
                  <select aria-label="通知示例" className="h-9 min-w-0 max-w-[65%] cursor-pointer truncate border-b border-black/[0.16] bg-transparent text-ui-sm"
                    value={previewIndex} onChange={(e) => setPreviewIndex(Number(e.target.value))}>
                    {previews.map((item, i) => (
                      <option key={item.title} value={i}>{item.title.split(' ').slice(1).join(' ')}</option>
                    ))}
                  </select>
                </div>
                <div aria-live="polite" className="border-l-2 border-black/[0.14] pl-4 text-ui-body">
                  <p className="font-medium">{sample.title}</p>
                  <p className="mt-1 whitespace-pre-line leading-relaxed tabular">{sample.body}</p>
                  {draft.include_link && address && (
                    <p className="mt-1 break-all text-ui-sm text-[#686862] tabular">
                      {address}{sample.path}
                    </p>
                  )}
                </div>
                <p className="text-ui-sm text-[#686862]">
                  示例数据 · {priorityNames[sample.priority]}{!draft.events.includes(sample.event) && ' · 当前渠道未订阅'}
                </p>
              </section>
            )}
            {draft.last_sent_at && (
              <p className="mt-4 text-ui-sm text-[#686862] tabular">
                上次自动推送 {formatTime(draft.last_sent_at)} · {draft.last_error ?? '已送达接收端'}
              </p>
            )}
          </section>

          <div className="space-y-3 lg:col-start-1 lg:row-start-2">
            <div className="flex flex-wrap items-center gap-3 max-lg:[&>button]:flex-1">
              <Button type="submit" value="save" className="order-last">{busy === 'save' ? '保存中…' : '保存渠道'}</Button>
              <Button type="submit" variant="outline" value="test">
                <Send className="size-3.5" />{busy === 'test' ? '发送中…' : '发送测试消息'}
              </Button>
            </div>
            <p role="status" className="text-ui-sm text-[#686862]">
              {error ? <span className="text-[#bb392b]">{error}</span> : tested
                ? '接收端已接受测试消息，请检查设备。' : '测试消息不受免打扰和渠道开关限制。'}
            </p>
          </div>
        </div>
      </fieldset>
    </form>
  )
}
