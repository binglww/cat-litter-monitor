import { useEffect, useState, type FormEvent } from 'react'
import { ChevronDown, Eye, EyeOff } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { fetchJson } from '@/lib/api'
import type { DashboardSummary, WorkerStatus } from '@/lib/types'

const cameraLabels: Record<string, string> = {
  ok: '在线', offline: '离线', dark: '画面过暗', blurry: '画面模糊', occluded: '画面被遮挡',
  unconfigured: '未配置', starting: '启动中', stopped: '已停止', unknown: '未知',
}

const modelLabels: Record<string, string> = {
  onnx_yolo_pose_opencv_dnn: 'YOLO Pose · OpenCV',
  onnx_yolo_pose_onnxruntime: 'YOLO Pose · ONNX',
  ncnn_yolo_pose: 'YOLO Pose · NCNN',
  yolo_cat_opencv_dnn: 'YOLO Cat · OpenCV',
  yolo_cat_onnxruntime: 'YOLO Cat · ONNX',
  yolo_cat_lazy: 'YOLO Cat · 待机',
  contour_fallback: '轮廓识别',
}

const behaviorLabels: Record<string, string> = {
  IDLE: '等待猫咪进盆',
  ENTER_PENDING: '确认进盆中',
  IN_BOX_ACTIVE: '盆内活动',
  ELIM_CANDIDATE: '疑似排泄',
  ELIM_CONFIRMED: '已确认排泄',
  POST_ELIM_ACTIVE: '排泄后活动',
  EXIT_PENDING: '确认离盆中',
  stopped: '监测已停止',
}

type Transport = 'tcp' | 'udp'
type Stream = { host: string | null; transport: Transport; editable: boolean }

interface CameraSettingsProps {
  authEnabled: boolean
  summary: DashboardSummary
  workerStatus: WorkerStatus
}

export function CameraSettings({ authEnabled, summary, workerStatus }: CameraSettingsProps) {
  const [stream, setStream] = useState<Stream>()
  const [editing, setEditing] = useState(false)
  const [url, setUrl] = useState('')
  const [transportDraft, setTransportDraft] = useState<Transport>()
  const transport = transportDraft ?? stream?.transport
  const [visible, setVisible] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!authEnabled) return
    fetchJson<Stream>('/api/camera/stream')
      .then(setStream)
      .catch(() => setError('读取摄像头配置失败，请刷新重试。'))
  }, [authEnabled])

  function closeEditor() {
    setUrl('')
    setTransportDraft(undefined)
    setVisible(false)
    setError('')
    setEditing(false)
  }

  async function saveStream(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSaving(true)
    setError('')
    try {
      const saved = await fetchJson<Stream>('/api/camera/stream', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: url.trim() || undefined, transport }),
      })
      setStream(saved)
      closeEditor()
      toast.success(url.trim() ? '已连接并保存，请核对砂盆四角。' : '已切换至 ' + saved.transport.toUpperCase())
    } catch (err) {
      setError(err instanceof Error && /^(请|未收到)/.test(err.message)
        ? err.message : '保存失败，请检查网络后重试。')
    } finally {
      setSaving(false)
    }
  }

  const status = workerStatus.camera_status ?? summary.camera_status
  return (
    <section className="space-y-5 border-b border-black/[0.08] pb-6">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <h3 className="text-ui-heading">摄像头</h3>
        <span className={status === 'ok' ? 'text-ui-sm text-[#18764e]' : 'text-ui-sm text-[#686862]'}>
          {cameraLabels[status] ?? status}
        </span>
        {stream?.host && <span className="min-w-0 break-all text-ui-sm text-[#686862] tabular max-sm:order-last max-sm:w-full">RTSP / {stream.transport.toUpperCase()} · {stream.host}</span>}
        {stream?.editable && !editing && (
          <Button type="button" variant="outline" size="sm" className="ml-auto" onClick={() => setEditing(true)}>
            RTSP 设置
          </Button>
        )}
        {!authEnabled && <span className="text-ui-sm text-[#686862]">开启登录鉴权后可配置 RTSP 地址。</span>}
        {stream && !stream.editable && <span className="text-ui-sm text-[#686862]">实时监测模式下可配置 RTSP 地址。</span>}
      </div>
      {editing && stream && (
        <form onSubmit={saveStream} className="grid max-w-2xl gap-3">
          <label className="text-ui-body font-medium" htmlFor="rtsp-url">RTSP 视频流地址</label>
          <div className="relative">
            <Input id="rtsp-url" type={visible ? 'text' : 'password'} disabled={saving}
              className="pr-11 text-ui-body" placeholder={stream.host ? '留空沿用当前地址和登录信息' : 'rtsp://用户名:密码@主机:端口/路径'}
              spellCheck={false} autoCapitalize="none" autoComplete="new-password" required={!stream.host}
              value={url} onChange={(e) => { setUrl(e.target.value); setError('') }} />
            <Button type="button" variant="ghost" size="icon" className="absolute right-0 top-0"
              aria-label={visible ? '隐藏地址' : '显示地址'} onClick={() => setVisible(!visible)}>
              {visible ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
            </Button>
          </div>
          <details className="group">
            <summary className="flex min-h-10 cursor-pointer list-none items-center gap-2 text-ui-body font-medium [&::-webkit-details-marker]:hidden">
              RTSP 高级配置
              <span className="ml-auto text-ui-sm font-normal text-[#686862]">{transport?.toUpperCase()}</span>
              <ChevronDown className="size-4 transition-transform group-open:rotate-180" />
            </summary>
            <fieldset disabled={saving} className="mt-2 flex items-center gap-6 text-ui-body">
              <legend className="float-left text-ui-sm text-[#686862]">传输协议</legend>
              {(['tcp', 'udp'] as const).map(option => (
                <label key={option} className="flex min-h-9 cursor-pointer items-center gap-2">
                  <input type="radio" name="transport" value={option} checked={transport === option}
                    className="size-4 accent-[#121212]"
                    onChange={() => { setTransportDraft(option); setError('') }} />
                  {option.toUpperCase()}
                </label>
              ))}
            </fieldset>
            <p className="mt-1 text-ui-sm text-[#686862]">
              {transport === 'tcp' ? '默认使用 TCP，适合持续监测和录像。' : 'UDP 可降低延迟，网络不稳定时可能出现花屏或丢帧。'}
            </p>
          </details>
          <p className="text-ui-sm text-[#686862]">请在砂盆空闲时切换。收到新画面后才会保存。</p>
          <div className="flex items-center gap-3">
            <Button disabled={saving || (!url.trim() && (!stream.host || transport === stream.transport))}>{saving ? '正在连接…' : '连接并保存'}</Button>
            <Button type="button" variant="ghost" disabled={saving} onClick={closeEditor}>取消</Button>
          </div>
        </form>
      )}
      {error && <p role="alert" className="text-ui-sm text-[#bb392b]">{error}</p>}
      <dl className="grid grid-cols-2 gap-x-5 gap-y-4 sm:grid-cols-4">
        {[
          ['24 小时在线率', `${summary.camera_uptime_24h_pct}%`],
          ['当前状态', behaviorLabels[summary.worker_state] ?? summary.worker_state],
          ['录像状态', workerStatus.is_recording ? '录制中' : '未录制'],
          ['推理模型', modelLabels[workerStatus.pose_backend] || workerStatus.pose_backend || '待机'],
        ].map(([label, value]) => (
          <div key={label} className="min-w-0">
            <dt className="text-ui-sm text-[#686862]">{label}</dt>
            <dd className="mt-1 break-words text-ui-body font-medium tabular"
              title={label === '推理模型' ? workerStatus.pose_backend : undefined}>{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}
