import { useEffect, useState, type FormEvent } from 'react'
import { toast } from 'sonner'
import { fetchJson, saveBoxRuler } from '@/lib/api'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { ChevronDown } from 'lucide-react'
import { MonitoringForm, type MonitoringGroup, type MonitoringSettings } from '@/components/MonitoringForm'
import { PushSettings } from '@/components/PushSettings'
import { SecurityView } from '@/components/SecurityView'
import { CameraSettings } from '@/components/CameraSettings'
import { LiveCalibrationView } from '@/components/LiveCalibrationView'
import { ClipsArchiveView } from '@/components/ClipsArchiveView'
import { KeypointAnnotatorView } from '@/components/KeypointAnnotatorView'
import { PoopAnnotatorView } from '@/components/PoopAnnotatorView'
import { formatShortTime, type EntranceSide } from '@/lib/homography'
import type {
  AlertRecord,
  BoxRuler,
  CalibrationConfig,
  DashboardSummary,
  MotionClip,
  WorkerStatus,
} from '@/lib/types'

const entrances: { value: EntranceSide; label: string }[] = [
  { value: 'none', label: '不显示' },
  { value: 'top', label: '上方' },
  { value: 'bottom', label: '下方' },
  { value: 'left', label: '左侧' },
  { value: 'right', label: '右侧' },
]

export type SettingsSubTab = 'basic' | 'system' | 'recording' | 'rules' | 'push' | 'security' | 'devtools'

interface BasicSettings {
  site_name: string
  address: string | null
}

interface SettingsViewProps {
  authEnabled: boolean
  onSiteNameSaved: (name: string) => void
  initialSection?: SettingsSubTab
  calibration: CalibrationConfig
  workerStatus: WorkerStatus
  summary: DashboardSummary
  alerts: AlertRecord[]
  clips: MotionClip[]
  onRulerSaved: (ruler: BoxRuler) => void
  onCalibrationSaved: (next: CalibrationConfig) => void
  onAckAlert: (id: number) => void
}

export function SettingsView({
  authEnabled,
  onSiteNameSaved,
  initialSection = authEnabled ? 'basic' : 'system',
  calibration,
  workerStatus,
  summary,
  alerts,
  clips,
  onRulerSaved,
  onCalibrationSaved,
  onAckAlert,
}: SettingsViewProps) {
  const [section, setSection] = useState<SettingsSubTab>(initialSection)
  const [monitoring, setMonitoring] = useState<MonitoringSettings>()
  const [monitorError, setMonitorError] = useState(false)
  const [basic, setBasic] = useState<BasicSettings>()
  const [basicDraft, setBasicDraft] = useState<Partial<BasicSettings>>({})
  const [basicError, setBasicError] = useState('')
  const [savingBasic, setSavingBasic] = useState(false)
  const address = basic?.address
  const nameInput = basicDraft.site_name ?? basic?.site_name ?? ''
  const addressInput = basicDraft.address ?? address ?? ''
  const changed = nameInput.trim() !== basic?.site_name || addressInput.trim() !== (address ?? '')

  useEffect(() => {
    if (!authEnabled) return
    fetchJson<MonitoringSettings>('/api/system/monitoring')
      .then(setMonitoring)
      .catch(() => setMonitorError(true))
    fetchJson<BasicSettings>('/api/system/settings')
      .then(setBasic)
      .catch(() => setBasicError('读取基础配置失败，请刷新重试。'))
  }, [authEnabled])

  async function saveBasic(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSavingBasic(true)
    setBasicError('')
    try {
      const saved = await fetchJson<BasicSettings>('/api/system/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ site_name: nameInput.trim(), address: addressInput.trim() || null }),
      })
      setBasic(saved)
      setBasicDraft({})
      onSiteNameSaved(saved.site_name)
      toast.success('基础配置已保存')
    } catch (error) {
      setBasicError(error instanceof Error && error.message.startsWith('[')
        ? '请填写完整的 HTTP 或 HTTPS 地址，去掉账号、密码、查询参数和锚点。'
        : '基础配置保存失败，请重试。')
    } finally {
      setSavingBasic(false)
    }
  }

  function monitoringForm(group: MonitoringGroup) {
    if (!authEnabled) return <p className="text-ui-sm text-[#686862]">请先开启登录鉴权，再修改监测配置。</p>
    if (!monitoring) return <p className="text-ui-sm text-[#686862]">{monitorError ? '读取配置失败，请刷新重试。' : '读取中…'}</p>
    return <MonitoringForm key={group} group={group} settings={monitoring} onSaved={setMonitoring} />
  }

  const [devSub, setDevSub] = useState<'poop' | 'annotate' | 'clips' | 'training'>('poop')
  const [editingSize, setEditingSize] = useState(false)
  const [draft, setDraft] = useState<{ width?: string; depth?: string; side?: EntranceSide }>({})
  const [saving, setSaving] = useState(false)
  const ruler = summary.box_ruler
  const width = draft.width ?? ruler?.width_cm ?? ''
  const depth = draft.depth ?? ruler?.depth_cm ?? ''
  const side = draft.side ?? ruler?.entrance_side

  async function handleSaveRuler(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSaving(true)
    try {
      const saved = await saveBoxRuler({
        width_cm: Number(width),
        depth_cm: Number(depth),
        entrance_side: side ?? 'none',
      })
      onRulerSaved(saved)
      setDraft({})
      setEditingSize(false)
      toast.success('砂盆标尺已保存')
    } catch {
      toast.error('标尺保存失败，请重试。')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="py-5 space-y-6 lg:space-y-9">
      <SegmentedControl<SettingsSubTab>
        layoutId="settings-sub-nav"
        size="md"
        className="max-md:w-full max-md:grid max-md:grid-cols-4 max-md:[&>button]:justify-center max-md:gap-x-1 max-md:gap-y-2 max-sm:[&>button]:text-[13px] md:gap-7 [&>button]:pt-1.5 [&>button]:pb-3 [&>button[aria-selected=false]]:text-[#686862]"
        options={[
          { value: 'basic', label: '基础配置' },
          { value: 'system', label: '砂盆与设备' },
          { value: 'recording', label: '录像与存储' },
          { value: 'rules', label: '告警规则' },
          { value: 'push', label: '通知推送' },
          { value: 'security', label: '安全与接口' },
          { value: 'devtools', label: '训练工具' },
        ]}
        value={section}
        onChange={setSection}
      />

      {section === 'basic' && (authEnabled ? (
        <form onSubmit={saveBasic} className="grid max-w-xl gap-7">
          <div className="grid gap-3">
            <label htmlFor="site-name" className="text-ui-heading">站点名称</label>
            <Input id="site-name" required maxLength={32} autoComplete="off" disabled={!basic || savingBasic}
              value={nameInput} className="text-ui-body"
              onChange={(e) => setBasicDraft({ ...basicDraft, site_name: e.target.value })} />
            <p className="text-ui-sm leading-relaxed text-[#686862]">用于登录页、页面顶栏、浏览器标签页、测试通知标题和 Bark 消息分组。</p>
          </div>
          <div className="grid gap-3">
            <div className="flex items-center justify-between">
              <label htmlFor="system-address" className="text-ui-heading">系统地址</label>
              <Button type="button" variant="ghost" className="-my-1 px-0" disabled={!basic || savingBasic}
                onClick={() => { setBasicDraft({ ...basicDraft, address: location.origin }); setBasicError('') }}>
                使用当前站点
              </Button>
            </div>
            <Input id="system-address" type="url" autoComplete="off" placeholder="https://…"
              disabled={!basic || savingBasic} value={addressInput} className="text-ui-body tabular"
              onChange={(e) => { setBasicDraft({ ...basicDraft, address: e.target.value }); setBasicError('') }} />
            <p className="text-ui-sm leading-relaxed text-[#686862]">
              请填写手机可访问的地址。留空后，通知将不再附带详情链接和 Bark 缩略图。
            </p>
            {basicError && <p role="alert" className="text-ui-sm text-[#bb392b]">{basicError}</p>}
          </div>
          <Button type="submit" className="min-w-22 justify-self-start"
            disabled={!basic || savingBasic || !nameInput.trim() || !changed}>
            {savingBasic ? '保存中…' : '保存'}
          </Button>
        </form>
      ) : <p className="text-ui-sm text-[#686862]">请先开启登录鉴权，再修改基础配置。</p>)}

      {section === 'system' && (
        <div className="space-y-6">
          <CameraSettings authEnabled={authEnabled} summary={summary} workerStatus={workerStatus} />
          {authEnabled && (
            <details className="group border-b border-black/[0.08] pb-5">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-3 text-ui-body [&::-webkit-details-marker]:hidden">
                采样帧率与行为识别
                <ChevronDown className="size-4 transition-transform group-open:rotate-180" />
              </summary>
              <div className="mt-6">{monitoringForm('device')}</div>
            </details>
          )}
          {alerts.length > 0 && (
            <details className="divide-y divide-black/[0.08] border-b border-black/[0.08]">
              <summary className="cursor-pointer pb-4 text-ui-body font-medium tabular">
                未读告警（{alerts.length}）
              </summary>
              {alerts.map((al) => (
                <div
                  key={al.id}
                  className="flex items-center justify-between gap-3 py-3.5 text-ui-sm"
                >
                  <span className="min-w-0 break-words">
                    {al.message}{' '}
                    <span className="block mt-1 text-[#686862] tabular">{formatShortTime(al.created_at)}</span>
                  </span>
                  <Button variant="outline" size="sm" onClick={() => onAckAlert(al.id)}>
                    已知晓
                  </Button>
                </div>
              ))}
            </details>
          )}
          <LiveCalibrationView
            calibration={calibration}
            workerStatus={workerStatus}
            onSaved={onCalibrationSaved}
          >
            <section className="border-b border-black/[0.08] pb-4 lg:pb-6">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-ui-heading">砂盆标尺</h3>
                {ruler && !editingSize && (
                  <span className="mr-auto text-ui-sm text-[#686862] tabular lg:hidden">
                    {ruler.width_cm} × {ruler.depth_cm} cm · {ruler.entrance_side === 'none'
                      ? '不显示入口'
                      : entrances.find((item) => item.value === ruler.entrance_side)?.label + '入口'}
                  </span>
                )}
                <button
                  type="button"
                  className="py-2 pl-2 text-ui-sm font-medium cursor-pointer lg:hidden"
                  aria-expanded={editingSize}
                  onClick={() => setEditingSize(!editingSize)}
                >
                  {editingSize ? '收起' : '编辑'}
                </button>
              </div>
              <form onSubmit={handleSaveRuler} className={editingSize ? 'block' : 'hidden lg:block'}>
                <fieldset disabled={saving} className="min-w-0">
                  <div className="mt-5 grid grid-cols-2 gap-4 text-ui-sm text-[#686862] tabular">
                    <label>横向长度 (cm)
                      <Input type="number" required min={30} max={150} value={width}
                        onChange={(e) => setDraft({ ...draft, width: e.target.value })} />
                    </label>
                    <label>纵向长度 (cm)
                      <Input type="number" required min={30} max={150} value={depth}
                        onChange={(e) => setDraft({ ...draft, depth: e.target.value })} />
                    </label>
                  </div>
                  <div className="mt-5 mb-2.5 text-ui-sm text-[#686862]">入口方位</div>
                  <SegmentedControl
                    layoutId="settings-entrance-side"
                    options={entrances}
                    value={side}
                    onChange={(side) => setDraft({ ...draft, side })}
                    className="gap-5"
                  />
                  <Button type="submit" variant="outline" className="mt-5 w-full">
                    {saving ? '保存中…' : '保存标尺'}
                  </Button>
                </fieldset>
              </form>
            </section>
          </LiveCalibrationView>
        </div>
      )}

      {(section === 'recording' || section === 'rules') && monitoringForm(section)}

      {section === 'push' && <PushSettings authEnabled={authEnabled} address={address}
        offlineSeconds={monitoring?.camera_offline_alert_sec} />}

      {section === 'security' && <SecurityView enabled={authEnabled} address={address} />}

      {section === 'devtools' && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <SegmentedControl<'poop' | 'annotate' | 'clips' | 'training'>
              layoutId="devtools-sub"
              options={[
                { value: 'poop', label: '便便框标注' },
                { value: 'annotate', label: '6 关键点标注' },
                { value: 'clips', label: '采集录像', count: clips.length },
                { value: 'training', label: '自动抽帧' },
              ]}
              value={devSub}
              onChange={setDevSub}
            />
            <span className="text-ui-sm text-[#73736e] tabular">
              样本帧 {summary.total_dataset_frames} 张
            </span>
          </div>

          {devSub === 'poop' ? (
            <PoopAnnotatorView active={section === 'devtools' && devSub === 'poop'} />
          ) : devSub === 'annotate' ? (
            <KeypointAnnotatorView active={section === 'devtools' && devSub === 'annotate'} />
          ) : devSub === 'clips' ? (
            <ClipsArchiveView clips={clips} />
          ) : monitoringForm('training')}
        </div>
      )}
    </div>
  )
}
