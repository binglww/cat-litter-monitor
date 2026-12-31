import { useEffect, useState, type FormEvent } from 'react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { fetchJson } from '@/lib/api'

export interface MonitoringSettings {
  record_clips: boolean
  motion_area_ratio: number
  preroll_seconds: number
  postroll_seconds: number
  max_clip_seconds: number
  clip_retention_days: number
  snapshot_retention_days: number
  health_log_retention_days: number
  frequent_visit_window_min: number
  frequent_visit_threshold: number
  no_elim_alert_hours: number
  camera_offline_alert_sec: number
  camera_health_interval_sec: number
  idle_fps: number
  active_fps: number
  enter_confirm_sec: number
  squat_confirm_sec: number
  exit_grace_sec: number
  stillness_std_max: number
  spine_compression_ratio: number
  anterior_flow_dig_threshold: number
  auto_extract_dataset_frames: boolean
  dataset_sample_interval_sec: number
  pose_backend: 'onnx_pose' | 'yolo_cat' | 'ncnn_pose' | 'contour'
  model_path: string
  cat_conf_thres: number
}

interface PoseModelOption {
  name: string
  path: string
  size_mb: number
}

type NumericKey = Exclude<
  keyof MonitoringSettings,
  'record_clips' | 'auto_extract_dataset_frames' | 'pose_backend' | 'model_path'
>
export type MonitoringGroup = 'recording' | 'rules' | 'device' | 'training'

interface Props {
  group: MonitoringGroup
  settings: MonitoringSettings
  onSaved: (settings: MonitoringSettings) => void
}

const fields = 'grid grid-cols-2 gap-x-6 gap-y-5'
const label = 'text-ui-sm leading-relaxed text-[#686862]'
const columns = 'grid items-start gap-7 lg:grid-cols-2 lg:gap-16'
const secondColumn = 'space-y-4 max-lg:border-t max-lg:border-black/[0.08] max-lg:pt-6'

export function MonitoringForm({ group, settings, onSaved }: Props) {
  const [draft, setDraft] = useState<Partial<MonitoringSettings>>({})
  const [models, setModels] = useState<PoseModelOption[]>([])
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const values = { ...settings, ...draft }
  const changed = (Object.keys(draft) as (keyof MonitoringSettings)[]).filter(key => values[key] !== settings[key])
  const shorter = changed.some(key => key.endsWith('_retention_days') && values[key] < settings[key])

  useEffect(() => {
    if (group !== 'device') return
    fetchJson<{ pose_models: PoseModelOption[] }>('/api/system/models')
      .then(res => setModels(res.pose_models))
      .catch(() => {})
  }, [group])

  function edit(update: Partial<MonitoringSettings>) {
    setDraft({ ...draft, ...update })
    setError('')
  }

  function field(key: NumericKey, title: string, unit: string, min: number, max?: number, integer = false) {
    const percent = unit === '%'
    const value = values[key]
    return (
      <label className={label}>
        {title}
        <span className="relative mt-1 block">
          <Input type="number" required min={min} max={max} step={integer ? 1 : 'any'} name={key}
            className={`text-ui-body text-[#121212] tabular [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none ${unit.length > 1 ? 'pr-10' : 'pr-5'}`}
            value={Number.isNaN(value) ? '' : percent ? Number((value * 100).toFixed(8)) : value}
            onChange={e => {
              const next = e.target.valueAsNumber
              edit({ [key]: percent ? Number((next / 100).toFixed(10)) : next })
            }} />
          <span className="pointer-events-none absolute right-0 top-1/2 -translate-y-1/2">{unit}</span>
        </span>
      </label>
    )
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSaving(true)
    try {
      const saved = await fetchJson<MonitoringSettings>('/api/system/monitoring', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(Object.fromEntries(changed.map(key => [key, values[key]]))),
      })
      onSaved(saved)
      setDraft({})
      toast.success('设置已保存')
    } catch (err) {
      setError(err instanceof Error && !err.message.startsWith('HTTP') ? err.message : '保存失败，请重试。')
    } finally {
      setSaving(false)
    }
  }

  return (
    <form onSubmit={save} className={group === 'training' ? 'max-w-xl' : 'max-lg:max-w-xl'}>
      <fieldset className="min-w-0 space-y-7 text-ui-body" disabled={saving}>
        {group === 'recording' && (
          <div className={columns}>
            <section className="space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-ui-heading">录像设置</h3>
                <div className="-my-2">
                  <Switch label="自动录像" checked={values.record_clips} onChange={record_clips => edit({ record_clips })} />
                </div>
              </div>
              {!values.record_clips && <p className={label}>关闭后仍会识别如厕事件并保存快照，录像和自动抽帧暂停。</p>}
              <div className={fields}>
                {field('preroll_seconds', '预录时长', '秒', 0, 60)}
                {field('postroll_seconds', '延录时长', '秒', 0)}
                {field('max_clip_seconds', '单段最长时长', '秒', 0.01)}
                {field('motion_area_ratio', '运动触发面积占比', '%', 0.001, 100)}
              </div>
              <p className={label}>触发面积占比越低，对画面变化越敏感。录像参数在当前录像结束后生效。</p>
            </section>
            <section className={secondColumn}>
              <h3 className="text-ui-heading">保留时间</h3>
              <div className="grid grid-cols-3 gap-3 sm:gap-4 lg:grid-cols-2 lg:gap-x-6 lg:gap-y-5">
                {field('clip_retention_days', '录像', '天', 1, 36500, true)}
                {field('snapshot_retention_days', '快照', '天', 1, 36500, true)}
                {field('health_log_retention_days', '设备日志', '天', 1, 36500, true)}
              </div>
              <p className={label}>系统每小时清理过期文件和设备日志。如厕记录和训练图片不受影响。</p>
              {shorter && <p role="status" className="text-ui-sm text-[#bb392b]">保存后，下次清理将永久删除超过新期限的文件或日志。</p>}
            </section>
          </div>
        )}
        {group === 'rules' && (
          <div className={columns}>
            <section className="space-y-4">
              <h3 className="text-ui-heading">如厕行为</h3>
              <div className={fields}>
                {field('frequent_visit_window_min', '进盆统计时长', '分钟', 1, 525600, true)}
                {field('frequent_visit_threshold', '频繁进盆触发次数', '次', 2, undefined, true)}
              </div>
              <p className={label}>统计时段内的进盆次数达到设定值时提醒，包含进盆后未排泄的情况。</p>
              <div className={fields}>{field('no_elim_alert_hours', '未检测到排泄时长', '小时', 0.1, 8760)}</div>
              <p className={label}>从上次确认排泄开始计时。过去 24 小时在线率低于 90% 时，改为提醒监测数据不完整。</p>
            </section>
            <section className={secondColumn}>
              <h3 className="text-ui-heading">摄像头</h3>
              <div className={fields}>{field('camera_offline_alert_sec', '连续离线时长', '秒', 1, 86400, true)}</div>
              <p className={label}>离线达到设定时长后告警，重连成功后发送恢复提醒。</p>
              <div className={fields}>{field('camera_health_interval_sec', '状态记录间隔', '秒', 1)}</div>
              <p className={label}>系统按此间隔记录摄像头状态并统计在线率。接收渠道在「通知推送」中设置。</p>
            </section>
          </div>
        )}
        {group === 'device' && (
          <div className={columns}>
            <section className="space-y-4">
              <h3 className="hidden text-ui-heading lg:block">采样帧率</h3>
              <div className={fields}>
                {field('idle_fps', '空闲采样帧率', 'FPS', 0.5, 60)}
                {field('active_fps', '活动采样帧率', 'FPS', 1, 60)}
              </div>
              <p className={label}>采样帧率控制每秒处理的画面数，不改变摄像头输出帧率。</p>
              <div className="border-t border-black/[0.08] pt-5 space-y-4">
                <h3 className="text-ui-heading">姿态识别模型</h3>
                <div className={fields}>
                  <label className={label}>
                    模型文件
                    <select
                      value={values.model_path}
                      onChange={e => edit({ model_path: e.target.value })}
                      className="mt-1 block h-9 w-full rounded-[6px] border border-black/[0.14] bg-transparent px-2.5 text-ui-body text-[#121212] focus:outline-none focus:border-[#121212]"
                    >
                      {!models.some(m => m.path === values.model_path) && values.model_path && (
                        <option value={values.model_path}>{values.model_path}</option>
                      )}
                      {models.map(m => (
                        <option key={m.path} value={m.path}>
                          {m.name} ({m.size_mb} MB)
                        </option>
                      ))}
                    </select>
                  </label>
                  {field('cat_conf_thres', '猫咪检测阈值', '%', 10, 95)}
                </div>
                <p className={label}>切换后将在空闲时自动热加载新模型，无需修改 .env 或重启服务。</p>
              </div>
            </section>
            <details className={secondColumn}>
              <summary className="cursor-pointer font-medium lg:text-ui-heading">高级行为识别参数</summary>
              <div className={fields}>
                {field('enter_confirm_sec', '进盆确认时间', '秒', 0.01)}
                {field('squat_confirm_sec', '蹲姿确认时间', '秒', 0.01)}
                {field('exit_grace_sec', '离盆宽限时间', '秒', 0)}
                {field('stillness_std_max', '静止判定阈值', '', 0.0001)}
                {field('spine_compression_ratio', '脊柱压缩比例', '%', 0.01, 100)}
                {field('anterior_flow_dig_threshold', '刨砂动作阈值', '', 0.001)}
              </div>
              <p className={label}>这些参数影响行为识别结果，当前进盆事件结束后生效。</p>
            </details>
          </div>
        )}
        {group === 'training' && (
          <section className="space-y-4">
            <Switch label="自动提取训练图片" checked={values.auto_extract_dataset_frames}
              onChange={auto_extract_dataset_frames => edit({ auto_extract_dataset_frames })} />
            <div className={fields}>{field('dataset_sample_interval_sec', '最小抽帧间隔', '秒', 0.01)}</div>
            <p className={label}>{values.record_clips ? '仅在录像中检测到运动或猫咪时抽帧，自动跳过相似画面。' : '自动录像已关闭。请先在「录像与存储」开启自动录像，抽帧才会生效。'}</p>
          </section>
        )}
        {error && <p role="alert" className="text-ui-sm text-[#bb392b]">{error}</p>}
        <Button type="submit" className="min-w-22" disabled={saving || changed.length === 0}>{saving ? '保存中…' : '保存'}</Button>
      </fieldset>
    </form>
  )
}
