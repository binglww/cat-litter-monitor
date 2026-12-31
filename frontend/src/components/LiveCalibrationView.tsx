import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Camera, ChevronDown, Pause, Play, RotateCcw, Save } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { fetchJson } from '@/lib/api'
import { buildGridOverlay } from '@/lib/homography'
import type { CalibrationConfig, WorkerStatus } from '@/lib/types'

interface LiveCalibrationViewProps {
  calibration: CalibrationConfig
  workerStatus: WorkerStatus
  children: ReactNode
  onSaved: (next: CalibrationConfig) => void
}

const CORNER_NAMES = ['左上', '右上', '右下', '左下']

export function LiveCalibrationView({
  calibration,
  workerStatus,
  onSaved,
  children,
}: LiveCalibrationViewProps) {
  const [draft, setDraft] = useState<CalibrationConfig>(calibration)
  const [dirty, setDirty] = useState(false)
  const [previewMode, setPreviewMode] = useState<'overlay' | 'raw'>('raw')
  const [autoRefresh, setAutoRefresh] = useState(true)
  const [previewTs, setPreviewTs] = useState(() => Date.now())
  const [previewMissing, setPreviewMissing] = useState(false)
  const [capturing, setCapturing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [draggingIdx, setDraggingIdx] = useState<number>(-1)
  const [nextCornerIdx, setNextCornerIdx] = useState<number>(0)

  const imgRef = useRef<HTMLImageElement | null>(null)
  const wrapRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!dirty) setDraft(calibration)
  }, [calibration, dirty])

  const previewUrl = useMemo(() => {
    if (autoRefresh) {
      const ov = previewMode === 'overlay' ? '1' : '0'
      return `/api/preview/stream.mjpg?overlay=${ov}&fps=4&t=${previewTs}`
    }
    const endpoint = previewMode === 'raw' ? '/api/preview/raw.jpg' : '/api/preview/latest.jpg'
    return `${endpoint}?t=${previewTs}`
  }, [autoRefresh, previewMode, previewTs])

  useEffect(() => {
    const image = imgRef.current!
    image.src = previewUrl
    return () => image.removeAttribute('src')
  }, [previewUrl])

  const { geometry: gridOverlay } = useMemo(
    () => buildGridOverlay(draft.box_corners),
    [draft.box_corners]
  )

  function eventToImageCoords(e: React.PointerEvent): [number, number] | null {
    if (!imgRef.current || previewMissing) return null
    const rect = imgRef.current.getBoundingClientRect()
    if (!rect.width || !rect.height) return null
    const rawX = ((e.clientX - rect.left) / rect.width) * draft.frame_width
    const rawY = ((e.clientY - rect.top) / rect.height) * draft.frame_height
    return [
      Math.max(0, Math.min(draft.frame_width, Math.round(rawX))),
      Math.max(0, Math.min(draft.frame_height, Math.round(rawY))),
    ]
  }

  function handleImgLoad(e: React.SyntheticEvent<HTMLImageElement>) {
    setPreviewMissing(false)
    const nw = e.currentTarget.naturalWidth
    const nh = e.currentTarget.naturalHeight
    if (nw && nh && (nw !== draft.frame_width || nh !== draft.frame_height)) {
      const sx = nw / Math.max(1, draft.frame_width)
      const sy = nh / Math.max(1, draft.frame_height)
      setDraft((prev) => ({
        ...prev,
        frame_width: nw,
        frame_height: nh,
        box_corners: prev.box_corners.map(([x, y]) => [
          Math.round(x * sx),
          Math.round(y * sy),
        ]) as [number, number][],
      }))
    }
  }

  function startCornerDrag(idx: number, e: React.PointerEvent) {
    e.preventDefault()
    e.stopPropagation()
    setDraggingIdx(idx)
    setNextCornerIdx((idx + 1) % 4)
    try {
      wrapRef.current?.setPointerCapture(e.pointerId)
    } catch {
      // ignore
    }
  }

  function handleStagePointerDown(e: React.PointerEvent<HTMLDivElement>) {
    e.preventDefault()
    const pt = eventToImageCoords(e)
    if (!pt) return

    let nearestIdx = -1
    let nearestDist = 24
    for (let i = 0; i < draft.box_corners.length; i++) {
      const [cx, cy] = draft.box_corners[i]
      const d = Math.hypot(pt[0] - cx, pt[1] - cy)
      if (d <= nearestDist) {
        nearestDist = d
        nearestIdx = i
      }
    }

    if (nearestIdx !== -1) {
      setDraggingIdx(nearestIdx)
    } else {
      const idx = nextCornerIdx
      setDraft((prev) => {
        const nextCorners = [...prev.box_corners] as [number, number][]
        nextCorners[idx] = pt
        return { ...prev, box_corners: nextCorners }
      })
      setDraggingIdx(idx)
      setNextCornerIdx((idx + 1) % 4)
      setDirty(true)
    }

    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // ignore
    }
  }

  function handleStagePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (draggingIdx < 0) return
    e.preventDefault()
    const pt = eventToImageCoords(e)
    if (!pt) return
    setDraft((prev) => {
      const nextCorners = [...prev.box_corners] as [number, number][]
      nextCorners[draggingIdx] = pt
      return { ...prev, box_corners: nextCorners }
    })
    setDirty(true)
  }

  function handleStagePointerUp(e: React.PointerEvent<HTMLDivElement>) {
    if (draggingIdx < 0) return
    setDraggingIdx(-1)
    try {
      e.currentTarget.releasePointerCapture(e.pointerId)
    } catch {
      // ignore
    }
  }

  function handleResetCorners() {
    const w = draft.frame_width
    const h = draft.frame_height
    setDraft((prev) => ({
      ...prev,
      box_corners: [
        [Math.round(w * 0.17), Math.round(h * 0.12)],
        [Math.round(w * 0.83), Math.round(h * 0.12)],
        [Math.round(w * 0.83), Math.round(h * 0.88)],
        [Math.round(w * 0.17), Math.round(h * 0.88)],
      ],
    }))
    setNextCornerIdx(0)
    setDirty(true)
  }

  async function handleCaptureOnce() {
    setCapturing(true)
    try {
      await fetchJson('/api/preview/capture-once', { method: 'POST' })
      setPreviewMissing(false)
      setPreviewTs(Date.now())
      toast.success('已抓取最新画面')
    } catch (err) {
      toast.error(`抓帧失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setCapturing(false)
    }
  }

  async function handleSave() {
    setSaving(true)
    try {
      const saved = await fetchJson<CalibrationConfig>('/api/calibration', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          box_corners: draft.box_corners,
          frame_width: draft.frame_width,
          frame_height: draft.frame_height,
          drop_lambda: draft.drop_lambda,
          parallax_kappa: draft.parallax_kappa,
        }),
      })
      setDirty(false)
      onSaved(saved)
      toast.success('校准已保存')
    } catch (err) {
      toast.error(`保存失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="grid gap-y-5 lg:grid-cols-[1.9fr_minmax(330px,1fr)] lg:grid-rows-[auto_1fr] lg:gap-x-9 lg:gap-y-6">
      <div className="lg:col-start-2 lg:row-start-1">{children}</div>

      <div className="min-w-0 lg:col-start-1 lg:row-start-1 lg:row-span-2 lg:border-r lg:border-black/[0.08] lg:pr-9">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-ui-heading">校准画面</h3>
          <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
            <SegmentedControl
              layoutId="cal-preview-mode"
              className="mr-auto sm:mr-2"
              options={[
                { value: 'raw', label: '原画' },
                { value: 'overlay', label: '识别叠加' },
              ]}
              value={previewMode}
              onChange={(val) => {
                setPreviewMode(val)
                setPreviewTs(Date.now())
              }}
            />
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                setAutoRefresh((v) => !v)
                setPreviewTs(Date.now())
              }}
            >
              {autoRefresh ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              <span>{autoRefresh ? '暂停' : '继续'}</span>
            </Button>
            <Button variant="secondary" size="sm" onClick={handleCaptureOnce} disabled={capturing}>
              <Camera className="h-3.5 w-3.5" />
              <span>抓帧</span>
            </Button>
          </div>
        </div>

        <div
          ref={wrapRef}
          onPointerDown={handleStagePointerDown}
          onPointerMove={handleStagePointerMove}
          onPointerUp={handleStagePointerUp}
          onPointerCancel={handleStagePointerUp}
          onDragStart={(e) => e.preventDefault()}
          className="relative aspect-[4/3] w-full overflow-hidden rounded-[6px] bg-[#141413] select-none touch-none"
        >
          <img
            ref={imgRef}
            alt="校准画面"
            draggable={false}
            onLoad={handleImgLoad}
            onError={() => setPreviewMissing(true)}
            className="block h-full w-full object-fill pointer-events-none"
          />

          {(previewMissing || workerStatus.camera_status === 'unconfigured') && (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#f3f3f0] p-6 text-center text-ui-sm text-[#686862]">
              {workerStatus.camera_status === 'unconfigured' ? '请先配置 RTSP 地址' : '暂无画面，请点击「抓帧」'}
            </div>
          )}

          {!previewMissing && (
            <svg
              className="absolute inset-0 h-full w-full"
              viewBox={`0 0 ${draft.frame_width} ${draft.frame_height}`}
              preserveAspectRatio="none"
            >
              <polygon
                points={gridOverlay.outerPoints}
                fill="rgba(255, 149, 0, 0.14)"
                stroke="#ffffff"
                strokeWidth={2.2}
              />
              {gridOverlay.innerLines.map((ln, idx) => (
                <line
                  key={idx}
                  x1={ln.x1}
                  y1={ln.y1}
                  x2={ln.x2}
                  y2={ln.y2}
                  stroke="rgba(255, 255, 255, 0.65)"
                  strokeWidth={1.3}
                />
              ))}
            </svg>
          )}
          {!previewMissing && draft.box_corners.map(([x, y], idx) => (
            <span
              key={idx}
              className="absolute grid size-11 -translate-x-1/2 -translate-y-1/2 place-items-center cursor-grab active:cursor-grabbing"
              style={{ left: `${x / draft.frame_width * 100}%`, top: `${y / draft.frame_height * 100}%` }}
              onPointerDown={(e) => startCornerDrag(idx, e)}
            >
              <span className={`rounded-full border-2 border-white bg-[#ff9500] ${draggingIdx === idx ? 'size-6' : 'size-4 lg:size-5'}`} />
              <span
                className="absolute whitespace-nowrap font-semibold text-ui-sm text-white [-webkit-text-stroke:3px_#121212] [paint-order:stroke]"
                style={{ left: x > draft.frame_width * 0.85 ? -18 : 32, top: y < 48 ? 26 : -2 }}
              >
                {CORNER_NAMES[idx]}
              </span>
            </span>
          ))}
        </div>
        <div className="mt-2.5 flex flex-wrap justify-between gap-1 text-ui-sm text-[#686862] tabular">
          <span>实时帧率 {workerStatus.fps} FPS</span>
          <span>盆内画面变动 {(workerStatus.motion_ratio * 100).toFixed(1)}%</span>
        </div>
      </div>

      <div className="lg:col-start-2">
        <h3 className="hidden text-ui-heading lg:block">四角校准</h3>
        <p className="text-ui-sm text-[#686862] lg:mt-2">拖动画面中的四个角点，对齐砂盆四角。</p>
        <div className="flex items-center gap-2 mt-4 [&>button]:h-10 lg:[&>button]:h-9">
          <Button onClick={handleSave} disabled={saving} className="flex-1">
            <Save className="h-4 w-4" />
            <span>{saving ? '保存中...' : '保存校准'}</span>
          </Button>
          <Button variant="secondary" onClick={handleResetCorners} aria-label="重置角点">
            <RotateCcw className="h-4 w-4" />
          </Button>
        </div>

        <details className="group mt-5 space-y-4 border-t border-black/[0.08]">
          <summary className="flex cursor-pointer list-none items-center justify-between pt-5 text-ui-body text-[#686862] [&::-webkit-details-marker]:hidden">
            高级参数与角点坐标
            <ChevronDown className="size-4 transition-transform duration-150 group-open:rotate-180" />
          </summary>
          <div>
            <label className="block text-ui-sm text-[#686862] mb-1.5" htmlFor="drop-lambda">
              落点插值系数 λ
            </label>
            <Input
              id="drop-lambda"
              className="tabular"
              type="number"
              step="0.05"
              min="0"
              max="1.2"
              value={draft.drop_lambda}
              onChange={(e) => {
                setDraft((prev) => ({ ...prev, drop_lambda: Number(e.target.value) }))
                setDirty(true)
              }}
            />
          </div>

          <div>
            <label className="block text-ui-sm text-[#686862] mb-1.5" htmlFor="parallax-kappa">
              视差补偿系数 κ
            </label>
            <Input
              id="parallax-kappa"
              className="tabular"
              type="number"
              step="0.01"
              min="0"
              max="0.35"
              value={draft.parallax_kappa}
              onChange={(e) => {
                setDraft((prev) => ({ ...prev, parallax_kappa: Number(e.target.value) }))
                setDirty(true)
              }}
            />
          </div>

          <div className="divide-y divide-black/[0.08] border-y border-black/[0.08]">
            {draft.box_corners.map((pt, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between py-2 text-ui-sm tabular"
              >
                <span className="text-[#686862]">{CORNER_NAMES[idx]}角点</span>
                <span className="font-medium text-[#1d1d1f]">
                  {Math.round(pt[0])}, {Math.round(pt[1])}
                </span>
              </div>
            ))}
          </div>

        </details>
      </div>
    </div>
  )
}
