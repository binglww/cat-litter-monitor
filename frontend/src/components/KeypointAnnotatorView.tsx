import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft,
  ArrowLeftRight,
  ArrowRight,
  Ban,
  Check,
  Crosshair,
  Download,
  Maximize,
  SkipForward,
} from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { SegmentedControl, type SegmentedOption } from '@/components/ui/segmented-control'
import { fetchJson } from '@/lib/api'
import type { AnnotationCounts, AnnotationItem, AnnotationStatus } from '@/lib/types'
import { cn } from '@/lib/utils'

interface KeypointAnnotatorViewProps {
  active: boolean
}

type FilterMode = 'prelabeled' | 'all' | 'verified' | 'negative' | 'skipped'

const KP_META = [
  { key: 'head_center', label: '头心 head', color: '#eab308', core: false },
  { key: 'neck_shoulder', label: '颈肩 shoulder', color: '#22c55e', core: false },
  { key: 'spine_mid', label: '背部中点 spine', color: '#84cc16', core: false },
  { key: 'hip_center', label: '臀部 hip', color: '#f97316', core: true },
  { key: 'tail_base', label: '尾根 tail_base', color: '#ef4444', core: true },
  { key: 'tail_mid', label: '尾中 tail_mid', color: '#fb7185', core: false },
] as const

type DragState =
  | { type: 'kpt'; idx: number }
  | { type: 'bbox'; corner: 'tl' | 'tr' | 'br' | 'bl' }
  | null

function sourceLabel(s?: string): string {
  if (!s) return '未知来源'
  const map: Record<string, string> = {
    onnx_pose_v0: '姿态模型预标',
    onnx_pose_v1: 'V1 姿态模型预标',
    yolo_cat: '检测 + 轮廓预标',
    continuity_mask: '掩码连续预标',
    no_det: '未检出目标',
    auto_negative_clip: '自动负样本',
  }
  return map[s] || s
}

function annStatusLabel(s: AnnotationStatus): string {
  const map: Record<AnnotationStatus, string> = {
    prelabeled: '待核对',
    verified: '已确认',
    negative: '无猫负样本',
    skipped: '已跳过',
  }
  return map[s] || s
}

export function KeypointAnnotatorView({ active }: KeypointAnnotatorViewProps) {
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [items, setItems] = useState<AnnotationItem[]>([])
  const [counts, setCounts] = useState<AnnotationCounts>({
    total: 0,
    verified: 0,
    prelabeled: 0,
    negative: 0,
    skipped: 0,
    ready_for_train: 0,
  })
  const [filterMode, setFilterMode] = useState<FilterMode>('prelabeled')
  const [currentIndex, setCurrentIndex] = useState(0)

  const [draftBbox, setDraftBbox] = useState<[number, number, number, number] | null>(null)
  const [draftKpts, setDraftKpts] = useState<[number, number, number][]>([])
  const [reclickStep, setReclickStep] = useState<number | null>(null)
  const [dragState, setDragState] = useState<DragState>(null)

  const stageRef = useRef<HTMLDivElement | null>(null)

  const filteredItems = useMemo(() => {
    if (filterMode === 'all') return items
    return items.filter((it) => it.status === filterMode)
  }, [filterMode, items])

  const currentItem = filteredItems[currentIndex] || null
  const imgW = currentItem?.width || 640
  const imgH = currentItem?.height || 480

  const progressPct = useMemo(() => {
    const denom = Math.max(1, counts.total - counts.skipped)
    return Math.min(100, Math.round((counts.ready_for_train / denom) * 100))
  }, [counts])

  const canVerify = useMemo(() => {
    if (!draftBbox || draftKpts.length !== 6) return false
    return draftKpts.some((k) => k[2] > 0)
  }, [draftBbox, draftKpts])

  const loadDraftFromItem = useCallback((it: AnnotationItem | null) => {
    setReclickStep(null)
    setDragState(null)
    if (!it) {
      setDraftBbox(null)
      setDraftKpts([])
      return
    }
    setDraftBbox(it.bbox ? [...it.bbox] : null)
    setDraftKpts(it.keypoints ? it.keypoints.map((k) => [k[0], k[1], k[2]]) : [])
  }, [])

  useEffect(() => {
    loadDraftFromItem(currentItem)
  }, [currentItem, loadDraftFromItem])

  const fetchAnnotations = useCallback(async () => {
    setLoading(true)
    try {
      const data = await fetchJson<{ items: AnnotationItem[]; counts: AnnotationCounts }>(
        '/api/annotations'
      )
      setItems(data.items || [])
      if (data.counts) setCounts(data.counts)
    } catch (err) {
      toast.error(`加载标注清单失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (active && items.length === 0) {
      fetchAnnotations()
    }
  }, [active, items.length, fetchAnnotations])

  function clientToImageCoords(evt: React.PointerEvent | React.MouseEvent): [number, number] {
    const el = stageRef.current
    if (!el) return [0, 0]
    const rect = el.getBoundingClientRect()
    const rx = (evt.clientX - rect.left) / Math.max(1, rect.width)
    const ry = (evt.clientY - rect.top) / Math.max(1, rect.height)
    const x = Math.max(0, Math.min(imgW, rx * imgW))
    const y = Math.max(0, Math.min(imgH, ry * imgH))
    return [Math.round(x * 10) / 10, Math.round(y * 10) / 10]
  }

  const autoFitBbox = useCallback(
    (kptsSource?: [number, number, number][]) => {
      const target = kptsSource || draftKpts
      const vis = target.filter((k) => k[2] > 0)
      if (!vis.length) return
      const xs = vis.map((k) => k[0])
      const ys = vis.map((k) => k[1])
      const minX = Math.min(...xs)
      const maxX = Math.max(...xs)
      const minY = Math.min(...ys)
      const maxY = Math.max(...ys)
      const span = Math.max(40, Math.hypot(maxX - minX, maxY - minY))
      const pad = Math.max(24, span * 0.25)
      setDraftBbox([
        Math.max(0, Math.round((minX - pad) * 10) / 10),
        Math.max(0, Math.round((minY - pad) * 10) / 10),
        Math.min(imgW, Math.round((maxX + pad) * 10) / 10),
        Math.min(imgH, Math.round((maxY + pad) * 10) / 10),
      ])
    },
    [draftKpts, imgH, imgW]
  )

  const flipHeadTail = useCallback(() => {
    setDraftKpts((prev) => {
      if (prev.length !== 6) return prev
      return [...prev].reverse().map((k) => [k[0], k[1], k[2]])
    })
  }, [])

  const startReclick = useCallback(() => {
    setDraftKpts(Array.from({ length: 6 }, () => [0, 0, 0]))
    setReclickStep(0)
  }, [])

  const cancelReclick = useCallback(() => {
    setReclickStep(null)
    loadDraftFromItem(currentItem)
  }, [currentItem, loadDraftFromItem])

  function handleStageClick(evt: React.MouseEvent<HTMLDivElement>) {
    if (reclickStep === null) return
    const [x, y] = clientToImageCoords(evt)
    const nextKpts = draftKpts.map((k) => [...k] as [number, number, number])
    nextKpts[reclickStep] = [x, y, 2]
    setDraftKpts(nextKpts)
    if (reclickStep < 5) {
      setReclickStep(reclickStep + 1)
    } else {
      setReclickStep(null)
      if (!draftBbox) {
        autoFitBbox(nextKpts)
      }
    }
  }

  function handlePointerMove(evt: React.PointerEvent<HTMLDivElement>) {
    if (!dragState) return
    const [x, y] = clientToImageCoords(evt)
    if (dragState.type === 'kpt') {
      setDraftKpts((prev) => {
        if (!prev[dragState.idx]) return prev
        const copy = prev.map((k) => [...k] as [number, number, number])
        copy[dragState.idx] = [x, y, Math.max(1, copy[dragState.idx][2])]
        return copy
      })
    } else if (dragState.type === 'bbox' && draftBbox) {
      let [x1, y1, x2, y2] = draftBbox
      const c = dragState.corner
      if (c === 'tl') {
        x1 = Math.min(x, x2 - 12)
        y1 = Math.min(y, y2 - 12)
      } else if (c === 'tr') {
        x2 = Math.max(x, x1 + 12)
        y1 = Math.min(y, y2 - 12)
      } else if (c === 'br') {
        x2 = Math.max(x, x1 + 12)
        y2 = Math.max(y, y1 + 12)
      } else if (c === 'bl') {
        x1 = Math.min(x, x2 - 12)
        y2 = Math.max(y, y1 + 12)
      }
      setDraftBbox([x1, y1, x2, y2])
    }
  }

  function cycleVisibility(idx: number) {
    setDraftKpts((prev) => {
      if (!prev[idx]) return prev
      const copy = prev.map((k) => [...k] as [number, number, number])
      const cur = copy[idx][2]
      const next = cur === 2 ? 1 : cur === 1 ? 0 : 2
      let [x, y] = copy[idx]
      if (cur === 0 && x === 0 && y === 0) {
        if (draftBbox) {
          x = (draftBbox[0] + draftBbox[2]) * 0.5
          y = (draftBbox[1] + draftBbox[3]) * 0.5
        } else {
          x = imgW * 0.5
          y = imgH * 0.5
        }
      }
      copy[idx] = [x, y, next]
      return copy
    })
  }

  const saveCurrent = useCallback(
    async (newStatus: AnnotationStatus, advance = true) => {
      if (!currentItem || saving) return
      if (newStatus === 'verified' && !canVerify) {
        toast.warning('请先标注猫框与关键点，按 C 可逐点点击 1 至 6')
        return
      }
      setSaving(true)
      try {
        const body: Record<string, unknown> = { status: newStatus }
        if (newStatus === 'verified') {
          body.bbox = draftBbox
          body.keypoints = draftKpts
        }
        const data = await fetchJson<{ item: AnnotationItem; counts: AnnotationCounts }>(
          `/api/annotations/${currentItem.id}`,
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          }
        )
        const willLeaveFilter = filterMode !== 'all' && filterMode !== newStatus
        setItems((prev) => {
          const next = [...prev]
          const gIdx = next.findIndex((x) => x.id === currentItem.id)
          if (gIdx >= 0) next[gIdx] = data.item
          return next
        })
        setCounts(data.counts)

        if (advance) {
          if (willLeaveFilter) {
            const nextLen = Math.max(0, filteredItems.length - 1)
            setCurrentIndex((idx) => Math.min(idx, Math.max(0, nextLen - 1)))
          } else {
            setCurrentIndex((idx) => Math.min(filteredItems.length - 1, idx + 1))
          }
        }
      } catch (err) {
        toast.error(`保存失败：${err instanceof Error ? err.message : String(err)}`)
      } finally {
        setSaving(false)
      }
    },
    [canVerify, currentItem, draftBbox, draftKpts, filterMode, filteredItems.length, saving]
  )

  async function handleExportDataset() {
    setExporting(true)
    try {
      const data = await fetchJson<{
        train_count: number
        val_count: number
        cat_count: number
        negative_count: number
      }>('/api/annotations/export', { method: 'POST' })
      toast.success(
        `导出完成：训练集 ${data.train_count} 张 / 验证集 ${data.val_count} 张（有猫 ${data.cat_count} + 负样本 ${data.negative_count}）`
      )
    } catch (err) {
      toast.error(`导出失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setExporting(false)
    }
  }

  useEffect(() => {
    if (!active) return
    function onKeyDown(evt: KeyboardEvent) {
      const target = evt.target as HTMLElement | null
      const tag = (target?.tagName || '').toLowerCase()
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return
      if (evt.metaKey || evt.ctrlKey || evt.altKey) return

      if (evt.key === 'Escape' && reclickStep !== null) {
        evt.preventDefault()
        cancelReclick()
        return
      }
      if (reclickStep !== null) return

      if (evt.key === ' ' || evt.key === 'Enter') {
        evt.preventDefault()
        saveCurrent('verified', true)
      } else if (evt.key === 'r' || evt.key === 'R') {
        evt.preventDefault()
        flipHeadTail()
      } else if (evt.key === 'c' || evt.key === 'C') {
        evt.preventDefault()
        startReclick()
      } else if (evt.key === 'n' || evt.key === 'N') {
        evt.preventDefault()
        saveCurrent('negative', true)
      } else if (evt.key === 's' || evt.key === 'S') {
        evt.preventDefault()
        saveCurrent('skipped', true)
      } else if (evt.key === 'ArrowLeft') {
        evt.preventDefault()
        setCurrentIndex((idx) => Math.max(0, idx - 1))
      } else if (evt.key === 'ArrowRight') {
        evt.preventDefault()
        setCurrentIndex((idx) => Math.min(filteredItems.length - 1, idx + 1))
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [active, cancelReclick, filteredItems.length, flipHeadTail, reclickStep, saveCurrent, startReclick])

  const bboxHandles = useMemo(() => {
    if (!draftBbox) return []
    const [x1, y1, x2, y2] = draftBbox
    return [
      { key: 'tl' as const, x: x1, y: y1 },
      { key: 'tr' as const, x: x2, y: y1 },
      { key: 'br' as const, x: x2, y: y2 },
      { key: 'bl' as const, x: x1, y: y2 },
    ]
  }, [draftBbox])

  const visibleSpinePoints = useMemo(() => {
    const pts = draftKpts.filter((k) => k[2] > 0)
    if (pts.length < 2) return ''
    return pts.map((k) => `${k[0].toFixed(1)},${k[1].toFixed(1)}`).join(' ')
  }, [draftKpts])

  const filters: SegmentedOption<FilterMode>[] = [
    { value: 'prelabeled', label: '待核对', count: counts.prelabeled },
    { value: 'all', label: '全部', count: counts.total },
    { value: 'verified', label: '已确认', count: counts.verified },
    { value: 'negative', label: '负样本', count: counts.negative },
    { value: 'skipped', label: '已跳过', count: counts.skipped },
  ]

  function changeFilter(mode: FilterMode) {
    setFilterMode(mode)
    setCurrentIndex(0)
  }

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-4 pb-3">
        <span className="text-ui-sm text-[#686862] tabular">
          可训练 <strong className="text-[#121212]">{counts.ready_for_train}</strong> 张（{progressPct}%）
        </span>
        <div className="flex w-full flex-wrap items-center justify-between gap-3 sm:w-auto sm:gap-5">
          <select
            aria-label="样本状态"
            className="h-9 min-w-28 border-b border-black/[0.16] bg-transparent text-ui-body tabular sm:hidden"
            value={filterMode}
            onChange={(e) => changeFilter(e.target.value as FilterMode)}
          >
            {filters.map(({ value, label, count }) => (
              <option key={value} value={value}>{label} {count}</option>
            ))}
          </select>
          <SegmentedControl
            layoutId="ann-filter-mode"
            className="hidden sm:inline-flex"
            options={filters}
            value={filterMode}
            onChange={changeFilter}
          />
          <Button
            onClick={handleExportDataset}
            disabled={exporting || counts.verified < 10}
            size="sm"
          >
            <Download className="h-3.5 w-3.5" />
            <span>{exporting ? '导出中...' : '导出 YOLO 训练集'}</span>
          </Button>
        </div>
      </div>

      <Progress value={progressPct} />

      {loading ? (
        <div className="px-6 py-16 text-center text-ui-sm text-[#5c5c57]">正在读取本地标注清单...</div>
      ) : filteredItems.length === 0 ? (
        <div className="px-6 py-16 text-center">
          <h3 className="text-ui-heading text-[#111110]">
            {filterMode === 'prelabeled' && counts.total > 0
              ? '待核对样本已全部标注完成'
              : '当前筛选下没有图片'}
          </h3>
          <p className="mt-1 text-ui-sm text-[#5c5c57]">
            共积累可训练样本 {counts.ready_for_train} 张（有猫 {counts.verified} + 负样本{' '}
            {counts.negative}）
          </p>
          {filterMode === 'prelabeled' && counts.total > 0 && (
            <Button className="mt-4" variant="outline" onClick={() => changeFilter('all')}>
              浏览全部样本
            </Button>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[#e2e2dd]">
          {/* Left 8 Cols: Interactive Canvas */}
          <div className="lg:col-span-8 py-5 lg:pr-6">
            <div className="mx-auto mb-3 flex max-w-[740px] flex-wrap items-center justify-between gap-2 text-ui-sm">
              <div className="flex min-w-0 w-full flex-wrap items-center gap-2 text-[#5c5c57] sm:w-auto">
                <strong className="text-[#111110] tabular">
                  {currentIndex + 1} / {filteredItems.length}
                </strong>
                <span>·</span>
                <span className="min-w-0 flex-1 truncate text-[#111110] sm:flex-none sm:max-w-96" title={currentItem.filename}>{currentItem.filename}</span>
                <span className="hidden sm:inline">·</span>
                <span className="max-sm:basis-full">
                  {annStatusLabel(currentItem.status)}
                  {currentItem.source && ` · ${sourceLabel(currentItem.source)}`}
                  {currentItem.det_conf ? ` (${currentItem.det_conf})` : ''}
                </span>
              </div>

              <div className="flex items-center gap-1.5">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={currentIndex <= 0}
                  onClick={() => setCurrentIndex((idx) => Math.max(0, idx - 1))}
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  <span>上一张</span>
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={currentIndex >= filteredItems.length - 1}
                  onClick={() =>
                    setCurrentIndex((idx) => Math.min(filteredItems.length - 1, idx + 1))
                  }
                >
                  <span>下一张</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Button>
              </div>
            </div>

            {reclickStep !== null && (
              <div className="mx-auto mb-3 flex max-w-[740px] items-center justify-between rounded-[6px] border border-[#111110] bg-white px-4 py-2 text-ui-sm">
                <span>
                  逐点重标模式：请点击{' '}
                  <strong style={{ color: KP_META[reclickStep].color }}>
                    {reclickStep + 1}. {KP_META[reclickStep].label}
                  </strong>{' '}
                  (进度 {reclickStep} / 6)
                </span>
                <Button variant="ghost" size="sm" onClick={cancelReclick}>
                  取消 (Esc)
                </Button>
              </div>
            )}

            <div
              ref={stageRef}
              onPointerMove={handlePointerMove}
              onPointerUp={() => setDragState(null)}
              onPointerCancel={() => setDragState(null)}
              onClick={handleStageClick}
              onContextMenu={(e) => e.preventDefault()}
              className={cn(
                'relative mx-auto aspect-[4/3] w-full max-w-[740px] overflow-hidden rounded-[6px] border border-[#111110] bg-black select-none touch-none',
                reclickStep !== null && 'cursor-crosshair'
              )}
            >
              <img
                src={`/api/annotations/image/${currentItem.id}`}
                alt={currentItem.filename}
                draggable={false}
                className="block h-full w-full object-fill pointer-events-none"
              />

              <svg
                className="absolute inset-0 h-full w-full"
                viewBox={`0 0 ${imgW} ${imgH}`}
                preserveAspectRatio="none"
              >
                {draftBbox && (
                  <g>
                    <rect
                      x={draftBbox[0]}
                      y={draftBbox[1]}
                      width={Math.max(1, draftBbox[2] - draftBbox[0])}
                      height={Math.max(1, draftBbox[3] - draftBbox[1])}
                      fill="rgba(34, 197, 94, 0.07)"
                      stroke="#22c55e"
                      strokeWidth={2}
                      strokeDasharray="6 4"
                    />
                    {bboxHandles.map((ch) => (
                      <rect
                        key={ch.key}
                        x={ch.x - 6}
                        y={ch.y - 6}
                        width={12}
                        height={12}
                        rx={2}
                        fill="#22c55e"
                        stroke="#111110"
                        strokeWidth={1.5}
                        className="cursor-nwse-resize"
                        onPointerDown={(e) => {
                          e.stopPropagation()
                          e.preventDefault()
                          if (reclickStep !== null) return
                          setDragState({ type: 'bbox', corner: ch.key })
                          ;(e.target as Element).setPointerCapture?.(e.pointerId)
                        }}
                      />
                    ))}
                  </g>
                )}

                {visibleSpinePoints && (
                  <polyline
                    points={visibleSpinePoints}
                    fill="none"
                    stroke="rgba(255, 255, 255, 0.88)"
                    strokeWidth={2.4}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    className="pointer-events-none"
                  />
                )}

                {draftKpts.map((kp, idx) => (
                  <g
                    key={idx}
                    className="cursor-grab active:cursor-grabbing"
                    onPointerDown={(e) => {
                      e.stopPropagation()
                      e.preventDefault()
                      if (reclickStep !== null) return
                      setDragState({ type: 'kpt', idx })
                      ;(e.target as Element).setPointerCapture?.(e.pointerId)
                    }}
                    onContextMenu={(e) => {
                      e.stopPropagation()
                      e.preventDefault()
                      cycleVisibility(idx)
                    }}
                  >
                    {kp[2] > 0 && (idx === 0 || idx === 4) && (
                      <circle
                        cx={kp[0]}
                        cy={kp[1]}
                        r={13}
                        fill="none"
                        stroke={KP_META[idx].color}
                        strokeWidth={2}
                        strokeDasharray="3 2"
                        opacity={0.85}
                      />
                    )}
                    {kp[2] > 0 && (
                      <circle
                        cx={kp[0]}
                        cy={kp[1]}
                        r={idx === 0 ? 8 : 7}
                        fill={kp[2] === 2 ? KP_META[idx].color : 'rgba(17, 17, 16, 0.85)'}
                        stroke={kp[2] === 2 ? '#111110' : KP_META[idx].color}
                        strokeWidth={2.2}
                      />
                    )}
                    {kp[2] > 0 && (
                      <text
                        x={kp[0] + 10}
                        y={kp[1] - 8}
                        fill={KP_META[idx].color}
                        stroke="rgba(17, 17, 16, 0.92)"
                        strokeWidth={3}
                        paintOrder="stroke"
                        fontSize={13}
                        fontWeight={700}
                        className="pointer-events-none select-none max-sm:text-[26px]"
                      >
                        {idx + 1}
                        <tspan className="max-sm:hidden">{idx === 0 ? '头' : idx === 4 ? '尾根' : ''}</tspan>
                      </text>
                    )}
                  </g>
                ))}
              </svg>
            </div>

            <p className="mx-auto mt-3 max-w-[740px] text-ui-sm text-[#5c5c57]">
              拖拽任意圆点或绿框四角微调；右键圆点切换「可见 / 遮挡 / 无」；若头尾颠倒按键盘{' '}
              <strong className="text-[#111110]">R</strong> 即可一键调转。
            </p>
          </div>

          {/* Right 4 Cols: Actions & Keypoint Table */}
          <div className="lg:col-span-4 flex flex-col divide-y divide-[#e2e2dd]">
            <div className="py-5 lg:pl-5 flex flex-col gap-2.5">
              <Button
                onClick={() => saveCurrent('verified', true)}
                disabled={saving || !canVerify}
                className="w-full justify-between"
              >
                <span className="inline-flex items-center gap-1.5">
                  <Check className="h-4 w-4" />
                  <span>确认保存并下一张</span>
                </span>
                <kbd className="rounded bg-white/20 px-1.5 py-0.5 text-ui-sm">Space</kbd>
              </Button>

              <Button
                variant="outline"
                onClick={flipHeadTail}
                disabled={draftKpts.length !== 6}
                className="w-full justify-between"
              >
                <span className="inline-flex items-center gap-1.5">
                  <ArrowLeftRight className="h-4 w-4" />
                  <span>一键翻转头尾</span>
                </span>
                <kbd className="rounded bg-[#efefec] px-1.5 py-0.5 text-ui-sm">R</kbd>
              </Button>

              <div className="grid grid-cols-2 gap-2">
                <Button variant="outline" size="sm" onClick={startReclick}>
                  <Crosshair className="h-3.5 w-3.5" />
                  <span>逐点重标 (C)</span>
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!draftKpts.length}
                  onClick={() => autoFitBbox()}
                >
                  <Maximize className="h-3.5 w-3.5" />
                  <span>框贴合点</span>
                </Button>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={saving}
                  onClick={() => saveCurrent('negative', true)}
                >
                  <Ban className="h-3.5 w-3.5" />
                  <span>无猫负样本 (N)</span>
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={saving}
                  onClick={() => saveCurrent('skipped', true)}
                >
                  <SkipForward className="h-3.5 w-3.5" />
                  <span>跳过废片 (S)</span>
                </Button>
              </div>
            </div>

            <div className="py-5 lg:pl-5">
              <h3 className="text-ui-body font-semibold text-[#111110] mb-3">
                脊柱中轴关键点坐标
              </h3>
              <div className="divide-y divide-[#ecece7] border-y border-[#ecece7]">
                {KP_META.map((meta, idx) => {
                  const kp = draftKpts[idx]
                  const vis = kp?.[2] ?? 0
                  return (
                    <div
                      key={meta.key}
                      className="flex items-center justify-between py-2 text-ui-sm"
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full inline-block shrink-0"
                          style={{ backgroundColor: meta.color }}
                        />
                        <span className="text-[#111110]">
                          <strong className="tabular">{idx + 1}.</strong> {meta.label}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <span className="text-[#5c5c57] tabular">
                          {kp && vis > 0 ? `${Math.round(kp[0])}, ${Math.round(kp[1])}` : '未标'}
                        </span>
                        <button
                          type="button"
                          disabled={!kp}
                          onClick={() => cycleVisibility(idx)}
                          className={cn(
                            'rounded-[4px] border px-2 py-0.5 text-ui-sm font-medium transition-colors duration-150 cursor-pointer',
                            vis === 2
                              ? 'border-[#111110] bg-[#111110] text-white'
                              : vis === 1
                                ? 'border-[#b4691e] bg-[#faf2e6] text-[#8a4d11]'
                                : 'border-[#d6d6d0] bg-white text-[#6b6b65]'
                          )}
                        >
                          {vis === 2 ? '可见' : vis === 1 ? '遮挡' : '无'}
                        </button>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className="py-5 lg:pl-5 text-ui-sm text-[#5c5c57] space-y-1">
              <div className="font-medium text-[#111110]">键盘快捷键</div>
              <div>Space / Enter：确认保存并跳至下一张</div>
              <div>R：头尾顺序一键翻转 · C：逐点点击 1 至 6</div>
              <div>N：标记为无猫负样本 · S：跳过模糊废片</div>
              <div>左右方向键：前后翻阅样本</div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
