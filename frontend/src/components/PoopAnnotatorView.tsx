import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, CircleOff, SkipForward, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { fetchJson } from '@/lib/api'
import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'

type PoopStatus = 'prelabeled' | 'verified' | 'negative' | 'skipped'
type FilterMode = 'prelabeled' | 'all' | 'verified' | 'negative' | 'skipped'
type Box = [number, number, number, number]

interface PoopItem {
  id: string
  filename: string
  event_id: string
  enter_time: string
  excretion_type: string
  frame_index: number
  width: number
  height: number
  status: PoopStatus
  boxes: Box[]
  confs?: number[]
}

interface PoopCounts {
  total: number
  verified: number
  prelabeled: number
  negative: number
  skipped: number
  ready_for_train: number
}

interface PoopListResponse {
  updated_at: string | null
  counts: PoopCounts
  items: PoopItem[]
}

const STATUS_LABELS: Record<PoopStatus, string> = {
  prelabeled: '待确认',
  verified: '有便便',
  negative: '无便便',
  skipped: '已跳过',
}

export function PoopAnnotatorView({ active }: { active: boolean }) {
  const [items, setItems] = useState<PoopItem[]>([])
  const [counts, setCounts] = useState<PoopCounts>({
    total: 0,
    verified: 0,
    prelabeled: 0,
    negative: 0,
    skipped: 0,
    ready_for_train: 0,
  })
  const [filter, setFilter] = useState<FilterMode>('prelabeled')
  const [index, setIndex] = useState(0)
  const [boxes, setBoxes] = useState<Box[]>([])
  const [saving, setSaving] = useState(false)
  const [loading, setLoading] = useState(false)
  const [dragStart, setDragStart] = useState<[number, number] | null>(null)
  const [dragCurr, setDragCurr] = useState<[number, number] | null>(null)
  const svgRef = useRef<SVGSVGElement | null>(null)

  const loadList = useCallback(async () => {
    setLoading(true)
    try {
      const data = await fetchJson<PoopListResponse>('/api/poop-annotations')
      setItems(data.items)
      setCounts(data.counts)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : '加载便便标注清单失败')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (active) {
      void loadList()
    }
  }, [active, loadList])

  const filtered = useMemo(() => {
    if (filter === 'all') return items
    return items.filter((it) => it.status === filter)
  }, [items, filter])

  const safeIndex = filtered.length > 0 ? Math.min(index, filtered.length - 1) : 0
  const current = filtered[safeIndex] ?? null
  const imgW = current?.width ?? 390
  const imgH = current?.height ?? 390

  useEffect(() => {
    setBoxes(current ? current.boxes.map((b) => [...b] as Box) : [])
    setDragStart(null)
    setDragCurr(null)
  }, [current?.id])

  const toImgCoords = (clientX: number, clientY: number): [number, number] | null => {
    const svg = svgRef.current
    if (!svg) return null
    const rect = svg.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return null
    const x = Math.max(0, Math.min(imgW, ((clientX - rect.left) / rect.width) * imgW))
    const y = Math.max(0, Math.min(imgH, ((clientY - rect.top) / rect.height) * imgH))
    return [Math.round(x * 10) / 10, Math.round(y * 10) / 10]
  }

  const saveStatus = useCallback(
    async (status: PoopStatus, nextBoxes: Box[]) => {
      if (!current || saving) return
      if (status === 'verified' && nextBoxes.length === 0) {
        toast.error('请先在图上拖拽画出便便框，或按 N 标为无便便')
        return
      }
      setSaving(true)
      try {
        const res = await fetchJson<{ item: PoopItem; counts: PoopCounts }>(
          `/api/poop-annotations/${current.id}`,
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ status, boxes: status === 'verified' ? nextBoxes : [] }),
          }
        )
        setCounts(res.counts)
        setItems((prev) => prev.map((it) => (it.id === res.item.id ? res.item : it)))
        if (filter === 'all') {
          setIndex((i) => Math.min(filtered.length - 1, i + 1))
        } else {
          setIndex((i) => Math.min(Math.max(0, filtered.length - 2), i))
        }
      } catch (err) {
        toast.error(err instanceof Error ? err.message : '保存标注失败')
      } finally {
        setSaving(false)
      }
    },
    [current, saving, filter, filtered.length]
  )

  useEffect(() => {
    if (!active) return
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA') return
      if (e.key === 'ArrowLeft') {
        e.preventDefault()
        setIndex((i) => Math.max(0, i - 1))
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        setIndex((i) => Math.min(Math.max(0, filtered.length - 1), i + 1))
      } else if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        void saveStatus('verified', boxes)
      } else if (e.key === 'n' || e.key === 'N') {
        e.preventDefault()
        void saveStatus('negative', [])
      } else if (e.key === 's' || e.key === 'S') {
        e.preventDefault()
        void saveStatus('skipped', [])
      } else if (e.key === 'Backspace' || e.key === 'd' || e.key === 'D') {
        e.preventDefault()
        setBoxes((prev) => prev.slice(0, -1))
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [active, filtered.length, boxes, saveStatus])

  const draftBox: Box | null =
    dragStart && dragCurr
      ? [
          Math.min(dragStart[0], dragCurr[0]),
          Math.min(dragStart[1], dragCurr[1]),
          Math.max(dragStart[0], dragCurr[0]),
          Math.max(dragStart[1], dragCurr[1]),
        ]
      : null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-black/[0.08] pb-3">
        <SegmentedControl<FilterMode>
          layoutId="poop-filter"
          size="sm"
          options={[
            { value: 'prelabeled', label: '待确认', count: counts.prelabeled },
            { value: 'verified', label: '有便便', count: counts.verified },
            { value: 'negative', label: '无便便', count: counts.negative },
            { value: 'skipped', label: '已跳过', count: counts.skipped },
            { value: 'all', label: '全部', count: counts.total },
          ]}
          value={filter}
          onChange={(v) => {
            setFilter(v)
            setIndex(0)
          }}
        />
        <span className="text-ui-sm text-[#73736e] tabular">
          可训练 {counts.ready_for_train} / {counts.total} 张
        </span>
      </div>

      {loading && items.length === 0 ? (
        <div className="py-12 text-ui-body text-[#73736e]">正在加载便便标注清单…</div>
      ) : !current ? (
        <div className="py-12 text-ui-body text-[#73736e]">
          当前筛选下没有待标注帧（可切换其他标签查看已标注结果）。
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-7 space-y-3">
            <div className="flex items-center justify-between text-ui-sm text-[#73736e]">
              <span className="tabular">
                第 {safeIndex + 1} / {filtered.length} 张 · {current.enter_time.replace('T', ' ')} · 帧 #{current.frame_index}
              </span>
              <span className="text-[#121212] font-medium">
                {STATUS_LABELS[current.status]} · {boxes.length} 框
              </span>
            </div>

            <div className="relative w-full max-w-[560px] aspect-square rounded-[6px] overflow-hidden bg-[#141413] select-none border border-black/[0.12]">
              <img
                src={`/api/poop-annotations/image/${current.id}`}
                alt={current.filename}
                draggable={false}
                className="w-full h-full object-contain pointer-events-none"
              />
              <svg
                ref={svgRef}
                viewBox={`0 0 ${imgW} ${imgH}`}
                className="absolute inset-0 w-full h-full cursor-crosshair"
                onPointerDown={(e) => {
                  if (e.button !== 0) return
                  const pt = toImgCoords(e.clientX, e.clientY)
                  if (!pt) return
                  e.currentTarget.setPointerCapture(e.pointerId)
                  setDragStart(pt)
                  setDragCurr(pt)
                }}
                onPointerMove={(e) => {
                  if (!dragStart) return
                  const pt = toImgCoords(e.clientX, e.clientY)
                  if (pt) setDragCurr(pt)
                }}
                onPointerUp={() => {
                  if (draftBox && draftBox[2] - draftBox[0] >= 5 && draftBox[3] - draftBox[1] >= 5) {
                    setBoxes((prev) => [...prev, draftBox])
                  }
                  setDragStart(null)
                  setDragCurr(null)
                }}
              >
                {boxes.map((b, i) => (
                  <g key={`${b.join('-')}-${i}`}>
                    <rect
                      x={b[0]}
                      y={b[1]}
                      width={b[2] - b[0]}
                      height={b[3] - b[1]}
                      fill="rgba(232, 93, 42, 0.16)"
                      stroke="#e85d2a"
                      strokeWidth={2}
                    />
                    <g
                      className="cursor-pointer"
                      onPointerDown={(e) => {
                        e.stopPropagation()
                        setBoxes((prev) => prev.filter((_, idx) => idx !== i))
                      }}
                    >
                      <circle cx={b[2]} cy={b[1]} r={8} fill="#121212" />
                      <text
                        x={b[2]}
                        y={b[1] + 4}
                        textAnchor="middle"
                        fill="#fcfcfb"
                        fontSize={12}
                        fontWeight={600}
                      >
                        ×
                      </text>
                    </g>
                  </g>
                ))}
                {draftBox && (
                  <rect
                    x={draftBox[0]}
                    y={draftBox[1]}
                    width={draftBox[2] - draftBox[0]}
                    height={draftBox[3] - draftBox[1]}
                    fill="rgba(31, 138, 91, 0.14)"
                    stroke="#1f8a5b"
                    strokeWidth={2}
                    strokeDasharray="4 3"
                  />
                )}
              </svg>
            </div>
          </div>

          <div className="lg:col-span-5 space-y-6 lg:border-l lg:border-black/[0.08] lg:pl-8">
            <div className="space-y-3">
              <div className="text-ui-heading text-[#121212]">操作与快捷键</div>
              <div className="flex flex-wrap gap-2">
                <Button
                  variant="accent"
                  disabled={saving || boxes.length === 0}
                  onClick={() => void saveStatus('verified', boxes)}
                >
                  <Check className="w-4 h-4 mr-1.5" />
                  确认有便便 (Enter)
                </Button>
                <Button
                  variant="outline"
                  disabled={saving}
                  onClick={() => void saveStatus('negative', [])}
                >
                  <CircleOff className="w-4 h-4 mr-1.5" />
                  无可见便便 (N)
                </Button>
                <Button
                  variant="secondary"
                  disabled={saving}
                  onClick={() => void saveStatus('skipped', [])}
                >
                  <SkipForward className="w-4 h-4 mr-1.5" />
                  跳过 (S)
                </Button>
              </div>
              <div className="flex flex-wrap gap-2 pt-1">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={safeIndex <= 0}
                  onClick={() => setIndex((i) => Math.max(0, i - 1))}
                >
                  <ChevronLeft className="w-4 h-4 mr-1" />
                  上一张
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={safeIndex >= filtered.length - 1}
                  onClick={() => setIndex((i) => Math.min(filtered.length - 1, i + 1))}
                >
                  下一张
                  <ChevronRight className="w-4 h-4 ml-1" />
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={boxes.length === 0}
                  onClick={() => setBoxes([])}
                >
                  <Trash2 className="w-4 h-4 mr-1" />
                  清空框 ({boxes.length})
                </Button>
              </div>
            </div>

            <div className="border-t border-black/[0.08] pt-4 space-y-2 text-ui-sm text-[#73736e]">
              <div>• 在左侧砂盆图上按住左键拖拽即可画框，支持一图多框。</div>
              <div>• 点击橙色框右上角「×」或按 `D` / `Backspace` 删除框。</div>
              <div>• 若便便已被猫砂埋住或完全被猫遮挡，按 `N` 标为无可见便便（会作为负样本）。</div>
              <div className="pt-1 tabular text-[#9c9c95]">
                事件：{current.event_id} · 文件：{current.filename}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
