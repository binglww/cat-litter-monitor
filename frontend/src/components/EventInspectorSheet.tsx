import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Eye, EyeOff, Film, Maximize2 } from 'lucide-react'
import { toast } from 'sonner'
import { Sheet } from '@/components/ui/sheet'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { fetchJson } from '@/lib/api'
import {
  ALL_CELLS,
  buildGridOverlay,
  cellToPolygonPoints,
  formatCellName,
  formatCmCoords,
  formatTime,
  getCellPositionNames,
  getEntranceEdgeHints,
  gridCellToCenterNorm,
  normToGridCell,
  statusLabel,
} from '@/lib/homography'
import type { BoxRuler, CalibrationConfig, EliminationEvent, ExcretionType, MotionClip } from '@/lib/types'
import { cn } from '@/lib/utils'

interface EventInspectorSheetProps {
  event: EliminationEvent | null
  calibration: CalibrationConfig
  clips: MotionClip[]
  ruler: BoxRuler | null
  onClose: () => void
  onUpdated: (updated: EliminationEvent) => void
}

interface SnapshotItem {
  key: 'enter' | 'squat' | 'postSquat' | 'before' | 'after'
  label: string
  url: string
}

const EXCRETION_OPTIONS: { value: ExcretionType; label: string }[] = [
  { value: 'urine', label: '嘘嘘' },
  { value: 'feces', label: '噗噗' },
  { value: 'both', label: '嘘嘘 + 噗噗' },
  { value: 'unknown', label: '待确认' },
]

export function EventInspectorSheet({
  event,
  calibration,
  clips,
  ruler,
  onClose,
  onUpdated,
}: EventInspectorSheetProps) {
  const [showGrid, setShowGrid] = useState(true)
  const [showVideo, setShowVideo] = useState(false)
  const [missingCapture, setMissingCapture] = useState<string | null>(null)
  const [zoomedSnap, setZoomedSnap] = useState<SnapshotItem | null>(null)
  const [saving, setSaving] = useState(false)

  const [excretionType, setExcretionType] = useState<ExcretionType>('unknown')
  const [primaryPos, setPrimaryPos] = useState<[number, number]>([0.5, 0.5])
  const [secondaryPos, setSecondaryPos] = useState<[number, number]>([0.65, 0.5])
  const [activePin, setActivePin] = useState<'primary' | 'secondary'>('primary')
  const [draggingPin, setDraggingPin] = useState(false)
  const [notes, setNotes] = useState<string>('')

  const padRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!event) return
    setShowVideo(false)
    setActivePin('primary')
    const loc = event.location
    const fbItems = loc?.multi_frame_stats?.manual_feedback
    const bouts = loc?.multi_frame_stats?.bouts
    const urineFb = Array.isArray(fbItems) ? fbItems.find((x) => x.type === 'urine') : null
    const fecesFb = Array.isArray(fbItems) ? fbItems.find((x) => x.type === 'feces') : null

    if (urineFb && typeof urineFb.x === 'number' && typeof urineFb.y === 'number') {
      setPrimaryPos([urineFb.x, urineFb.y])
    } else if (urineFb?.cell) {
      setPrimaryPos(gridCellToCenterNorm(urineFb.cell))
    } else if (loc && loc.x !== null && loc.y !== null) {
      setPrimaryPos([loc.x, loc.y])
    } else {
      setPrimaryPos(gridCellToCenterNorm(loc?.manual_feedback_cell || loc?.grid_cell))
    }

    if (fecesFb && typeof fecesFb.x === 'number' && typeof fecesFb.y === 'number') {
      setSecondaryPos([fecesFb.x, fecesFb.y])
    } else if (fecesFb?.cell) {
      setSecondaryPos(gridCellToCenterNorm(fecesFb.cell))
    } else if (Array.isArray(bouts) && bouts.length >= 2 && bouts[1].x !== null && bouts[1].y !== null) {
      setSecondaryPos([bouts[1].x, bouts[1].y])
    } else {
      setSecondaryPos(gridCellToCenterNorm(loc?.grid_cell || 'R2C2'))
    }

    setExcretionType(event.excretion_type || 'unknown')
    setNotes(event.notes || '')
  }, [event])

  const primaryCell = useMemo(() => normToGridCell(primaryPos[0], primaryPos[1]), [primaryPos])
  const secondaryCell = useMemo(
    () => normToGridCell(secondaryPos[0], secondaryPos[1]),
    [secondaryPos]
  )

  const { fn: normToPixel, geometry: gridOverlay } = useMemo(
    () => buildGridOverlay(calibration.box_corners),
    [calibration.box_corners]
  )

  const snapshots = useMemo<SnapshotItem[]>(() => {
    if (!event) return []
    const list: SnapshotItem[] = []
    if (event.snapshot_squat && event.status !== 'visit_no_elimination') {
      list.push({ key: 'squat', label: '蹲姿现场', url: `/api/snapshots/${event.snapshot_squat}` })
    }
    if (event.snapshot_post_squat && event.snapshot_post_squat !== missingCapture && event.excretion_type !== 'urine') {
      list.push({ key: 'postSquat', label: '排泄后抓拍', url: `/api/snapshots/${event.snapshot_post_squat}` })
    }
    if (event.snapshot_after) {
      list.push({ key: 'after', label: '离盆砂面', url: `/api/snapshots/${event.snapshot_after}` })
    }
    if (event.snapshot_before) {
      list.push({ key: 'before', label: '入盆前', url: `/api/snapshots/${event.snapshot_before}` })
    }
    if (event.snapshot_enter) {
      list.push({ key: 'enter', label: '入盆瞬间', url: `/api/snapshots/${event.snapshot_enter}` })
    }
    return list
  }, [event, missingCapture])

  const matchedClip = useMemo(() => {
    if (!event) return null
    return (
      clips.find((c) => c.event_id === event.event_id) ||
      (event.clip_path ? clips.find((c) => c.clip_path === event.clip_path) : null) ||
      null
    )
  }, [clips, event])

  const dropPointPx = useMemo(() => {
    const loc = event?.location
    if (!loc || loc.x === null || loc.y === null || !normToPixel) return null
    return normToPixel(loc.x, loc.y)
  }, [event, normToPixel])

  const boutPoints = useMemo(() => {
    const loc = event?.location
    const stats = loc?.multi_frame_stats
    const feedback = stats?.manual_feedback
    if (feedback?.length === 2) {
      return feedback.map((item, index) => {
        const [x, y] = item.x != null && item.y != null ? [item.x, item.y] : gridCellToCenterNorm(item.cell)
        const bout = stats?.bouts?.length === feedback.length ? stats.bouts[index] : null
        return {
          bout_index: index + 1,
          label: item.type === 'urine' ? '嘘嘘' : '噗噗',
          grid_cell: item.cell,
          duration_sec: bout?.grid_cell === item.cell ? bout.duration_sec : null,
          px: normToPixel?.(x, y),
        }
      })
    }
    if (loc?.manual_feedback_cell) return []
    return (stats?.bouts ?? []).map((b) => ({
      ...b,
      label: `第 ${b.bout_index} 段`,
      px: normToPixel && b.x !== null && b.y !== null ? normToPixel(b.x, b.y) : null,
    }))
  }, [event, normToPixel])

  const highlightPolys = useMemo(() => {
    const loc = event?.location
    if (!loc || !normToPixel) return []
    const fbItems = loc.multi_frame_stats?.manual_feedback
    if (Array.isArray(fbItems) && fbItems.length > 0) {
      return fbItems
        .map((item) => {
          const pts = cellToPolygonPoints(item.cell, normToPixel)
          if (!pts) return null
          const isFeces = item.type === 'feces'
          return {
            points: pts,
            fill: isFeces ? 'rgba(232, 93, 42, 0.24)' : 'rgba(31, 138, 91, 0.22)',
            stroke: isFeces ? '#e85d2a' : '#1f8a5b',
          }
        })
        .filter(Boolean) as { points: string; fill: string; stroke: string }[]
    }
    const cell = loc.manual_feedback_cell || loc.grid_cell
    const pts = cellToPolygonPoints(cell, normToPixel)
    return pts ? [{ points: pts, fill: 'rgba(232, 93, 42, 0.2)', stroke: '#e85d2a' }] : []
  }, [event, normToPixel])

  function pointerToNorm(e: React.PointerEvent): [number, number] | null {
    const el = padRef.current
    if (!el) return null
    const rect = el.getBoundingClientRect()
    if (!rect.width || !rect.height) return null
    const nx = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width))
    const ny = Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height))
    return [Math.round(nx * 1000) / 1000, Math.round(ny * 1000) / 1000]
  }

  function applyPointerPos(e: React.PointerEvent) {
    const pos = pointerToNorm(e)
    if (!pos) return
    if (excretionType === 'both' && activePin === 'secondary') {
      setSecondaryPos(pos)
    } else {
      setPrimaryPos(pos)
    }
  }

  function handlePadPointerDown(e: React.PointerEvent<HTMLDivElement>) {
    e.preventDefault()
    setDraggingPin(true)
    applyPointerPos(e)
    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // ignore synthetic events
    }
  }

  function handlePadPointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (!draggingPin) return
    e.preventDefault()
    applyPointerPos(e)
  }

  function handlePadPointerUp(e: React.PointerEvent<HTMLDivElement>) {
    if (!draggingPin) return
    setDraggingPin(false)
    try {
      e.currentTarget.releasePointerCapture(e.pointerId)
    } catch {
      // ignore
    }
  }

  async function handleSaveFeedback() {
    if (!event) return
    setSaving(true)
    try {
      const payload: Record<string, unknown> = {
        grid_cell: primaryCell,
        x: primaryPos[0],
        y: primaryPos[1],
        excretion_type: excretionType,
        notes,
      }
      if (excretionType === 'both') {
        payload.secondary_grid_cell = secondaryCell
        payload.secondary_x = secondaryPos[0]
        payload.secondary_y = secondaryPos[1]
      }
      const updated = await fetchJson<EliminationEvent>(
        `/api/events/${event.event_id}/feedback`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        }
      )
      toast.success('验收完成，精确落点已同步到热力图')
      onUpdated(updated)
    } catch (err) {
      toast.error(`保存失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setSaving(false)
    }
  }

  function renderHomographySvg(snapKey: SnapshotItem['key'], large = false) {
    if ((snapKey === 'postSquat' && large) || !showGrid || !gridOverlay.outerPoints) return null
    return (
      <svg
        className="pointer-events-none absolute inset-0 h-full w-full"
        viewBox={`0 0 ${calibration.frame_width} ${calibration.frame_height}`}
        preserveAspectRatio="none"
      >
        {highlightPolys.map((poly, idx) => (
          <polygon
            key={idx}
            points={poly.points}
            fill={poly.fill}
            stroke={poly.stroke}
            strokeWidth={large ? 2.4 : 1.8}
          />
        ))}
        <polygon
          points={gridOverlay.outerPoints}
          fill="none"
          stroke="rgba(255, 255, 255, 0.9)"
          strokeWidth={large ? 2 : 1.6}
        />
        {gridOverlay.innerLines.map((ln, idx) => (
          <line
            key={idx}
            x1={ln.x1}
            y1={ln.y1}
            x2={ln.x2}
            y2={ln.y2}
            stroke="rgba(255, 255, 255, 0.65)"
            strokeWidth={large ? 1.4 : 1.1}
          />
        ))}

        {boutPoints.length < 2 && dropPointPx && (snapKey === 'squat' || snapKey === 'after') && (
          <g>
            <circle
              cx={dropPointPx[0]}
              cy={dropPointPx[1]}
              r={large ? 11 : 8.5}
              fill="rgba(232, 93, 42, 0.35)"
              stroke="#ffffff"
              strokeWidth={2.2}
            />
            <circle cx={dropPointPx[0]} cy={dropPointPx[1]} r={3.5} fill="#e85d2a" />
          </g>
        )}

        {boutPoints.length > 1 && (snapKey === 'squat' || snapKey === 'after') && (
          <g>
            {boutPoints.map((b) =>
              b.px ? (
                <g key={b.bout_index}>
                  <circle
                    cx={b.px[0]}
                    cy={b.px[1]}
                    r={10.5}
                    fill="#121212"
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                  <text
                    x={b.px[0]}
                    y={b.px[1]}
                    fill="#ffffff"
                    fontSize={12}
                    fontWeight={600}
                    textAnchor="middle"
                    dominantBaseline="middle"
                  >
                    {b.bout_index}
                  </text>
                </g>
              ) : null
            )}
          </g>
        )}
      </svg>
    )
  }

  const entranceSide = ruler?.entrance_side
  const cellNames = useMemo(() => getCellPositionNames(entranceSide), [entranceSide])
  const edgeHints = useMemo(() => getEntranceEdgeHints(entranceSide), [entranceSide])

  const loc = event?.location
  const cmCoord =
    boutPoints.length < 2 && ruler && loc && loc.x !== null && loc.y !== null
      ? formatCmCoords(loc.x, loc.y, ruler)
      : null
  const activeCellCode = loc?.manual_feedback_cell || loc?.grid_cell || ''

  const primaryPinColor =
    excretionType === 'feces'
      ? 'bg-[#e85d2a]'
      : excretionType === 'urine' || excretionType === 'both'
        ? 'bg-[#1f8a5b]'
        : 'bg-[#121212]'

  return (
    <>
      <Sheet
        open={Boolean(event)}
        onOpenChange={(open) => {
          if (!open) onClose()
        }}
        title={event ? formatTime(event.enter_time) : '详情'}
        meta={event ? `${statusLabel(event.status)}${cmCoord ? ` · ${cmCoord}` : ''}` : undefined}
      >
        {event && (
          <div className="divide-y divide-black/[0.07]">
            {event.notes && event.status === 'suspected_straining' && (
              <div className="bg-[#fdf5f2] px-7 py-3.5 text-ui-sm text-[#c93400]">
                {event.notes}
              </div>
            )}

            {/* Hairline Summary Strip */}
            <div className="grid grid-cols-3 divide-x divide-black/[0.07]">
              <div className="px-7 py-4">
                <div className="text-ui-sm text-[#73736e]">排泄时长</div>
                <div className="mt-0.5 text-[1.35rem] font-semibold text-[#121212] tabular">
                  {event.duration_sec}s
                </div>
              </div>
              <div className="px-6 py-4">
                <div className="text-ui-sm text-[#73736e]">在盆总计</div>
                <div className="mt-0.5 text-[1.35rem] font-semibold text-[#121212] tabular">
                  {event.total_visit_sec}s
                </div>
              </div>
              <div className="px-6 py-4">
                <div className="text-ui-sm text-[#73736e]">{boutPoints.length > 1 ? '排泄分段' : '落点区域'}</div>
                <div className="mt-0.5 text-[1.1rem] font-semibold text-[#121212] truncate tabular">
                  {boutPoints.length > 1 ? `${boutPoints.length} 段` : formatCellName(activeCellCode)}
                </div>
              </div>
            </div>

            {boutPoints.length > 1 && (
              <div className="flex flex-wrap gap-3 px-7 py-3.5 text-ui-sm text-[#73736e] tabular">
                {boutPoints.map((b) => (
                  <span key={b.bout_index}>
                    {b.label} · {cellNames[b.grid_cell] || b.grid_cell}
                    {b.duration_sec !== null && ` (${b.duration_sec}s)`}
                  </span>
                ))}
              </div>
            )}

            {/* Snapshots & Video */}
            <div className="px-7 py-5">
              <div className="mb-3.5 flex items-center justify-between gap-2">
                <h3 className="text-ui-body font-semibold text-[#121212]">现场快照</h3>
                <div className="flex items-center gap-2">
                  {matchedClip && (
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setShowVideo((v) => !v)}
                    >
                      <Film className="h-3.5 w-3.5" />
                      <span>{showVideo ? '收起录像' : '回放录像'}</span>
                    </Button>
                  )}
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setShowGrid((v) => !v)}
                  >
                    {showGrid ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                    <span>{showGrid ? '隐藏分区' : '显示分区'}</span>
                  </Button>
                </div>
              </div>

              {showVideo && matchedClip && (
                <div className="mb-3.5 overflow-hidden rounded-[6px] bg-black">
                  <video
                    src={`/api/clips/${matchedClip.id}/video`}
                    controls
                    autoPlay
                    className="aspect-[4/3] w-full bg-black"
                  />
                </div>
              )}

              <div className="grid grid-cols-2 gap-3">
                {snapshots.map((snap) => (
                  <div key={snap.key} className="space-y-1">
                    <button
                      type="button"
                      onClick={() => setZoomedSnap(snap)}
                      className="group relative aspect-[4/3] w-full overflow-hidden rounded-[6px] bg-[#141413] text-left cursor-pointer focus:outline-none"
                    >
                      <img
                        src={snap.url}
                        alt={snap.label}
                        onError={snap.key === 'postSquat' ? () => setMissingCapture(event.snapshot_post_squat) : undefined}
                        className="h-full w-full object-fill transition-opacity duration-150 group-hover:opacity-90"
                      />
                      {renderHomographySvg(snap.key, false)}
                      <span className="absolute bottom-2 right-2 rounded-[4px] bg-black/70 p-1.5 text-white opacity-0 transition-opacity duration-150 group-hover:opacity-100">
                        <Maximize2 className="h-3.5 w-3.5" />
                      </span>
                    </button>
                    <div className="text-ui-sm text-[#73736e]">{snap.label}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Playful Cat-Owner Acceptance & Interactive Pin-Drop Grid */}
            <div className="px-7 py-5 space-y-5">
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <h3 className="text-ui-body font-semibold text-[#121212]">铲屎官验收</h3>
                <SegmentedControl
                  layoutId="feedback-excretion-type"
                  options={EXCRETION_OPTIONS}
                  value={excretionType}
                  onChange={(val) => {
                    const stats = event.location?.multi_frame_stats
                    if (val === 'both' && !event.location?.manual_feedback_cell && stats?.bouts?.length === 2) {
                      const [first, second] = stats.bouts
                      if (first.x !== null && first.y !== null && second.x !== null && second.y !== null) {
                        setPrimaryPos([first.x, first.y])
                        setSecondaryPos([second.x, second.y])
                      }
                    }
                    setExcretionType(val)
                    setActivePin('primary')
                  }}
                />
              </div>

              {/* Dual-pin target selector when both urine + feces happened */}
              {excretionType === 'both' && (
                <div className="flex items-center gap-5 text-ui-sm">
                  <button
                    type="button"
                    onClick={() => setActivePin('primary')}
                    className={cn(
                      'inline-flex items-center gap-1.5 pb-1 border-b-[1.5px] transition-colors duration-150 cursor-pointer',
                      activePin === 'primary'
                        ? 'border-[#1f8a5b] text-[#121212] font-medium'
                        : 'border-transparent text-[#73736e] hover:text-[#121212]'
                    )}
                  >
                    <span className="h-2 w-2 rounded-full bg-[#1f8a5b]" />
                    <span>点击标「嘘嘘」落点</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setActivePin('secondary')}
                    className={cn(
                      'inline-flex items-center gap-1.5 pb-1 border-b-[1.5px] transition-colors duration-150 cursor-pointer',
                      activePin === 'secondary'
                        ? 'border-[#e85d2a] text-[#121212] font-medium'
                        : 'border-transparent text-[#73736e] hover:text-[#121212]'
                    )}
                  >
                    <span className="h-2 w-2 rounded-full bg-[#e85d2a]" />
                    <span>点击标「噗噗」落点</span>
                  </button>
                </div>
              )}

              {/* Interactive Spatial Click/Drag Grid Pad */}
              <div>
                {ruler && (
                  <div className="mb-1 flex items-center justify-between text-ui-sm text-[#73736e] tabular select-none">
                    <span>0 cm</span>
                    <span className={edgeHints.top ? 'font-medium text-[#121212]' : ''}>
                      {edgeHints.top
                        ? `${edgeHints.top} · ${Math.round(ruler.width_cm * 0.5)} cm`
                        : `${Math.round(ruler.width_cm * 0.5)} cm`}
                    </span>
                    <span>{ruler.width_cm} cm</span>
                  </div>
                )}

                <div
                  ref={padRef}
                  onPointerDown={handlePadPointerDown}
                  onPointerMove={handlePadPointerMove}
                  onPointerUp={handlePadPointerUp}
                  onPointerCancel={handlePadPointerUp}
                  className="relative aspect-[4/3] w-full overflow-hidden border border-black/[0.14] bg-[#f7f7f4] select-none touch-none cursor-crosshair"
                >
                  {/* 3x3 Guide Cells */}
                  <div className="pointer-events-none grid h-full w-full grid-cols-3 grid-rows-3">
                    {ALL_CELLS.map((cell, idx) => {
                      const col = idx % 3
                      const row = Math.floor(idx / 3)
                      const isPrimaryCell = primaryCell === cell
                      const isSecondaryCell = excretionType === 'both' && secondaryCell === cell
                      return (
                        <div
                          key={cell}
                          className={cn(
                            'flex items-start justify-between p-2.5 text-ui-sm',
                            col < 2 && 'border-r border-black/[0.06]',
                            row < 2 && 'border-b border-black/[0.06]',
                            isSecondaryCell
                              ? 'bg-[#e85d2a]/[0.07]'
                              : isPrimaryCell
                                ? 'bg-[#1f8a5b]/[0.07]'
                                : ''
                          )}
                        >
                          <span className="text-[#9c9c95]">{cellNames[cell]}</span>
                        </div>
                      )
                    })}
                  </div>

                  {/* Primary Pin (嘘嘘 / 噗噗 / single) */}
                  <div
                    style={{
                      left: `${primaryPos[0] * 100}%`,
                      top: `${primaryPos[1] * 100}%`,
                    }}
                    className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                  >
                    <span
                      className={cn(
                        'block h-4 w-4 rounded-full border-2 border-white shadow-md',
                        primaryPinColor
                      )}
                    />
                  </div>

                  {/* Secondary Pin (噗噗 when both) */}
                  {excretionType === 'both' && (
                    <div
                      style={{
                        left: `${secondaryPos[0] * 100}%`,
                        top: `${secondaryPos[1] * 100}%`,
                      }}
                      className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                    >
                      <span className="block h-4 w-4 rounded-full border-2 border-white bg-[#e85d2a] shadow-md" />
                    </div>
                  )}
                </div>

                {/* Live Centimeter Coordinates Readout */}
                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-ui-sm text-[#73736e] tabular">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <span className="text-[#121212]">
                      {excretionType === 'both' ? '嘘嘘：' : '落点：'}
                      {cellNames[primaryCell]}
                      {ruler && ` · ${formatCmCoords(primaryPos[0], primaryPos[1], ruler)}`}
                    </span>
                    {excretionType === 'both' && (
                      <span className="text-[#e85d2a]">
                        噗噗：{cellNames[secondaryCell]}
                        {ruler && ` · ${formatCmCoords(secondaryPos[0], secondaryPos[1], ruler)}`}
                      </span>
                    )}
                  </div>
                  {edgeHints.bottom && <span>{edgeHints.bottom}</span>}
                </div>
              </div>

              <Input
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="验收备注（可选）"
              />

              <Button onClick={handleSaveFeedback} disabled={saving} className="w-full">
                <Check className="h-4 w-4" />
                <span>{saving ? '保存中...' : '保存验收'}</span>
              </Button>
            </div>
          </div>
        )}
      </Sheet>

      <Dialog
        open={Boolean(zoomedSnap)}
        onOpenChange={(open) => {
          if (!open) setZoomedSnap(null)
        }}
      >
        <DialogContent className="max-w-4xl">
          <DialogHeader>
            <DialogTitle>{zoomedSnap?.label}</DialogTitle>
            <DialogDescription className="sr-only">现场大图预览</DialogDescription>
          </DialogHeader>
          {zoomedSnap && (
            <div className="mt-2 space-y-3">
              <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[6px] bg-[#141413]">
                <img
                  src={zoomedSnap.url}
                  alt={zoomedSnap.label}
                  className={cn('h-full w-full', zoomedSnap.key === 'postSquat' ? 'object-contain' : 'object-fill')}
                />
                {renderHomographySvg(zoomedSnap.key, true)}
              </div>
              {zoomedSnap.key !== 'postSquat' && (
                <div className="flex justify-end">
                  <Button variant="outline" size="sm" onClick={() => setShowGrid((v) => !v)}>
                    {showGrid ? '隐藏分区' : '显示分区'}
                  </Button>
                </div>
              )}
            </div>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}
