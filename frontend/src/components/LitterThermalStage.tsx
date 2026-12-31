import { useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { Camera, Crosshair, Pause, Play, RotateCcw } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { fetchJson } from '@/lib/api'
import {
  ALL_CELLS,
  buildGridOverlay,
  cellToPolygonPoints,
  computePixelToNormHomography,
  excretionLabel,
  formatCmCoords,
  getCellPositionNames,
  getEntranceEdgeHints,
} from '@/lib/homography'
import type {
  CalibrationConfig,
  DashboardSummary,
  EliminationEvent,
  WorkerStatus,
} from '@/lib/types'
import { cn } from '@/lib/utils'

export type HeatmapWindow = 'today' | '2d' | '7d' | '30d'
export type StageViewMode = 'perspective' | 'planar' | 'live'

interface LitterThermalStageProps {
  events: EliminationEvent[]
  calibration: CalibrationConfig
  summary: DashboardSummary
  workerStatus: WorkerStatus
  selectedCell: string | null
  onSelectCell: (cell: string | null) => void
  onSelectEvent: (ev: EliminationEvent) => void
  onLiveModeChange?: (isLive: boolean) => void
}

interface ThermalPoint {
  id: string
  nx: number
  ny: number
  weight: number
  cell: string
  type: EliminationEvent['excretion_type']
  durationSec: number
  event: EliminationEvent
}

function cellCenterNorm(cell: string): [number, number] | null {
  const m = cell.match(/^R([1-3])C([1-3])$/)
  if (!m) return null
  const r = Number(m[1]) - 1
  const c = Number(m[2]) - 1
  return [(c + 0.5) / 3, (r + 0.5) / 3]
}

function fsmLabel(st: string): string {
  const map: Record<string, string> = {
    IDLE: '空闲监听',
    ENTER_PENDING: '进盆确认',
    IN_BOX_ACTIVE: '在盆活动',
    ELIM_CANDIDATE: '蹲姿判别',
    ELIM_CONFIRMED: '排泄中',
    POST_ELIM_ACTIVE: '埋砂中',
    EXIT_PENDING: '离盆确认',
    stopped: '未运行',
  }
  return map[st] || st
}

function samplePlanarThermal(t: number): [number, number, number, number] {
  if (t <= 0.03) return [0, 0, 0, 0]
  if (t < 0.35) {
    const k = (t - 0.03) / 0.32
    return [245, 186, 118, Math.round(k * 92)]
  }
  if (t < 0.7) {
    const k = (t - 0.35) / 0.35
    return [
      Math.round(245 - k * 10),
      Math.round(186 - k * 76),
      Math.round(118 - k * 66),
      Math.round(92 + k * 88),
    ]
  }
  const k = Math.min(1, (t - 0.7) / 0.3)
  return [
    Math.round(235 - k * 3),
    Math.round(110 - k * 42),
    Math.round(52 - k * 14),
    Math.round(180 + k * 44),
  ]
}

function samplePerspectiveThermal(t: number): [number, number, number, number] {
  if (t <= 0.04) return [0, 0, 0, 0]
  if (t < 0.36) {
    const k = (t - 0.04) / 0.32
    return [255, 178, 68, Math.round(k * 112)]
  }
  if (t < 0.72) {
    const k = (t - 0.36) / 0.36
    return [
      255,
      Math.round(178 - k * 84),
      Math.round(68 - k * 42),
      Math.round(112 + k * 90),
    ]
  }
  const k = Math.min(1, (t - 0.72) / 0.28)
  return [245, Math.round(94 - k * 40), Math.round(26 - k * 8), Math.round(202 + k * 32)]
}

export function LitterThermalStage({
  events,
  calibration,
  summary,
  workerStatus,
  selectedCell,
  onSelectCell,
  onSelectEvent,
  onLiveModeChange,
}: LitterThermalStageProps) {
  const [viewMode, setViewMode] = useState<StageViewMode>('perspective')
  const [windowMode, setWindowMode] = useState<HeatmapWindow>('today')
  const [hoveredPoint, setHoveredPoint] = useState<ThermalPoint | null>(null)
  const [useFallbackBg, setUseFallbackBg] = useState(false)

  // Live stream sub-controls (active only when viewMode === 'live')
  const [liveOverlay, setLiveOverlay] = useState<'overlay' | 'raw'>('overlay')
  const [livePlaying, setLivePlaying] = useState(true)
  const [liveTs, setLiveTs] = useState(() => Date.now())
  const [liveMissing, setLiveMissing] = useState(false)
  const [capturing, setCapturing] = useState(false)

  const planarCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const perspCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const liveImgRef = useRef<HTMLImageElement | null>(null)

  useEffect(() => {
    onLiveModeChange?.(viewMode === 'live')
  }, [onLiveModeChange, viewMode])

  // Explicitly abort active MJPEG connection whenever leaving live mode or unmounting
  useEffect(() => {
    if (viewMode !== 'live') return
    const el = liveImgRef.current
    return () => {
      if (el) el.src = ''
    }
  }, [viewMode])

  const liveStreamUrl = useMemo(() => {
    if (livePlaying) {
      const ov = liveOverlay === 'overlay' ? '1' : '0'
      return `/api/preview/stream.mjpg?overlay=${ov}&fps=5&t=${liveTs}`
    }
    const endpoint = liveOverlay === 'raw' ? '/api/preview/raw.jpg' : '/api/preview/latest.jpg'
    return `${endpoint}?t=${liveTs}`
  }, [liveOverlay, livePlaying, liveTs])

  async function handleCaptureOnce() {
    setCapturing(true)
    try {
      await fetchJson('/api/preview/capture-once', { method: 'POST' })
      setLiveMissing(false)
      setLiveTs(Date.now())
      toast.success('已抓取最新画面')
    } catch (err) {
      toast.error(`抓帧失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setCapturing(false)
    }
  }

  const fallbackBgUrl = useMemo(() => {
    for (const ev of events) {
      if (ev.snapshot_after) return `/api/snapshots/${ev.snapshot_after}`
      if (ev.snapshot_before) return `/api/snapshots/${ev.snapshot_before}`
    }
    return null
  }, [events])

  const perspBgUrl = useFallbackBg && fallbackBgUrl ? fallbackBgUrl : '/api/preview/raw.jpg'

  const today = new Date().setHours(0, 0, 0, 0)
  const windowEvents = useMemo(() => {
    const now = new Date()
    const yesterday = new Date(today)
    yesterday.setDate(yesterday.getDate() - 1)
    const cutoffMs = {
      today,
      '2d': yesterday.getTime(),
      '7d': now.getTime() - 7 * 86400_000,
      '30d': now.getTime() - 30 * 86400_000,
    }[windowMode]

    return events.filter((ev) => {
      if (ev.status !== 'confirmed' && !ev.location?.manual_feedback_cell) return false
      const ts = new Date(ev.enter_time).getTime()
      return ts >= cutoffMs && ts <= now.getTime()
    })
  }, [events, windowMode, today])

  const { points, cellCounts } = useMemo(() => {
    const pts: ThermalPoint[] = []
    const counts: Record<string, number> = {}
    for (const c of ALL_CELLS) counts[c] = 0

    for (const ev of windowEvents) {
      const loc = ev.location
      if (!loc) continue

      const fb = loc.multi_frame_stats?.manual_feedback
      const bouts = loc.multi_frame_stats?.bouts

      if (Array.isArray(fb) && fb.length >= 2) {
        fb.forEach((item, idx) => {
          if (counts[item.cell] !== undefined) counts[item.cell] += 1
          const matchedBout = Array.isArray(bouts) ? bouts[idx] : undefined
          const hasManualXY =
            typeof item.x === 'number' && typeof item.y === 'number'
          const hasBoutXY = matchedBout && matchedBout.x !== null && matchedBout.y !== null
          const center = cellCenterNorm(item.cell)
          if (hasManualXY) {
            pts.push({
              id: `${ev.event_id}-fb-${idx}`,
              nx: item.x!,
              ny: item.y!,
              weight: 1.0,
              cell: item.cell,
              type: item.type,
              durationSec: matchedBout?.duration_sec || ev.duration_sec,
              event: ev,
            })
          } else if (hasBoutXY && matchedBout?.grid_cell === item.cell) {
            pts.push({
              id: `${ev.event_id}-fb-${idx}`,
              nx: matchedBout.x!,
              ny: matchedBout.y!,
              weight: 1.0,
              cell: item.cell,
              type: item.type,
              durationSec: matchedBout.duration_sec || ev.duration_sec,
              event: ev,
            })
          } else if (center) {
            pts.push({
              id: `${ev.event_id}-fb-${idx}`,
              nx: center[0],
              ny: center[1],
              weight: 0.9,
              cell: item.cell,
              type: item.type,
              durationSec: ev.duration_sec,
              event: ev,
            })
          }
        })
        continue
      }

      if (!loc.manual_feedback_cell && Array.isArray(bouts) && bouts.length >= 2) {
        const seenCells = new Set<string>()
        bouts.forEach((b) => {
          if (counts[b.grid_cell] !== undefined && !seenCells.has(b.grid_cell)) {
            counts[b.grid_cell] += 1
            seenCells.add(b.grid_cell)
          }
          if (b.x !== null && b.y !== null) {
            pts.push({
              id: `${ev.event_id}-b-${b.bout_index}`,
              nx: b.x,
              ny: b.y,
              weight: 1.0,
              cell: b.grid_cell,
              type: ev.excretion_type,
              durationSec: b.duration_sec,
              event: ev,
            })
          }
        })
        continue
      }

      const effectiveCell = loc.manual_feedback_cell || loc.grid_cell
      if (counts[effectiveCell] !== undefined) counts[effectiveCell] += 1

      if (loc.x !== null && loc.y !== null) {
        pts.push({
          id: ev.event_id,
          nx: loc.x,
          ny: loc.y,
          weight: 1.0,
          cell: effectiveCell,
          type: ev.excretion_type,
          durationSec: ev.duration_sec,
          event: ev,
        })
      } else {
        const center = cellCenterNorm(effectiveCell)
        if (center) {
          pts.push({
            id: ev.event_id,
            nx: center[0],
            ny: center[1],
            weight: 0.85,
            cell: effectiveCell,
            type: ev.excretion_type,
            durationSec: ev.duration_sec,
            event: ev,
          })
        }
      }
    }

    return { points: pts, cellCounts: counts }
  }, [windowEvents])

  const { fn: normToPixel, geometry: gridOverlay } = useMemo(
    () => buildGridOverlay(calibration.box_corners),
    [calibration.box_corners]
  )

  const pixelToNorm = useMemo(
    () => computePixelToNormHomography(calibration.box_corners),
    [calibration.box_corners]
  )

  useEffect(() => {
    if (viewMode !== 'planar') return
    const canvas = planarCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const W = 520
    const H = 390
    canvas.width = W
    canvas.height = H
    ctx.clearRect(0, 0, W, H)
    if (points.length === 0) return

    const field = new Float32Array(W * H)
    const sigma = 0.125
    const inv2Sigma2 = 1.0 / (2.0 * sigma * sigma)
    let peak = 0

    for (let y = 0; y < H; y++) {
      const ny = (y + 0.5) / H
      for (let x = 0; x < W; x++) {
        const nx = (x + 0.5) / W
        let sum = 0
        for (let i = 0; i < points.length; i++) {
          const dx = nx - points[i].nx
          const dy = ny - points[i].ny
          const d2 = dx * dx + dy * dy
          if (d2 < 0.28) sum += points[i].weight * Math.exp(-d2 * inv2Sigma2)
        }
        field[y * W + x] = sum
        if (sum > peak) peak = sum
      }
    }

    const normDenom = Math.max(1.0, peak)
    const imgData = ctx.createImageData(W, H)
    const data = imgData.data
    for (let idx = 0; idx < W * H; idx++) {
      const t = Math.pow(field[idx] / normDenom, 0.85)
      const [r, g, b, a] = samplePlanarThermal(t)
      const p = idx * 4
      data[p] = r
      data[p + 1] = g
      data[p + 2] = b
      data[p + 3] = a
    }
    ctx.putImageData(imgData, 0, 0)
  }, [points, viewMode])

  useEffect(() => {
    if (viewMode !== 'perspective') return
    const canvas = perspCanvasRef.current
    if (!canvas || !pixelToNorm) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const W = 360
    const H = 270
    canvas.width = W
    canvas.height = H
    ctx.clearRect(0, 0, W, H)
    if (points.length === 0) return

    const scaleX = calibration.frame_width / W
    const scaleY = calibration.frame_height / H
    const field = new Float32Array(W * H)
    const mask = new Uint8Array(W * H)
    const sigma = 0.118
    const inv2Sigma2 = 1.0 / (2.0 * sigma * sigma)
    let peak = 0

    for (let y = 0; y < H; y++) {
      const py = (y + 0.5) * scaleY
      for (let x = 0; x < W; x++) {
        const px = (x + 0.5) * scaleX
        const [nx, ny] = pixelToNorm(px, py)
        if (nx < 0 || nx > 1 || ny < 0 || ny > 1) continue
        const idx = y * W + x
        mask[idx] = 1
        let sum = 0
        for (let i = 0; i < points.length; i++) {
          const dx = nx - points[i].nx
          const dy = ny - points[i].ny
          const d2 = dx * dx + dy * dy
          if (d2 < 0.28) sum += points[i].weight * Math.exp(-d2 * inv2Sigma2)
        }
        field[idx] = sum
        if (sum > peak) peak = sum
      }
    }

    const normDenom = Math.max(1.0, peak)
    const imgData = ctx.createImageData(W, H)
    const data = imgData.data
    for (let idx = 0; idx < W * H; idx++) {
      if (!mask[idx]) continue
      const t = Math.pow(field[idx] / normDenom, 0.82)
      const [r, g, b, a] = samplePerspectiveThermal(t)
      const p = idx * 4
      data[p] = r
      data[p + 1] = g
      data[p + 2] = b
      data[p + 3] = a
    }
    ctx.putImageData(imgData, 0, 0)
  }, [calibration.frame_height, calibration.frame_width, pixelToNorm, points, viewMode])

  const topCell = useMemo(() => {
    let best = ''
    let bestCnt = 0
    for (const c of ALL_CELLS) {
      if (cellCounts[c] > bestCnt) {
        bestCnt = cellCounts[c]
        best = c
      }
    }
    return bestCnt > 0 ? { cell: best, count: bestCnt } : null
  }, [cellCounts])

  const perspCells = useMemo(() => {
    if (!normToPixel) return []
    return ALL_CELLS.map((cell) => {
      const poly = cellToPolygonPoints(cell, normToPixel)
      const lbl = gridOverlay.labels.find((l) => l.cell === cell)
      return { cell, poly, cx: lbl?.x ?? 0, cy: lbl?.y ?? 0 }
    })
  }, [gridOverlay.labels, normToPixel])

  const ruler = summary.box_ruler
  const entranceSide = ruler?.entrance_side
  const cellNames = useMemo(() => getCellPositionNames(entranceSide), [entranceSide])
  const edgeHints = useMemo(() => getEntranceEdgeHints(entranceSide), [entranceSide])

  const hoverCoords = hoveredPoint && ruler ? formatCmCoords(hoveredPoint.nx, hoveredPoint.ny, ruler) : null
  const motionPct = (workerStatus.motion_ratio || 0) * 100
  const motionActive = motionPct >= 1.2

  return (
    <section className="flex flex-col">
      {/* Open Editorial Section Header */}
      <div className="mb-5 flex flex-wrap items-baseline justify-between gap-4">
        <div className="flex items-center gap-3">
          <h2 className="text-ui-heading text-[#121212]">
            {viewMode === 'live' ? '实时画面' : ruler ? `${ruler.width_cm} cm 空间热力分布` : '空间热力分布'}
          </h2>
          {viewMode !== 'live' && selectedCell && (
            <button
              type="button"
              onClick={() => onSelectCell(null)}
              className="inline-flex items-center gap-1 text-ui-sm font-medium text-[#e85d2a] hover:opacity-80 cursor-pointer"
            >
              <span>已选 {cellNames[selectedCell]}</span>
              <RotateCcw className="h-3 w-3" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-6">
          <SegmentedControl<StageViewMode>
            layoutId="stage-view-mode"
            options={[
              { value: 'perspective', label: '实景透视' },
              { value: 'planar', label: '平面沙盘' },
              { value: 'live', label: '实时监控' },
            ]}
            value={viewMode}
            onChange={(next) => {
              setViewMode(next)
              if (next === 'live') setLiveTs(Date.now())
            }}
          />

          {viewMode === 'live' ? (
            <SegmentedControl<'overlay' | 'raw'>
              layoutId="inline-live-overlay"
              options={[
                { value: 'overlay', label: '识别叠加' },
                { value: 'raw', label: '原画' },
              ]}
              value={liveOverlay}
              onChange={(val) => {
                setLiveOverlay(val)
                setLiveTs(Date.now())
              }}
            />
          ) : (
            <SegmentedControl<HeatmapWindow>
              layoutId="thermal-window-switch"
              className="tabular"
              options={[
                { value: 'today', label: '今日' },
                { value: '2d', label: '近两天' },
                { value: '7d', label: '7 天' },
                { value: '30d', label: '30 天' },
              ]}
              value={windowMode}
              onChange={setWindowMode}
            />
          )}
        </div>
      </div>

      {/* Unboxed Direct Visual Plate */}
      {viewMode === 'live' ? (
        <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[6px] bg-[#141413]">
          <img
            ref={liveImgRef}
            src={liveStreamUrl}
            alt="实时监控"
            draggable={false}
            onLoad={() => setLiveMissing(false)}
            onError={() => setLiveMissing(true)}
            className="h-full w-full object-fill"
          />

          {liveMissing && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#141413] p-6 text-center text-white">
              <p className="text-ui-body text-white/75">当前暂无实时画面</p>
              <Button variant="accent" size="sm" onClick={handleCaptureOnce} disabled={capturing}>
                立即抓取一帧
              </Button>
            </div>
          )}

          {/* Subtle Corner Live Controls */}
          <div className="absolute bottom-3 right-3 flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setLivePlaying((v) => !v)
                setLiveTs(Date.now())
              }}
              className="inline-flex items-center gap-1.5 rounded-[5px] bg-black/70 px-3 py-1.5 text-ui-sm font-medium text-white backdrop-blur-md transition-colors duration-150 hover:bg-black/85 cursor-pointer"
            >
              {livePlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              <span>{livePlaying ? '暂停' : '继续'}</span>
            </button>
            <button
              type="button"
              onClick={handleCaptureOnce}
              disabled={capturing}
              className="inline-flex items-center gap-1.5 rounded-[5px] bg-black/70 px-3 py-1.5 text-ui-sm font-medium text-white backdrop-blur-md transition-colors duration-150 hover:bg-black/85 disabled:opacity-50 cursor-pointer"
            >
              <Camera className="h-3.5 w-3.5" />
              <span>抓帧</span>
            </button>
          </div>
        </div>
      ) : viewMode === 'perspective' ? (
        <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[6px] bg-[#141413]">
          {perspBgUrl && (
            <img
              src={perspBgUrl}
              alt="猫砂盆实景"
              onError={() => {
                if (!useFallbackBg && fallbackBgUrl) setUseFallbackBg(true)
              }}
              className="h-full w-full object-fill select-none pointer-events-none"
            />
          )}

          <div className="pointer-events-none absolute inset-x-0 top-0 h-14 bg-gradient-to-b from-black/35 to-transparent" />

          <canvas
            ref={perspCanvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full"
          />

          {gridOverlay.outerPoints && (
            <svg
              className="absolute inset-0 h-full w-full"
              viewBox={`0 0 ${calibration.frame_width} ${calibration.frame_height}`}
              preserveAspectRatio="none"
            >
              {perspCells.map(({ cell, poly, cx, cy }) => {
                const isSelected = selectedCell === cell
                const cnt = cellCounts[cell] || 0
                return (
                  <g
                    key={cell}
                    onClick={() => onSelectCell(isSelected ? null : cell)}
                    className="cursor-pointer"
                  >
                    <polygon
                      points={poly}
                      fill={
                        isSelected
                          ? 'rgba(232, 93, 42, 0.24)'
                          : 'rgba(255, 255, 255, 0.001)'
                      }
                      stroke={isSelected ? '#e85d2a' : 'transparent'}
                      strokeWidth={isSelected ? 2.4 : 0}
                      className="transition-colors duration-150 hover:fill-white/10"
                    />
                    <text
                      x={cx}
                      y={cy - 14}
                      fill="rgba(255,255,255,0.92)"
                      stroke="rgba(18,18,18,0.75)"
                      strokeWidth={3}
                      paintOrder="stroke"
                      fontSize={13}
                      fontWeight={600}
                      textAnchor="middle"
                      dominantBaseline="middle"
                      className="pointer-events-none select-none"
                    >
                      {cellNames[cell]}
                      {cnt > 0 ? ` · ${cnt}` : ''}
                    </text>
                  </g>
                )
              })}

              <polygon
                points={gridOverlay.outerPoints}
                fill="none"
                stroke="rgba(255, 255, 255, 0.85)"
                strokeWidth={1.8}
                className="pointer-events-none"
              />
              {gridOverlay.innerLines.map((ln, idx) => (
                <line
                  key={idx}
                  x1={ln.x1}
                  y1={ln.y1}
                  x2={ln.x2}
                  y2={ln.y2}
                  stroke="rgba(255, 255, 255, 0.5)"
                  strokeWidth={1.1}
                  className="pointer-events-none"
                />
              ))}

              {normToPixel &&
                points.map((pt) => {
                  const [px, py] = normToPixel(pt.nx, pt.ny)
                  const isPoop = pt.type === 'feces' || pt.type === 'both'
                  const isHovered = hoveredPoint?.id === pt.id
                  const fill = isPoop
                    ? '#e85d2a'
                    : pt.type === 'urine'
                      ? '#1f8a5b'
                      : '#73736e'
                  return (
                    <g
                      key={pt.id}
                      onMouseEnter={() => setHoveredPoint(pt)}
                      onMouseLeave={() => setHoveredPoint(null)}
                      onClick={(e) => {
                        e.stopPropagation()
                        onSelectEvent(pt.event)
                      }}
                      className="cursor-pointer"
                    >
                      <circle cx={px} cy={py} r={14} fill="transparent" />
                      <circle
                        cx={px}
                        cy={py}
                        r={isHovered ? 8 : 6.2}
                        fill={fill}
                        stroke="#ffffff"
                        strokeWidth={2.2}
                      />
                    </g>
                  )
                })}
            </svg>
          )}

          {points.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <span className="bg-black/60 px-3.5 py-1.5 text-ui-sm text-white backdrop-blur-xs">
                该时段暂无排泄落点
              </span>
            </div>
          )}

          {hoveredPoint && (
            <div className="pointer-events-none absolute bottom-3 left-3 z-30 flex items-center gap-2 bg-[#fcfcfb]/95 px-3 py-1.5 text-ui-sm font-medium text-[#121212] tabular">
              <Crosshair className="h-3.5 w-3.5 text-[#e85d2a]" />
              <span>
                {excretionLabel(hoveredPoint.type)}{hoverCoords && ` · ${hoverCoords}`}{' '}
                ({hoveredPoint.durationSec}s)
              </span>
            </div>
          )}
        </div>
      ) : (
        <div>
          {ruler && (
            <div className="mb-1.5 flex items-center justify-between pl-8 text-ui-sm text-[#73736e] tabular select-none">
              <span>0 cm</span>
              <span className={edgeHints.top ? 'font-medium text-[#121212]' : ''}>
                {edgeHints.top
                  ? `${edgeHints.top} · ${Math.round(ruler.width_cm * 0.5)} cm`
                  : `${Math.round(ruler.width_cm * 0.5)} cm`}
              </span>
              <span>{ruler.width_cm} cm</span>
            </div>
          )}

          <div className="flex items-stretch gap-2">
            {ruler && (
              <div className="flex w-6 flex-col justify-between py-2 text-right text-ui-sm text-[#73736e] tabular select-none">
                <span>0</span>
                <span>{Math.round(ruler.depth_cm * 0.5)}</span>
                <span>{ruler.depth_cm}</span>
              </div>
            )}

            <div className="relative flex-1 aspect-[4/3] overflow-hidden border border-black/[0.12] bg-[#f7f7f4]">
              <canvas
                ref={planarCanvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />

              <div className="relative z-10 grid h-full w-full grid-cols-3 grid-rows-3">
                {ALL_CELLS.map((cell, idx) => {
                  const cnt = cellCounts[cell] || 0
                  const isSelected = selectedCell === cell
                  const col = idx % 3
                  const row = Math.floor(idx / 3)
                  return (
                    <button
                      key={cell}
                      type="button"
                      onClick={() => onSelectCell(isSelected ? null : cell)}
                      className={cn(
                        'group relative flex flex-col justify-between p-3.5 text-left transition-colors duration-150 focus:outline-none cursor-pointer',
                        col < 2 && 'border-r border-black/[0.06]',
                        row < 2 && 'border-b border-black/[0.06]',
                        isSelected
                          ? 'bg-[#e85d2a]/[0.08] ring-1 ring-inset ring-[#e85d2a]'
                          : 'hover:bg-black/[0.02]'
                      )}
                    >
                      <div className="flex items-baseline justify-between gap-1">
                        <span
                          className={cn(
                            'text-ui-sm transition-colors duration-150',
                            isSelected
                              ? 'font-semibold text-[#121212]'
                              : 'text-[#73736e] group-hover:text-[#121212]'
                          )}
                        >
                          {cellNames[cell]}
                        </span>
                        {cnt > 0 && (
                          <span className="text-ui-body font-semibold text-[#121212] tabular">
                            {cnt}
                          </span>
                        )}
                      </div>
                    </button>
                  )
                })}
              </div>

              <div className="pointer-events-none absolute inset-0 z-20">
                {points.map((pt) => {
                  const isPoop = pt.type === 'feces' || pt.type === 'both'
                  const isHovered = hoveredPoint?.id === pt.id
                  return (
                    <motion.button
                      key={pt.id}
                      type="button"
                      initial={{ scale: 0.6, opacity: 0 }}
                      animate={{ scale: isHovered ? 1.25 : 1, opacity: 1 }}
                      transition={{ type: 'spring', stiffness: 460, damping: 30 }}
                      onMouseEnter={() => setHoveredPoint(pt)}
                      onMouseLeave={() => setHoveredPoint(null)}
                      onClick={(e) => {
                        e.stopPropagation()
                        onSelectEvent(pt.event)
                      }}
                      style={{ left: `${pt.nx * 100}%`, top: `${pt.ny * 100}%` }}
                      className={cn(
                        'pointer-events-auto absolute -translate-x-1/2 -translate-y-1/2 h-3.5 w-3.5 rounded-full border-2 border-white shadow-xs cursor-pointer',
                        isPoop
                          ? 'bg-[#e85d2a]'
                          : pt.type === 'urine'
                            ? 'bg-[#1f8a5b]'
                            : 'bg-[#73736e]'
                      )}
                    />
                  )
                })}
              </div>

              {hoveredPoint && (
                <div className="pointer-events-none absolute bottom-3 left-3 z-30 border border-black/[0.08] bg-[#fcfcfb]/95 px-3 py-1 text-ui-sm font-medium text-[#121212] tabular">
                  {excretionLabel(hoveredPoint.type)}{hoverCoords && ` · ${hoverCoords}`}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Minimalist Open Caption Line: Legend or Live Stream Telemetry (FPS, 24h Uptime, Basin Motion) */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 text-ui-sm text-[#73736e] tabular">
        {viewMode === 'live' ? (
          <>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="text-[#121212] font-medium">{fsmLabel(summary.worker_state)}</span>
              <span>
                盆内画面变动：
                <strong className={motionActive ? 'text-[#e85d2a] font-medium' : 'text-[#121212] font-normal'}>
                  {motionActive ? `活动中 (${motionPct.toFixed(1)}%)` : '静止'}
                </strong>
              </span>
            </div>
            <div className="flex items-center gap-4">
              <span>帧率 {workerStatus.fps ?? 0} FPS</span>
              <span>24h 在线 {summary.camera_uptime_24h_pct}%</span>
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center gap-5">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#1f8a5b] inline-block" />
                <span>嘘嘘</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#e85d2a] inline-block" />
                <span>噗噗 / 混合</span>
              </span>
              <span>{points.length} 处落点</span>
            </div>

            <div className="flex items-center gap-4">
              {topCell && <span>集中于{cellNames[topCell.cell]}</span>}
              <span>{workerStatus.fps ?? 0} FPS · 在线 {summary.camera_uptime_24h_pct}%</span>
            </div>
          </>
        )}
      </div>
    </section>
  )
}
