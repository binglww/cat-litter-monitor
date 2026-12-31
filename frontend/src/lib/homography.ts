import type { BoxRuler, EliminationEvent } from './types'

export const ALL_CELLS = [
  'R1C1',
  'R1C2',
  'R1C3',
  'R2C1',
  'R2C2',
  'R2C3',
  'R3C1',
  'R3C2',
  'R3C3',
] as const

export type EntranceSide = BoxRuler['entrance_side']

export const CELL_POSITION_NAMES: Record<string, string> = {
  R1C1: '左上',
  R1C2: '上中',
  R1C3: '右上',
  R2C1: '左中',
  R2C2: '正中',
  R2C3: '右中',
  R3C1: '左下',
  R3C2: '下中',
  R3C3: '右下',
}

export function getCellPositionNames(_entrance: EntranceSide = 'none'): Record<string, string> {
  return CELL_POSITION_NAMES
}

export function formatCellName(cell: string | null | undefined): string {
  if (!cell || cell === 'unknown') return '未定位'
  return CELL_POSITION_NAMES[cell] || cell
}

export function formatCmCoords(nx: number, ny: number, ruler: BoxRuler): string {
  const { width_cm: boxWidthCm, depth_cm: boxDepthCm, entrance_side: entrance } = ruler
  const xCm = Math.round(nx * boxWidthCm)
  const yCm = Math.round(ny * boxDepthCm)
  if (entrance === 'top') return `距左 ${xCm} cm · 距入口 ${yCm} cm`
  if (entrance === 'bottom') return `距左 ${xCm} cm · 距入口 ${Math.round((1 - ny) * boxDepthCm)} cm`
  if (entrance === 'left') return `距入口 ${xCm} cm · 距上 ${yCm} cm`
  if (entrance === 'right') return `距入口 ${Math.round((1 - nx) * boxWidthCm)} cm · 距上 ${yCm} cm`
  return `距左 ${xCm} cm · 距上 ${yCm} cm`
}

export function getEntranceEdgeHints(entrance: EntranceSide = 'none'): {
  top: string | null
  bottom: string | null
} {
  if (entrance === 'top') return { top: '入口侧', bottom: '后壁内侧' }
  if (entrance === 'bottom') return { top: '后壁内侧', bottom: '入口侧' }
  if (entrance === 'left') return { top: '左侧入口', bottom: null }
  if (entrance === 'right') return { top: '右侧入口', bottom: null }
  return { top: null, bottom: null }
}

export type NormToPixelFn = (nx: number, ny: number) => [number, number]
export type PixelToNormFn = (px: number, py: number) => [number, number]

function solveProjectiveHomography(
  src: [number, number][],
  dst: [number, number][]
): ((u: number, v: number) => [number, number]) | null {
  if (!src || !dst || src.length !== 4 || dst.length !== 4) return null
  const A: number[][] = []
  const b: number[] = []
  for (let i = 0; i < 4; i++) {
    const [u, v] = src[i]
    const [x, y] = dst[i]
    A.push([u, v, 1, 0, 0, 0, -x * u, -x * v])
    b.push(x)
    A.push([0, 0, 0, u, v, 1, -y * u, -y * v])
    b.push(y)
  }

  const n = 8
  const M = A.map((row, idx) => [...row, b[idx]])
  for (let col = 0; col < n; col++) {
    let pivot = col
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r
    }
    if (Math.abs(M[pivot][col]) < 1e-9) return null
    ;[M[col], M[pivot]] = [M[pivot], M[col]]
    const div = M[col][col]
    for (let c = col; c <= n; c++) M[col][c] /= div
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const f = M[r][col]
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c]
    }
  }
  const h = M.map((row) => row[n])
  return (u: number, v: number): [number, number] => {
    const denom = h[6] * u + h[7] * v + 1.0
    if (Math.abs(denom) < 1e-9) return [-1, -1]
    return [(h[0] * u + h[1] * v + h[2]) / denom, (h[3] * u + h[4] * v + h[5]) / denom]
  }
}

/**
 * Exact projective homography from normalized [0,1]^2 -> pixel coordinates
 */
export function computeNormToPixelHomography(corners: [number, number][]): NormToPixelFn | null {
  const unit: [number, number][] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ]
  return solveProjectiveHomography(unit, corners)
}

/**
 * Inverse projective homography from pixel coordinates -> normalized [0,1]^2 litter box plane
 */
export function computePixelToNormHomography(corners: [number, number][]): PixelToNormFn | null {
  const unit: [number, number][] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ]
  return solveProjectiveHomography(corners, unit)
}

export interface GridOverlayGeometry {
  outerPoints: string
  innerLines: { x1: number; y1: number; x2: number; y2: number }[]
  labels: { cell: string; x: number; y: number }[]
}

export function buildGridOverlay(corners: [number, number][]): {
  fn: NormToPixelFn | null
  geometry: GridOverlayGeometry
} {
  const fn = computeNormToPixelHomography(corners)
  if (!fn) {
    return {
      fn: null,
      geometry: { outerPoints: '', innerLines: [], labels: [] },
    }
  }
  const outerPoints = corners.map((p) => `${p[0]},${p[1]}`).join(' ')
  const innerLines: { x1: number; y1: number; x2: number; y2: number }[] = []
  for (const t of [1 / 3, 2 / 3]) {
    const [x1, y1] = fn(t, 0)
    const [x2, y2] = fn(t, 1)
    innerLines.push({ x1, y1, x2, y2 })
    const [x3, y3] = fn(0, t)
    const [x4, y4] = fn(1, t)
    innerLines.push({ x1: x3, y1: y3, x2: x4, y2: y4 })
  }
  const labels: { cell: string; x: number; y: number }[] = []
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const [x, y] = fn((c + 0.5) / 3, (r + 0.5) / 3)
      labels.push({ cell: `R${r + 1}C${c + 1}`, x, y })
    }
  }
  return { fn, geometry: { outerPoints, innerLines, labels } }
}

export function cellToPolygonPoints(cell: string | null | undefined, fn: NormToPixelFn | null): string {
  if (!cell || !fn) return ''
  const m = cell.match(/^R([1-3])C([1-3])$/)
  if (!m) return ''
  const r = Number(m[1]) - 1
  const c = Number(m[2]) - 1
  return [fn(c / 3, r / 3), fn((c + 1) / 3, r / 3), fn((c + 1) / 3, (r + 1) / 3), fn(c / 3, (r + 1) / 3)]
    .map((p) => `${p[0]},${p[1]}`)
    .join(' ')
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return '暂无'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso.replace('T', ' ').slice(0, 19)
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
}

export function formatShortTime(iso: string | null | undefined): string {
  if (!iso) return '暂无'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso.slice(11, 16)
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
}

export function normToGridCell(nx: number, ny: number): string {
  const c = Math.max(0, Math.min(2, Math.floor(nx * 3)))
  const r = Math.max(0, Math.min(2, Math.floor(ny * 3)))
  return `R${r + 1}C${c + 1}`
}

export function gridCellToCenterNorm(cell: string | null | undefined): [number, number] {
  if (cell) {
    const m = cell.match(/^R([1-3])C([1-3])$/)
    if (m) {
      return [(Number(m[2]) - 0.5) / 3, (Number(m[1]) - 0.5) / 3]
    }
  }
  return [0.5, 0.5]
}

export interface CellMarker {
  cell: string
  type: 'urine' | 'feces' | 'unknown'
}

export function getEventCellMarkers(ev: EliminationEvent): CellMarker[] {
  const loc = ev.location
  if (!loc) return []
  const fb = loc.multi_frame_stats?.manual_feedback
  if (Array.isArray(fb) && fb.length > 0) {
    return fb
      .filter((item) => item.cell in CELL_POSITION_NAMES)
      .map((item) => ({ cell: item.cell, type: item.type }))
  }
  const cell = loc.manual_feedback_cell || loc.grid_cell
  if (!cell || !(cell in CELL_POSITION_NAMES)) return []
  if (ev.excretion_type === 'both') {
    return [
      { cell, type: 'urine' },
      { cell, type: 'feces' },
    ]
  }
  const type =
    ev.excretion_type === 'urine' || ev.excretion_type === 'feces'
      ? ev.excretion_type
      : 'unknown'
  return [{ cell, type }]
}

export function formatEventCell(ev: EliminationEvent): string {
  const loc = ev.location
  if (!loc) return '未定位'
  const fb = loc.multi_frame_stats?.manual_feedback
  if (Array.isArray(fb) && fb.length >= 2) {
    const u = fb.find((x) => x.type === 'urine')?.cell
    const f = fb.find((x) => x.type === 'feces')?.cell
    if (u && f) return `嘘 ${formatCellName(u)} / 噗 ${formatCellName(f)}`
  }
  const cell = loc.manual_feedback_cell || loc.grid_cell
  return formatCellName(cell)
}

export function eventMatchesCell(ev: EliminationEvent, cell: string): boolean {
  const loc = ev.location
  if (!loc) return false
  const fb = loc.multi_frame_stats?.manual_feedback
  if (Array.isArray(fb) && fb.length > 0) {
    return fb.some((item) => item.cell === cell)
  }
  if (loc.manual_feedback_cell) {
    return loc.manual_feedback_cell === cell
  }
  const bouts = loc.multi_frame_stats?.bouts
  if (Array.isArray(bouts) && bouts.length >= 2) {
    if (bouts.some((b) => b.grid_cell === cell)) return true
  }
  return loc.grid_cell === cell
}

export function excretionLabel(type: string): string {
  const map: Record<string, string> = {
    urine: '嘘嘘',
    feces: '噗噗',
    both: '嘘嘘 + 噗噗',
    unknown: '待确认',
  }
  return map[type] || type
}

export function statusLabel(status: string): string {
  const map: Record<string, string> = {
    confirmed: '确认如厕',
    visit_no_elimination: '进盆未排泄',
    suspected_straining: '疑似排尿异常',
    interrupted: '记录中断',
  }
  return map[status] || status
}

export function methodLabel(method: string | undefined): string {
  if (!method) return '未定位'
  const map: Record<string, string> = {
    pose_sand_verified: '姿态 + 砂面双重校验',
    pose_primary_broad_sand: '姿态主定位 (大面积埋砂)',
    pose_only_sand_mismatch: '高置信姿态定位',
    pose_only_no_sand_change: '纯姿态定位 (轻扰动)',
    pose_only: '纯姿态定位',
    sand_diff_fallback: '砂面差分兜底',
    manual_only: '人工校准',
    unknown: '待定位',
  }
  return map[method] || method
}
