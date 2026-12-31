import { ArrowUpRight } from 'lucide-react'
import {
  ALL_CELLS,
  type CellMarker,
  excretionLabel,
  formatCmCoords,
  formatEventCell,
  getCellPositionNames,
  getEventCellMarkers,
  statusLabel,
} from '@/lib/homography'
import type { BoxRuler, EliminationEvent } from '@/lib/types'
import { cn } from '@/lib/utils'

function MiniGridMap({ markers, label }: { markers: CellMarker[]; label: string }) {
  return (
    <div
      title={label}
      aria-label={label}
      className="grid h-7 w-9 shrink-0 grid-cols-3 grid-rows-3 gap-[2px] rounded-[3px] border border-black/[0.14] bg-[#f7f7f4] p-[2px]"
    >
      {ALL_CELLS.map((cell) => {
        const hits = markers.filter((m) => m.cell === cell)
        const hasUrine = hits.some((m) => m.type === 'urine')
        const hasFeces = hits.some((m) => m.type === 'feces')
        const hasUnknown = hits.some((m) => m.type === 'unknown')
        const isDual = hasUrine && hasFeces
        return (
          <span
            key={cell}
            style={
              isDual
                ? { background: 'linear-gradient(135deg, #1f8a5b 50%, #e85d2a 50%)' }
                : undefined
            }
            className={cn(
              'rounded-[1px]',
              isDual
                ? ''
                : hasFeces
                  ? 'bg-[#e85d2a]'
                  : hasUrine
                    ? 'bg-[#1f8a5b]'
                    : hasUnknown
                      ? 'bg-[#121212]'
                      : 'bg-black/[0.06]'
            )}
          />
        )
      })}
    </div>
  )
}

interface ActivityTimelineProps {
  events: EliminationEvent[]
  ruler: BoxRuler | null
  selectedCell: string | null
  onClearCell: () => void
  onSelectEvent: (ev: EliminationEvent) => void
  onOpenAllHistory: () => void
}

function formatCompactTimestamp(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso.slice(5, 16).replace('T', ' ')
  const now = new Date()
  const isToday =
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate()
  const yest = new Date(now.getTime() - 86400 * 1000)
  const isYest =
    d.getFullYear() === yest.getFullYear() &&
    d.getMonth() === yest.getMonth() &&
    d.getDate() === yest.getDate()

  const hm = d.toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
  if (isToday) return `今天 ${hm}`
  if (isYest) return `昨天 ${hm}`
  return `${d.getMonth() + 1}月${d.getDate()}日 ${hm}`
}

export function ActivityTimeline({
  events,
  ruler,
  selectedCell,
  onClearCell,
  onSelectEvent,
  onOpenAllHistory,
}: ActivityTimelineProps) {
  const cellNames = getCellPositionNames(ruler?.entrance_side)

  return (
    <section className="pt-7">
      <div className="mb-3 flex items-baseline justify-between">
        <h2 className="text-ui-heading text-[#121212]">
          {selectedCell ? `${cellNames[selectedCell]}记录` : '最近现场'}
        </h2>
        {selectedCell ? (
          <button
            type="button"
            onClick={onClearCell}
            className="text-ui-sm font-medium text-[#e85d2a] hover:opacity-80 cursor-pointer"
          >
            显示全部
          </button>
        ) : (
          <button
            type="button"
            onClick={onOpenAllHistory}
            className="text-ui-sm text-[#73736e] hover:text-[#121212] cursor-pointer"
          >
            查看全部
          </button>
        )}
      </div>

      {events.length === 0 ? (
        <div className="py-10 text-ui-sm text-[#73736e]">暂无对应记录</div>
      ) : (
        <div className="divide-y divide-black/[0.07] border-t border-black/[0.07]">
          {events.slice(0, 6).map((ev) => {
            const isConfirmed = ev.status === 'confirmed'
            const isPoop = ev.excretion_type === 'feces' || ev.excretion_type === 'both'
            const isUrine = ev.excretion_type === 'urine'
            const thumb = ev.snapshot_squat || ev.snapshot_after || ev.snapshot_enter
            const loc = ev.location
            const cellName = formatEventCell(ev)
            const markers = isConfirmed ? getEventCellMarkers(ev) : []
            const cmHint =
              ruler && loc && loc.x !== null && loc.y !== null
                ? formatCmCoords(loc.x, loc.y, ruler)
                : null

            return (
              <button
                key={ev.event_id}
                type="button"
                onClick={() => onSelectEvent(ev)}
                className="group flex w-full items-center justify-between gap-4 py-3.5 text-left transition-opacity duration-150 hover:opacity-75 cursor-pointer"
              >
                <div className="flex min-w-0 flex-1 items-center gap-3.5">
                  {thumb ? (
                    <img
                      src={`/api/snapshots/${thumb}`}
                      alt="现场"
                      className="h-12 w-16 shrink-0 rounded-[4px] object-cover"
                    />
                  ) : (
                    <div className="h-12 w-16 shrink-0 rounded-[4px] bg-[#eeeeea]" />
                  )}

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={cn(
                          'h-1.5 w-1.5 rounded-full shrink-0',
                          !isConfirmed
                            ? 'bg-[#a8a8a2]'
                            : isPoop
                              ? 'bg-[#e85d2a]'
                              : isUrine
                                ? 'bg-[#1f8a5b]'
                                : 'bg-[#121212]'
                        )}
                      />
                      <span className="text-ui-body font-medium text-[#121212] truncate">
                        {isConfirmed
                          ? `${excretionLabel(ev.excretion_type)} · ${cellName}`
                          : statusLabel(ev.status)}
                      </span>
                    </div>

                    <div className="mt-0.5 truncate text-ui-sm text-[#73736e] tabular">
                      {isConfirmed ? `${ev.duration_sec}s` : `停留 ${ev.total_visit_sec}s`}
                      {cmHint ? ` · ${cmHint}` : ''}
                      {isConfirmed && ev.excretion_type === 'unknown' ? ' · 待确认' : ''}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-3 shrink-0">
                  {markers.length > 0 && <MiniGridMap markers={markers} label={cellName} />}
                  <span className="text-ui-sm text-[#73736e] tabular">
                    {formatCompactTimestamp(ev.enter_time)}
                  </span>
                  <ArrowUpRight className="h-3.5 w-3.5 text-[#a8a8a2] transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[#121212]" />
                </div>
              </button>
            )
          })}
        </div>
      )}
    </section>
  )
}
