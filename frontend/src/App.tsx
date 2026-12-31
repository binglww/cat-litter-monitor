import { useCallback, useEffect, useMemo, useState } from 'react'
import { AnimatePresence, MotionConfig, motion } from 'motion/react'
import { AlertCircle, Bell, RefreshCw } from 'lucide-react'
import { Toaster, toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { LitterThermalStage } from '@/components/LitterThermalStage'
import { RhythmTrendChart } from '@/components/RhythmTrendChart'
import { ActivityTimeline } from '@/components/ActivityTimeline'
import { EventInspectorSheet } from '@/components/EventInspectorSheet'
import { NotificationDrawer } from '@/components/NotificationDrawer'
import { LoginGate } from '@/components/SecurityView'
import { SettingsView } from '@/components/SettingsView'
import { fetchJson, saveBoxRuler } from '@/lib/api'
import {
  eventMatchesCell,
  excretionLabel,
  formatCmCoords,
  formatEventCell,
  formatShortTime,
  formatTime,
  statusLabel,
} from '@/lib/homography'
import type {
  AlertRecord,
  CalibrationConfig,
  DailyTrendPoint,
  DashboardSummary,
  EliminationEvent,
  MotionClip,
  WorkerStatus,
} from '@/lib/types'
import { cn } from '@/lib/utils'

type NavTab = 'overview' | 'history' | 'settings'
type HistoryFilter = 'all' | 'confirmed' | 'unlabeled' | 'visit_only'

const DEFAULT_SUMMARY: DashboardSummary = {
  box_ruler: null,
  today_confirmed_count: 0,
  today_urine_count: 0,
  today_feces_count: 0,
  today_visit_count: 0,
  today_avg_duration_sec: 0,
  last_elim_time: null,
  hours_since_last_elim: null,
  camera_status: 'unknown',
  camera_uptime_24h_pct: 0,
  active_alerts_count: 0,
  worker_state: 'stopped',
  total_clips_collected: 0,
  total_dataset_frames: 0,
}

const DEFAULT_CALIBRATION: CalibrationConfig = {
  box_corners: [
    [174, 136],
    [486, 178],
    [487, 429],
    [147, 412],
  ],
  frame_width: 640,
  frame_height: 480,
  drop_lambda: 0.7,
  parallax_kappa: 0.1,
}

async function loadSummary() {
  const summary = await fetchJson<DashboardSummary>('/api/summary')
  if (summary.box_ruler !== null) return summary

  const width = localStorage.getItem('clm_box_w_cm')
  const depth = localStorage.getItem('clm_box_d_cm')
  const side = localStorage.getItem('clm_entrance_side')
  if (!width || !depth) return summary

  try {
    summary.box_ruler = await saveBoxRuler({
      width_cm: Number(width),
      depth_cm: Number(depth),
      entrance_side: side === 'top' || side === 'bottom' || side === 'left' || side === 'right' ? side : 'none',
    }, true)
    localStorage.removeItem('clm_box_w_cm')
    localStorage.removeItem('clm_box_d_cm')
    localStorage.removeItem('clm_entrance_side')
  } catch {
    toast.error('旧标尺未能导入，请在「砂盆与设备」中确认后保存。')
  }
  return summary
}

function clockOf(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso.slice(11, 16)
  return d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false })
}

function dayFractionPct(iso: string): number {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return 50
  return Math.max(1.5, Math.min(98.5, ((d.getHours() * 60 + d.getMinutes()) / 1440) * 100))
}

export default function App() {
  return (
    <LoginGate>
      {(authEnabled, siteName, onSiteNameSaved) => (
        <Dashboard authEnabled={authEnabled} siteName={siteName} onSiteNameSaved={onSiteNameSaved} />
      )}
    </LoginGate>
  )
}

function Dashboard({ authEnabled, siteName, onSiteNameSaved }: {
  authEnabled: boolean
  siteName: string
  onSiteNameSaved: (name: string) => void
}) {
  const [entry] = useState(() => new URLSearchParams(window.location.search))
  const eventId = entry.get('event')
  const view = entry.get('view')
  const [activeTab, setActiveTab] = useState<NavTab>(
    eventId || view === 'history' ? 'history' : view === 'system' ? 'settings' : 'overview'
  )
  const [selectedCell, setSelectedCell] = useState<string | null>(null)
  const [historyFilter, setHistoryFilter] = useState<HistoryFilter>('all')
  const [refreshing, setRefreshing] = useState(false)
  const [notifOpen, setNotifOpen] = useState(false)
  const [stageIsLive, setStageIsLive] = useState(false)

  const [summary, setSummary] = useState<DashboardSummary>(DEFAULT_SUMMARY)
  const ruler = summary.box_ruler
  const [workerStatus, setWorkerStatus] = useState<WorkerStatus>({
    running: false,
    pose_backend: '',
    fps: 0,
    motion_ratio: 0,
    is_recording: false,
  })
  const [allAlerts, setAllAlerts] = useState<AlertRecord[]>([])
  const [events, setEvents] = useState<EliminationEvent[]>([])
  const [clips, setClips] = useState<MotionClip[]>([])
  const [calibration, setCalibration] = useState<CalibrationConfig>(DEFAULT_CALIBRATION)
  const [trends, setTrends] = useState<DailyTrendPoint[]>([])
  const [selectedEvent, setSelectedEvent] = useState<EliminationEvent | null>(null)

  useEffect(() => {
    if (!eventId) return
    fetchJson<EliminationEvent>(`/api/events/${encodeURIComponent(eventId)}`)
      .then(setSelectedEvent)
      .catch(() => toast.error('无法打开这条记录，请在历史中查看。'))
  }, [eventId])

  const unreadAlerts = useMemo(() => allAlerts.filter((a) => !a.acknowledged), [allAlerts])

  const pollStatus = useCallback(async () => {
    const [sumRes, wkRes, alRes] = await Promise.allSettled([
      fetchJson<DashboardSummary>('/api/summary'),
      fetchJson<WorkerStatus>('/api/worker-status'),
      fetchJson<AlertRecord[]>('/api/alerts?only_unacked=false&limit=50'),
    ])
    if (sumRes.status === 'fulfilled') setSummary(sumRes.value)
    if (wkRes.status === 'fulfilled') setWorkerStatus(wkRes.value)
    if (alRes.status === 'fulfilled') setAllAlerts(alRes.value)
  }, [])

  const refreshAll = useCallback(async (showToast = false) => {
    setRefreshing(true)
    const results = await Promise.allSettled([
      loadSummary(),
      fetchJson<WorkerStatus>('/api/worker-status'),
      fetchJson<AlertRecord[]>('/api/alerts?only_unacked=false&limit=50'),
      fetchJson<EliminationEvent[]>('/api/events?limit=120'),
      fetchJson<MotionClip[]>('/api/clips?limit=100'),
      fetchJson<CalibrationConfig>('/api/calibration'),
      fetchJson<DailyTrendPoint[]>('/api/analytics/trends?days=14'),
    ])

    if (results[0].status === 'fulfilled') setSummary(results[0].value)
    if (results[1].status === 'fulfilled') setWorkerStatus(results[1].value)
    if (results[2].status === 'fulfilled') setAllAlerts(results[2].value)
    if (results[3].status === 'fulfilled') setEvents(results[3].value)
    if (results[4].status === 'fulfilled') setClips(results[4].value)
    if (results[5].status === 'fulfilled') setCalibration(results[5].value)
    if (results[6].status === 'fulfilled') setTrends(results[6].value)

    if (showToast) toast.success('已同步最新数据')
    setRefreshing(false)
  }, [])

  useEffect(() => {
    refreshAll(false)
  }, [refreshAll])

  useEffect(() => {
    const fast = (activeTab === 'overview' && stageIsLive) || activeTab === 'settings'
    const timer = window.setInterval(pollStatus, fast ? 2500 : 15000)
    return () => window.clearInterval(timer)
  }, [activeTab, pollStatus, stageIsLive])

  async function handleAckAlert(id: number) {
    try {
      await fetchJson(`/api/alerts/${id}/ack`, { method: 'POST' })
      setAllAlerts((prev) =>
        prev.map((a) => (a.id === id ? { ...a, acknowledged: true } : a))
      )
    } catch (err) {
      toast.error(`操作失败：${err instanceof Error ? err.message : String(err)}`)
    }
  }

  async function handleAckAllAlerts() {
    const ids = unreadAlerts.map((a) => a.id)
    if (ids.length === 0) return
    await Promise.allSettled(ids.map((id) => fetchJson(`/api/alerts/${id}/ack`, { method: 'POST' })))
    setAllAlerts((prev) => prev.map((a) => ({ ...a, acknowledged: true })))
    toast.success(`已将 ${ids.length} 条通知标为已读`)
  }

  const timelineEvents = useMemo(() => {
    if (!selectedCell) return events.slice(0, 25)
    return events.filter((ev) => eventMatchesCell(ev, selectedCell))
  }, [events, selectedCell])

  const filteredHistoryEvents = useMemo(() => {
    return events.filter((ev) => {
      if (historyFilter === 'confirmed') return ev.status === 'confirmed'
      if (historyFilter === 'unlabeled') {
        return ev.status === 'confirmed' && ev.excretion_type === 'unknown'
      }
      if (historyFilter === 'visit_only') return ev.status === 'visit_no_elimination'
      return true
    })
  }, [events, historyFilter])

  const todayVisits = useMemo(() => {
    const now = new Date()
    const key = `${now.getFullYear()}-${now.getMonth()}-${now.getDate()}`
    return events
      .filter((ev) => {
        const d = new Date(ev.enter_time)
        return `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}` === key
      })
      .sort((a, b) => new Date(a.enter_time).getTime() - new Date(b.enter_time).getTime())
  }, [events])

  const nowDayPct = useMemo(() => {
    const now = new Date()
    return Math.min(100, ((now.getHours() * 60 + now.getMinutes()) / 1440) * 100)
  }, [])

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-dvh bg-[#fcfcfb] text-[#121212]">
        <Toaster position="bottom-right" richColors={false} />

        {/* Single-Line Borderless Editorial Masthead */}
        <header className="sticky top-0 z-30 border-b border-black/[0.08] bg-[#fcfcfb]/90 backdrop-blur-md">
          <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-4 px-5 sm:px-9">
            <button
              type="button"
              onClick={() => setActiveTab('overview')}
              className="min-w-0 truncate text-[1.125rem] font-semibold tracking-[-0.025em] text-[#121212] cursor-pointer"
              title={siteName}
            >
              {siteName}
            </button>

            <div className="flex shrink-0 items-center gap-2 sm:gap-7">
              <SegmentedControl<NavTab>
                layoutId="editorial-baseline-nav"
                className="max-sm:gap-4"
                size="nav"
                options={[
                  { value: 'overview', label: '概览' },
                  { value: 'history', label: '历史' },
                  { value: 'settings', label: '设置' },
                ]}
                value={activeTab}
                onChange={setActiveTab}
              />

              <div className="flex items-center gap-1 sm:gap-2.5">
                {/* Notification Bell with Unread Attention Indicator */}
                <button
                  type="button"
                  onClick={() => setNotifOpen(true)}
                  aria-label="消息通知"
                  className={cn(
                    'relative inline-flex items-center gap-1.5 rounded-full px-2 py-1 text-ui-sm transition-colors duration-150 cursor-pointer',
                    unreadAlerts.length > 0
                      ? 'text-[#d93829] hover:bg-[#d93829]/[0.07]'
                      : 'text-[#73736e] hover:text-[#121212]'
                  )}
                >
                  <span className="relative">
                    <Bell className="h-4 w-4" />
                    {unreadAlerts.length > 0 && (
                      <span className="absolute -right-0.5 -top-0.5 flex h-2 w-2">
                        <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#e85d2a] opacity-60" />
                        <span className="relative inline-flex h-2 w-2 rounded-full bg-[#d93829]" />
                      </span>
                    )}
                  </span>
                  {unreadAlerts.length > 0 && (
                    <span className="font-semibold tabular">{unreadAlerts.length}</span>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => refreshAll(true)}
                  disabled={refreshing}
                  aria-label="刷新"
                  className="p-1.5 text-[#73736e] transition-colors duration-150 hover:text-[#121212] disabled:opacity-40 cursor-pointer"
                >
                  <RefreshCw className={cn('h-3.5 w-3.5', refreshing && 'animate-spin')} />
                </button>
              </div>
            </div>
          </div>
        </header>

        {/* Continuous Open Canvas Container */}
        <main className="mx-auto w-full max-w-[1360px] px-5 sm:px-9">
          {/* Unmissable Single-Line Reminder Bar when Unread Alerts Exist */}
          {unreadAlerts.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#e85d2a]/25 bg-[#fdf5f2] -mx-5 sm:-mx-9 px-5 sm:px-9 py-2.5 text-ui-sm">
              <button
                type="button"
                onClick={() => setNotifOpen(true)}
                className="flex min-w-0 flex-1 items-center gap-2 text-left text-[#121212] hover:opacity-80 cursor-pointer"
              >
                <AlertCircle className="h-4 w-4 shrink-0 text-[#d93829]" />
                <span className="truncate font-medium">{unreadAlerts[0].message}</span>
                <span className="hidden shrink-0 text-[#73736e] tabular sm:inline">
                  ({formatShortTime(unreadAlerts[0].created_at)})
                </span>
                {unreadAlerts.length > 1 && (
                  <span className="hidden shrink-0 font-medium text-[#d93829] tabular sm:inline">
                    · 另有 {unreadAlerts.length - 1} 条未读
                  </span>
                )}
              </button>

              <div className="flex items-center gap-4 shrink-0">
                <button
                  type="button"
                  onClick={() => setNotifOpen(true)}
                  className="font-medium text-[#121212] underline underline-offset-4 hover:text-[#e85d2a] cursor-pointer"
                >
                  查看全部 ({unreadAlerts.length})
                </button>
                <button
                  type="button"
                  onClick={() => handleAckAlert(unreadAlerts[0].id)}
                  className="text-[#73736e] hover:text-[#121212] cursor-pointer"
                >
                  忽略此条
                </button>
              </div>
            </div>
          )}

          <AnimatePresence mode="wait">
            {activeTab === 'overview' && (
              <motion.div
                key="overview"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
              >
                {/* 1. Open Monumental Typographic Strip + 24-Hour Ruled Time Axis */}
                <section className="grid grid-cols-1 lg:grid-cols-12 items-end gap-8 border-b border-black/[0.08] py-7">
                  <div className="lg:col-span-7 grid grid-cols-4 items-end gap-2 sm:flex sm:flex-wrap sm:gap-x-10 xl:gap-x-12 sm:gap-y-5">
                    <div className="min-w-0">
                      <div className="truncate text-ui-sm text-[#73736e]">今日如厕</div>
                      <div className="mt-1.5 flex items-baseline gap-1 sm:gap-1.5 tabular">
                        <span className="text-hero-num text-[#121212]">
                          {summary.today_confirmed_count}
                        </span>
                        <span className="text-ui-sm sm:text-ui-body text-[#73736e] whitespace-nowrap">
                          次<span className="hidden sm:inline"> / 进盆 {summary.today_visit_count}</span>
                        </span>
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="flex items-center gap-1 sm:gap-2 text-ui-sm text-[#73736e] whitespace-nowrap">
                        <span className="inline-flex items-center gap-1">
                          <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#1f8a5b]" />
                          <span className="sm:hidden">嘘</span>
                          <span className="hidden sm:inline">今日嘘嘘</span>
                        </span>
                        <span className="text-black/20">/</span>
                        <span className="inline-flex items-center gap-1">
                          <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#e85d2a]" />
                          <span className="sm:hidden">噗</span>
                          <span className="hidden sm:inline">噗噗</span>
                        </span>
                      </div>
                      <div className="mt-1.5 flex items-baseline gap-1 sm:gap-2 tabular whitespace-nowrap">
                        <span className="text-hero-num text-[#121212]">
                          {summary.today_urine_count}
                        </span>
                        <span className="text-ui-sm sm:text-ui-heading font-normal text-[#a8a8a2]">/</span>
                        <span className="text-hero-num text-[#121212]">
                          {summary.today_feces_count}
                        </span>
                        <span className="hidden sm:inline text-ui-body text-[#73736e]">次</span>
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="truncate text-ui-sm text-[#73736e]">
                        <span className="sm:hidden">距上次</span>
                        <span className="hidden sm:inline">距上次排泄</span>
                      </div>
                      <div className="mt-1.5 flex items-baseline gap-0.5 sm:gap-1.5 tabular whitespace-nowrap">
                        <span className="text-hero-num text-[#121212]">
                          {summary.hours_since_last_elim !== null
                            ? summary.hours_since_last_elim.toFixed(1)
                            : '--'}
                        </span>
                        {summary.hours_since_last_elim !== null && (
                          <span className="text-ui-sm sm:text-ui-body text-[#73736e]">
                            <span className="sm:hidden">时</span>
                            <span className="hidden sm:inline">小时</span>
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="truncate text-ui-sm text-[#73736e]">
                        <span className="sm:hidden">平均时长</span>
                        <span className="hidden sm:inline">平均排泄时长</span>
                      </div>
                      <div className="mt-1.5 flex items-baseline gap-0.5 sm:gap-1.5 tabular whitespace-nowrap">
                        <span className="text-hero-num text-[#121212]">
                          {Math.round(summary.today_avg_duration_sec)}
                        </span>
                        <span className="text-ui-sm sm:text-ui-body text-[#73736e]">秒</span>
                      </div>
                    </div>
                  </div>

                  <div className="lg:col-span-5 space-y-3">
                    <div className="flex items-center justify-between text-ui-sm text-[#73736e] tabular">
                      <span className="font-medium text-[#121212]">今日时刻轴</span>
                      <span>00:00 · 06:00 · 12:00 · 18:00 · 24:00</span>
                    </div>

                    <div className="relative h-3 flex items-center">
                      <div className="h-px w-full bg-black/[0.12]" />
                      <div
                        className="absolute left-0 h-[1.5px] bg-[#121212]/45"
                        style={{ width: `${nowDayPct}%` }}
                      />
                      {todayVisits.map((ev) => {
                        const isConfirmed = ev.status === 'confirmed'
                        const isPoop =
                          ev.excretion_type === 'feces' || ev.excretion_type === 'both'
                        return (
                          <button
                            key={ev.event_id}
                            type="button"
                            onClick={() => setSelectedEvent(ev)}
                            title={`${clockOf(ev.enter_time)} · ${
                              isConfirmed
                                ? excretionLabel(ev.excretion_type)
                                : statusLabel(ev.status)
                            }`}
                            style={{ left: `${dayFractionPct(ev.enter_time)}%` }}
                            className={cn(
                              'absolute top-1/2 -translate-x-1/2 -translate-y-1/2 h-3 w-3 rounded-full border-2 border-[#fcfcfb] cursor-pointer transition-transform duration-150 hover:scale-125',
                              !isConfirmed
                                ? 'bg-[#8e8e88]'
                                : isPoop
                                  ? 'bg-[#e85d2a]'
                                  : 'bg-[#1f8a5b]'
                            )}
                          />
                        )
                      })}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-ui-sm tabular">
                      {todayVisits.length === 0 ? (
                        <span className="text-[#73736e]">今日尚无进盆记录</span>
                      ) : (
                        todayVisits.map((ev) => {
                          const isConfirmed = ev.status === 'confirmed'
                          const isPoop =
                            ev.excretion_type === 'feces' || ev.excretion_type === 'both'
                          const isUrine = ev.excretion_type === 'urine'
                          return (
                            <button
                              key={ev.event_id}
                              type="button"
                              onClick={() => setSelectedEvent(ev)}
                              className="inline-flex items-center gap-1.5 text-[#121212] hover:opacity-70 cursor-pointer"
                            >
                              <span
                                className={cn(
                                  'h-1.5 w-1.5 rounded-full',
                                  !isConfirmed
                                    ? 'bg-[#a8a8a2]'
                                    : isPoop
                                      ? 'bg-[#e85d2a]'
                                      : isUrine
                                        ? 'bg-[#1f8a5b]'
                                        : 'bg-[#121212]'
                                )}
                              />
                              <span className="font-medium">{clockOf(ev.enter_time)}</span>
                              <span className="text-[#73736e]">
                                {isConfirmed ? excretionLabel(ev.excretion_type) : '进盆'}
                              </span>
                            </button>
                          )
                        })
                      )}
                    </div>
                  </div>
                </section>

                {/* 2. Open Asymmetric Split: Single 1px Vertical Divider */}
                <section className="grid grid-cols-1 lg:grid-cols-12 lg:divide-x lg:divide-black/[0.08]">
                  <div className="lg:col-span-7 py-8 lg:pr-10">
                    <LitterThermalStage
                      events={events}
                      calibration={calibration}
                      summary={summary}
                      workerStatus={workerStatus}
                      selectedCell={selectedCell}
                      onSelectCell={setSelectedCell}
                      onSelectEvent={setSelectedEvent}
                      onLiveModeChange={setStageIsLive}
                    />
                  </div>

                  <div className="lg:col-span-5 py-8 lg:pl-10 flex flex-col divide-y divide-black/[0.08] border-t lg:border-t-0 border-black/[0.08]">
                    <RhythmTrendChart trends={trends} />

                    <ActivityTimeline
                      events={timelineEvents}
                      ruler={ruler}
                      selectedCell={selectedCell}
                      onClearCell={() => setSelectedCell(null)}
                      onSelectEvent={setSelectedEvent}
                      onOpenAllHistory={() => setActiveTab('history')}
                    />
                  </div>
                </section>
              </motion.div>
            )}

            {activeTab === 'history' && (
              <motion.div
                key="history"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
                className="py-8"
              >
                <div className="mb-6 flex flex-wrap items-baseline justify-between gap-4">
                  <h2 className="text-ui-heading text-[#121212]">历史记录</h2>
                  <SegmentedControl<HistoryFilter>
                    layoutId="history-filter"
                    options={[
                      { value: 'all', label: '全部', count: events.length },
                      {
                        value: 'confirmed',
                        label: '有效排泄',
                        count: events.filter((e) => e.status === 'confirmed').length,
                      },
                      {
                        value: 'unlabeled',
                        label: '待确认',
                        count: events.filter(
                          (e) => e.status === 'confirmed' && e.excretion_type === 'unknown'
                        ).length,
                      },
                      {
                        value: 'visit_only',
                        label: '仅进盆',
                        count: events.filter((e) => e.status === 'visit_no_elimination').length,
                      },
                    ]}
                    value={historyFilter}
                    onChange={setHistoryFilter}
                  />
                </div>

                {filteredHistoryEvents.length === 0 ? (
                  <div className="py-16 text-ui-sm text-[#73736e]">暂无匹配记录</div>
                ) : (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>现场</TableHead>
                        <TableHead>时间</TableHead>
                        <TableHead>类型</TableHead>
                        <TableHead>方位与坐标</TableHead>
                        <TableHead>时长</TableHead>
                        <TableHead className="text-right">操作</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {filteredHistoryEvents.map((ev) => {
                        const thumb =
                          ev.snapshot_squat || ev.snapshot_after || ev.snapshot_enter
                        const cell = formatEventCell(ev)
                        const loc = ev.location
                        const cmText =
                          ruler && loc && loc.x !== null && loc.y !== null
                            ? formatCmCoords(loc.x, loc.y, ruler)
                            : null
                        return (
                          <TableRow
                            key={ev.event_id}
                            onClick={() => setSelectedEvent(ev)}
                            className="cursor-pointer"
                          >
                            <TableCell className="w-20">
                              {thumb ? (
                                <img
                                  src={`/api/snapshots/${thumb}`}
                                  alt="快照"
                                  className="h-11 w-15 rounded-[4px] object-cover"
                                />
                              ) : (
                                <div className="h-11 w-15 rounded-[4px] bg-[#eeeeea]" />
                              )}
                            </TableCell>
                            <TableCell className="font-medium tabular">
                              {formatTime(ev.enter_time)}
                            </TableCell>
                            <TableCell>
                              <span
                                className={cn(
                                  'font-medium',
                                  ev.status === 'confirmed' && ev.excretion_type === 'unknown'
                                    ? 'text-[#e85d2a]'
                                    : 'text-[#121212]'
                                )}
                              >
                                {ev.status === 'confirmed'
                                  ? excretionLabel(ev.excretion_type)
                                  : statusLabel(ev.status)}
                              </span>
                            </TableCell>
                            <TableCell className="tabular">
                              <div className="font-medium text-[#121212]">{cell}</div>
                              {cmText && <div className="text-[#73736e]">{cmText}</div>}
                            </TableCell>
                            <TableCell className="text-[#73736e] tabular">
                              {ev.duration_sec}s / {ev.total_visit_sec}s
                            </TableCell>
                            <TableCell className="text-right">
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setSelectedEvent(ev)
                                }}
                              >
                                查看
                              </Button>
                            </TableCell>
                          </TableRow>
                        )
                      })}
                    </TableBody>
                  </Table>
                )}
              </motion.div>
            )}

            {activeTab === 'settings' && (
              <motion.div
                key="settings"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
              >
                <SettingsView
                  initialSection={view === 'system' ? 'system' : undefined}
                  authEnabled={authEnabled}
                  onSiteNameSaved={onSiteNameSaved}
                  calibration={calibration}
                  workerStatus={workerStatus}
                  summary={summary}
                  alerts={unreadAlerts}
                  clips={clips}
                  onRulerSaved={(box_ruler) => setSummary((prev) => ({ ...prev, box_ruler }))}
                  onCalibrationSaved={(next) => setCalibration(next)}
                  onAckAlert={handleAckAlert}
                />
              </motion.div>
            )}
          </AnimatePresence>
        </main>

        <EventInspectorSheet
          event={selectedEvent}
          calibration={calibration}
          clips={clips}
          ruler={ruler}
          onClose={() => {
            setSelectedEvent(null)
            if (eventId) window.history.replaceState(null, '', window.location.pathname)
          }}
          onUpdated={(updated) => {
            setSelectedEvent(updated)
            refreshAll(false)
          }}
        />

        <NotificationDrawer
          open={notifOpen}
          onOpenChange={setNotifOpen}
          alerts={allAlerts}
          onAckOne={handleAckAlert}
          onAckAll={handleAckAllAlerts}
        />
      </div>
    </MotionConfig>
  )
}
