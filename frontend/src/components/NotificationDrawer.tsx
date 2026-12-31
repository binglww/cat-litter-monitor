import { useMemo, useState } from 'react'
import { AlertCircle, CheckCheck, Info } from 'lucide-react'
import { Sheet } from '@/components/ui/sheet'
import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { formatTime } from '@/lib/homography'
import type { AlertRecord } from '@/lib/types'
import { cn } from '@/lib/utils'

interface NotificationDrawerProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  alerts: AlertRecord[]
  onAckOne: (id: number) => Promise<void>
  onAckAll: () => Promise<void>
}

function severityMeta(sev: AlertRecord['severity']) {
  if (sev === 'critical') return { label: '紧急', color: 'text-[#d93829]', dot: 'bg-[#d93829]' }
  if (sev === 'warning') return { label: '提醒', color: 'text-[#e85d2a]', dot: 'bg-[#e85d2a]' }
  return { label: '通知', color: 'text-[#73736e]', dot: 'bg-[#73736e]' }
}

export function NotificationDrawer({
  open,
  onOpenChange,
  alerts,
  onAckOne,
  onAckAll,
}: NotificationDrawerProps) {
  const [tab, setTab] = useState<'unread' | 'all'>('unread')
  const [ackingAll, setAckingAll] = useState(false)

  const unreadAlerts = useMemo(() => alerts.filter((a) => !a.acknowledged), [alerts])
  const visibleAlerts = tab === 'unread' ? unreadAlerts : alerts

  async function handleAckAll() {
    setAckingAll(true)
    try {
      await onAckAll()
    } finally {
      setAckingAll(false)
    }
  }

  return (
    <Sheet
      open={open}
      onOpenChange={onOpenChange}
      title="消息通知"
      meta={unreadAlerts.length > 0 ? `${unreadAlerts.length} 条未读提醒` : '当前无未读提醒'}
    >
      <div className="flex items-center justify-between gap-3 border-b border-black/[0.08] px-7 py-3.5">
        <SegmentedControl<'unread' | 'all'>
          layoutId="notif-filter"
          options={[
            { value: 'unread', label: '未读', count: unreadAlerts.length },
            { value: 'all', label: '全部记录', count: alerts.length },
          ]}
          value={tab}
          onChange={setTab}
        />

        {unreadAlerts.length > 0 && (
          <Button variant="ghost" size="sm" onClick={handleAckAll} disabled={ackingAll}>
            <CheckCheck className="h-3.5 w-3.5" />
            <span>{ackingAll ? '处理中...' : '全部已读'}</span>
          </Button>
        )}
      </div>

      {visibleAlerts.length === 0 ? (
        <div className="px-7 py-16 text-center text-ui-sm text-[#73736e]">
          {tab === 'unread' ? '所有通知都已处理完毕' : '暂无历史通知记录'}
        </div>
      ) : (
        <div className="divide-y divide-black/[0.07]">
          {visibleAlerts.map((al) => {
            const meta = severityMeta(al.severity)
            return (
              <div
                key={al.id}
                className={cn(
                  'px-7 py-4 transition-colors duration-150',
                  !al.acknowledged ? 'bg-black/[0.015]' : 'opacity-65'
                )}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2 text-ui-sm">
                    {al.severity === 'info' ? (
                      <Info className="h-3.5 w-3.5 text-[#73736e]" />
                    ) : (
                      <AlertCircle className={cn('h-3.5 w-3.5', meta.color)} />
                    )}
                    <span className={cn('font-medium', meta.color)}>{meta.label}</span>
                    <span className="text-[#9c9c95] tabular">{formatTime(al.created_at)}</span>
                  </div>

                  {!al.acknowledged ? (
                    <button
                      type="button"
                      onClick={() => onAckOne(al.id)}
                      className="text-ui-sm font-medium text-[#121212] underline underline-offset-4 hover:text-[#e85d2a] cursor-pointer shrink-0"
                    >
                      标为已读
                    </button>
                  ) : (
                    <span className="text-ui-sm text-[#9c9c95] shrink-0">已读</span>
                  )}
                </div>

                <p className="mt-1.5 text-ui-body text-[#121212]">{al.message}</p>
              </div>
            )
          })}
        </div>
      )}
    </Sheet>
  )
}
