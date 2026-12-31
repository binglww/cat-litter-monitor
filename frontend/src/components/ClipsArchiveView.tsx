import { useMemo, useState } from 'react'
import { Download, Play } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { SegmentedControl } from '@/components/ui/segmented-control'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { formatTime } from '@/lib/homography'
import type { MotionClip } from '@/lib/types'

interface ClipsArchiveViewProps {
  clips: MotionClip[]
}

export function ClipsArchiveView({ clips }: ClipsArchiveViewProps) {
  const [filter, setFilter] = useState<'all' | 'linked'>('all')
  const [selectedClip, setSelectedClip] = useState<MotionClip | null>(null)
  const [playError, setPlayError] = useState(false)

  const filteredClips = useMemo(() => {
    if (filter === 'linked') return clips.filter((c) => Boolean(c.event_id))
    return clips
  }, [clips, filter])

  return (
    <>
      <div className="">
        <div className="flex pb-3">
          <SegmentedControl
            layoutId="clips-filter"
            options={[
              { value: 'all', label: '全部', count: clips.length },
              {
                value: 'linked',
                label: '关联事件',
                count: clips.filter((c) => Boolean(c.event_id)).length,
              },
            ]}
            value={filter}
            onChange={setFilter}
          />
        </div>

        {filteredClips.length === 0 ? (
          <div className="px-6 py-14 text-center text-ui-sm text-[#686873]">暂无录像片段</div>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>采集时间</TableHead>
                <TableHead>时长</TableHead>
                <TableHead className="hidden sm:table-cell">帧数</TableHead>
                <TableHead className="hidden sm:table-cell">抽帧</TableHead>
                <TableHead className="hidden sm:table-cell">峰值运动</TableHead>
                <TableHead className="text-right">操作</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {filteredClips.map((c) => (
                <TableRow key={c.id}>
                  <TableCell className="tabular">
                    <span className="font-medium">{formatTime(c.created_at)}</span>
                    <div className="mt-1 text-[#686862] sm:hidden">
                      {c.frame_count} 帧 · 抽帧 {c.extracted_frames} · 峰值 {(c.peak_motion_ratio * 100).toFixed(1)}%
                    </div>
                  </TableCell>
                  <TableCell className="tabular whitespace-nowrap">{c.duration_sec} s</TableCell>
                  <TableCell className="hidden sm:table-cell tabular">{c.frame_count}</TableCell>
                  <TableCell className="hidden sm:table-cell tabular">{c.extracted_frames}</TableCell>
                  <TableCell className="hidden sm:table-cell tabular">{(c.peak_motion_ratio * 100).toFixed(1)}%</TableCell>
                  <TableCell className="text-right">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => {
                        setPlayError(false)
                        setSelectedClip(c)
                      }}
                    >
                      <Play className="h-3.5 w-3.5" />
                      <span>回放</span>
                    </Button>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </div>

      <Dialog
        open={Boolean(selectedClip)}
        onOpenChange={(open) => {
          if (!open) setSelectedClip(null)
        }}
      >
        <DialogContent className="max-w-2xl">
          <DialogHeader>
            <DialogTitle>录像 #{selectedClip?.id}</DialogTitle>
            <DialogDescription className="tabular">
              {formatTime(selectedClip?.created_at)} · {selectedClip?.duration_sec}s
            </DialogDescription>
          </DialogHeader>

          {selectedClip && (
            <div className="mt-2 space-y-3">
              {playError && (
                <div className="rounded-xl bg-[#fff1eb] px-3.5 py-2.5 text-ui-sm text-[#9a3412]">
                  浏览器无法解码该编码，请下载后本地播放。
                </div>
              )}
              <video
                src={`/api/clips/${selectedClip.id}/video`}
                controls
                autoPlay
                onError={() => setPlayError(true)}
                className="aspect-[4/3] w-full rounded-2xl bg-black"
              />
              <div className="flex justify-end">
                <Button variant="secondary" size="sm" asChild>
                  <a
                    href={`/api/clips/${selectedClip.id}/video`}
                    download={`clip_${selectedClip.id}.mp4`}
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>下载 MP4</span>
                  </a>
                </Button>
              </div>
            </div>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}
