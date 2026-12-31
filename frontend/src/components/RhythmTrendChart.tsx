import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { SegmentedControl } from '@/components/ui/segmented-control'
import type { DailyTrendPoint } from '@/lib/types'

type TrendMetric = 'count' | 'excretion' | 'duration'

interface RhythmTrendChartProps {
  trends: DailyTrendPoint[]
}

export function RhythmTrendChart({ trends }: RhythmTrendChartProps) {
  const [metric, setMetric] = useState<TrendMetric>('count')

  const chartData = trends.map((d) => ({
    ...d,
    shortDate: d.date.slice(5),
  }))

  const isDuration = metric === 'duration'
  const isExcretion = metric === 'excretion'

  return (
    <section className="pb-7">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-ui-heading text-[#121212]">最近 14 日</h2>
          {isExcretion && (
            <div className="flex items-center gap-3 text-ui-sm text-[#73736e]">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#1f8a5b]" />
                <span>嘘嘘</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#e85d2a]" />
                <span>噗噗</span>
              </span>
            </div>
          )}
        </div>
        <SegmentedControl<TrendMetric>
          layoutId="editorial-trend-metric"
          options={[
            { value: 'count', label: '总次数' },
            { value: 'excretion', label: '嘘嘘 / 噗噗' },
            { value: 'duration', label: '平均时长' },
          ]}
          value={metric}
          onChange={setMetric}
        />
      </div>

      <div className="h-[168px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} margin={{ top: 6, right: 2, bottom: -4, left: -24 }}>
            <CartesianGrid stroke="rgba(18,18,18,0.06)" vertical={false} />
            <XAxis
              dataKey="shortDate"
              tick={{ fill: '#73736e', fontSize: 13 }}
              axisLine={{ stroke: 'rgba(18,18,18,0.12)' }}
              tickLine={false}
              interval="preserveStartEnd"
            />
            <YAxis
              allowDecimals={isDuration}
              tick={{ fill: '#73736e', fontSize: 13 }}
              axisLine={false}
              tickLine={false}
              width={38}
              unit={isDuration ? 's' : ''}
            />
            <Tooltip
              cursor={{ fill: 'rgba(18, 18, 18, 0.03)' }}
              contentStyle={{
                backgroundColor: '#fcfcfb',
                border: '1px solid rgba(18, 18, 18, 0.12)',
                borderRadius: '4px',
                fontSize: '13px',
                color: '#121212',
                padding: '6px 10px',
              }}
              formatter={(value: number, name: string, item: { payload?: DailyTrendPoint }) => {
                if (isDuration) return [`${value} 秒`, '平均时长']
                if (isExcretion) return [`${value} 次`, name]
                const p = item.payload
                if (p && (p.urine_count > 0 || p.feces_count > 0)) {
                  return [`${value} 次（嘘 ${p.urine_count} · 噗 ${p.feces_count}）`, '确认如厕']
                }
                return [`${value} 次`, '确认如厕']
              }}
            />
            {isExcretion && (
              <Bar
                dataKey="urine_count"
                name="嘘嘘"
                fill="#1f8a5b"
                radius={[2, 2, 0, 0]}
                maxBarSize={10}
              />
            )}
            {isExcretion && (
              <Bar
                dataKey="feces_count"
                name="噗噗"
                fill="#e85d2a"
                radius={[2, 2, 0, 0]}
                maxBarSize={10}
              />
            )}
            {!isExcretion && (
              <Bar
                dataKey={isDuration ? 'avg_duration_sec' : 'confirmed_count'}
                fill={isDuration ? '#e85d2a' : '#121212'}
                radius={[2, 2, 0, 0]}
                maxBarSize={14}
              />
            )}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
