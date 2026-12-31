import * as React from 'react'
import { motion } from 'motion/react'
import { cn } from '@/lib/utils'

export interface SegmentedOption<T extends string> {
  value: T
  label: string
  count?: number
  icon?: React.ReactNode
}

interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[]
  value: T | undefined
  onChange: (val: T) => void
  layoutId: string
  className?: string
  size?: 'sm' | 'md' | 'nav'
}

/**
 * Cardless typographic switcher:
 * - `size="nav"`: Editorial baseline tabs with a gliding 2px ink underline (zero pill boxes!)
 * - `size="sm" | "md"`: Clean inline typographic toggle with subtle bottom indicator (zero grey tracks!)
 */
export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  layoutId,
  className,
  size = 'sm',
}: SegmentedControlProps<T>) {
  const isNav = size === 'nav'
  return (
    <div
      role="tablist"
      className={cn(
        'inline-flex items-center select-none',
        isNav ? 'gap-6 sm:gap-8 h-full' : 'gap-4 border-b border-black/[0.08]',
        className
      )}
    >
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={cn(
              'relative inline-flex items-center gap-1.5 text-ui-sm transition-colors duration-150 cursor-pointer whitespace-nowrap',
              isNav ? 'h-14 px-0.5 font-medium' : 'pb-1.5 font-medium',
              active ? 'text-[#121212]' : 'text-[#7c7c76] hover:text-[#121212]'
            )}
          >
            <span>{opt.label}</span>
            {typeof opt.count === 'number' && (
              <span className={cn('tabular', active ? 'text-[#121212]' : 'text-[#9c9c95]')}>
                {opt.count}
              </span>
            )}
            {active && (
              <motion.span
                layoutId={layoutId}
                transition={{ type: 'spring', stiffness: 520, damping: 42 }}
                className={cn(
                  'absolute inset-x-0 bottom-[-1px] bg-[#121212]',
                  isNav ? 'h-[2px]' : 'h-[1.5px]'
                )}
              />
            )}
          </button>
        )
      })}
    </div>
  )
}
