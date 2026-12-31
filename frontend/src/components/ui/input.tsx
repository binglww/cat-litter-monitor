import * as React from 'react'
import { cn } from '@/lib/utils'

const Input = React.forwardRef<HTMLInputElement, React.ComponentProps<'input'>>(
  ({ className, type, ...props }, ref) => {
    return (
      <input
        type={type}
        className={cn(
          'flex h-9 w-full border-b border-black/[0.16] bg-transparent px-0.5 py-1.5 text-ui-sm text-[#121212] transition-colors duration-150 placeholder:text-[#9c9c95] focus-visible:outline-none focus-visible:border-[#121212] disabled:cursor-not-allowed disabled:opacity-50',
          className
        )}
        ref={ref}
        {...props}
      />
    )
  }
)
Input.displayName = 'Input'

export { Input }
