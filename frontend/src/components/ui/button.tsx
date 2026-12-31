import * as React from 'react'
import { Slot } from '@radix-ui/react-slot'
import { cva, type VariantProps } from 'class-variance-authority'
import { cn } from '@/lib/utils'

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-[6px] text-ui-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#121212]/25 disabled:pointer-events-none disabled:opacity-40 cursor-pointer select-none',
  {
    variants: {
      variant: {
        default: 'bg-[#121212] text-white hover:bg-[#2c2c2a]',
        accent: 'bg-[#e85d2a] text-white hover:bg-[#d14e1e]',
        outline:
          'border border-black/[0.14] bg-transparent text-[#121212] hover:bg-black/[0.035]',
        secondary: 'bg-[#f2f2ee] text-[#121212] hover:bg-[#e7e7e2]',
        ghost: 'text-[#73736e] hover:text-[#121212] hover:bg-black/[0.035]',
      },
      size: {
        default: 'h-9 px-3.5 py-2',
        sm: 'h-8 px-3 py-1',
        lg: 'h-10 px-5',
        icon: 'h-8 w-8',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  }
)

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : 'button'
    return <Comp className={cn(buttonVariants({ variant, size, className }))} ref={ref} {...props} />
  }
)
Button.displayName = 'Button'

export { Button, buttonVariants }
