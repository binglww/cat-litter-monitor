import * as React from 'react'
import * as DialogPrimitive from '@radix-ui/react-dialog'
import { AnimatePresence, motion } from 'motion/react'
import { X } from 'lucide-react'
import { cn } from '@/lib/utils'

interface SheetProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  meta?: string
  children: React.ReactNode
  className?: string
}

export function Sheet({ open, onOpenChange, title, meta, children, className }: SheetProps) {
  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <AnimatePresence>
        {open && (
          <DialogPrimitive.Portal forceMount>
            <DialogPrimitive.Overlay asChild>
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
                className="fixed inset-0 z-40 bg-black/20"
              />
            </DialogPrimitive.Overlay>
            <DialogPrimitive.Content asChild>
              <motion.aside
                initial={{ x: '100%' }}
                animate={{ x: 0 }}
                exit={{ x: '100%' }}
                transition={{ type: 'spring', stiffness: 440, damping: 42, mass: 0.9 }}
                className={cn(
                  'fixed inset-y-0 right-0 z-50 flex w-full max-w-[560px] flex-col border-l border-black/[0.1] bg-[#fcfcfb] focus:outline-none',
                  className
                )}
              >
                <div className="flex items-center justify-between gap-4 border-b border-black/[0.08] px-7 py-5">
                  <div className="min-w-0">
                    <DialogPrimitive.Title className="text-ui-heading text-[#121212] truncate">
                      {title}
                    </DialogPrimitive.Title>
                    <DialogPrimitive.Description
                      className={cn('mt-0.5 text-ui-sm text-[#73736e]', !meta && 'sr-only')}
                    >
                      {meta || title}
                    </DialogPrimitive.Description>
                  </div>
                  <DialogPrimitive.Close
                    aria-label="关闭"
                    className="p-1 text-[#73736e] transition-colors duration-150 hover:text-[#121212] cursor-pointer shrink-0"
                  >
                    <X className="h-4 w-4" />
                  </DialogPrimitive.Close>
                </div>
                <div className="flex-1 overflow-y-auto">{children}</div>
              </motion.aside>
            </DialogPrimitive.Content>
          </DialogPrimitive.Portal>
        )}
      </AnimatePresence>
    </DialogPrimitive.Root>
  )
}
