export function Switch({ label, checked, onChange }: {
  label: string
  checked: boolean
  onChange: (next: boolean) => void
}) {
  return (
    <label className="flex min-h-10 w-full cursor-pointer items-center justify-between gap-3 py-2 text-left">
      <span>{label}</span>
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="h-[22px] w-[38px] shrink-0 cursor-pointer appearance-none rounded-full bg-black/25 p-[3px] transition-colors duration-150 checked:bg-[#121212] before:block before:size-4 before:rounded-full before:bg-white before:transition-transform before:duration-150 checked:before:translate-x-4"
      />
    </label>
  )
}
