import { useEffect, useState } from "react"

// The value, once it has stayed the same for the delay: until then, the one before.
// A function rather than an arrow: the bundler reads `<T>(` as JSX.
export function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs)
    return () => clearTimeout(timer)
  }, [value, delayMs])
  return debounced
}
