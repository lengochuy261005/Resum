// Minimal toast: one message at a time, bottom-right, announced to screen readers.
import { CheckCircle2, XCircle } from "lucide-react";
import { createContext, useCallback, useContext, useRef, useState, type ReactNode } from "react";

type Toast = { msg: string; bad?: boolean };
const Ctx = createContext<(msg: string, bad?: boolean) => void>(() => {});
export const useToast = () => useContext(Ctx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [t, setT] = useState<Toast | null>(null);
  const timer = useRef<number>(undefined);
  const show = useCallback((msg: string, bad = false) => {
    setT({ msg, bad });
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setT(null), 4000);
  }, []);
  return (
    <Ctx.Provider value={show}>
      {children}
      <div role="status" aria-live="polite" className="pointer-events-none fixed bottom-5 right-5 z-50">
        {t && (
          <div className="flex max-w-sm animate-in fade-in slide-in-from-bottom-2 items-start gap-2 rounded-lg bg-sidebar px-4 py-3 text-sm text-white shadow-lg">
            {t.bad ? <XCircle className="mt-0.5 size-4 shrink-0 text-red-300" /> : <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-emerald-300" />}
            <span>{t.msg}</span>
          </div>
        )}
      </div>
    </Ctx.Provider>
  );
}
