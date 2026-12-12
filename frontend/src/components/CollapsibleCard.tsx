import React, { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";

interface Props {
  title: string;
  subtitle?: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}

export const CollapsibleCard: React.FC<Props> = ({ title, subtitle, defaultOpen = false, children }) => {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="apple-card overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full px-4 py-3 flex items-center justify-between text-left cursor-pointer"
      >
        <div>
          <div className="text-[13px] font-semibold">{title}</div>
          {subtitle && (
            <div className="text-[11.5px] mt-0.5" style={{ color: "var(--text-secondary)" }}>
              {subtitle}
            </div>
          )}
        </div>
        {open ? (
          <ChevronDown className="w-4 h-4" style={{ color: "var(--text-secondary)" }} />
        ) : (
          <ChevronRight className="w-4 h-4" style={{ color: "var(--text-secondary)" }} />
        )}
      </button>
      {open && (
        <div className="px-4 pb-4 pt-2 space-y-3.5" style={{ borderTop: "1px solid var(--border-hairline)" }}>
          {children}
        </div>
      )}
    </div>
  );
};
