import React, { useEffect, useState } from "react";
import { AlertTriangle, Check, Copy, Terminal } from "lucide-react";
import { api } from "../api/client";
import type { CommandPreviewResponse } from "../types";

interface Props {
  params: Record<string, unknown>;
  onValidityChange?: (valid: boolean) => void;
}

export const CliPreviewCard: React.FC<Props> = ({ params, onValidityChange }) => {
  const [preview, setPreview] = useState<CommandPreviewResponse | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => {
      api
        .previewCommand(params)
        .then((res) => {
          setPreview(res);
          onValidityChange?.(res.valid);
        })
        .catch(() => {
          setPreview(null);
        });
    }, 220);
    return () => clearTimeout(timer);
  }, [params, onValidityChange]);

  const copyCmd = async () => {
    if (!preview?.command) return;
    await navigator.clipboard.writeText(preview.command);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="apple-card p-3.5 space-y-2.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[12px] font-medium" style={{ color: "var(--text-secondary)" }}>
          <Terminal className="w-3.5 h-3.5" />
          <span>等效 CLI 命令预览</span>
        </div>
        {preview?.command && (
          <button type="button" onClick={copyCmd} className="apple-btn-secondary !py-1 !px-2 !text-[11px]">
            {copied ? <Check className="w-3 h-3 text-[#34c759]" /> : <Copy className="w-3 h-3" />}
            <span>{copied ? "已复制" : "复制"}</span>
          </button>
        )}
      </div>

      {preview && !preview.valid && preview.errors.length > 0 && (
        <div className="p-2.5 rounded-lg text-[12px] space-y-1 bg-[#ff3b30]/10 text-[#ff3b30]">
          {preview.errors.map((err, i) => (
            <div key={i} className="flex items-start gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{err}</span>
            </div>
          ))}
        </div>
      )}

      {preview && preview.warnings.length > 0 && (
        <div className="p-2.5 rounded-lg text-[11.5px] space-y-1 bg-[#ff9500]/12 text-[#ff9500]">
          {preview.warnings.map((w, i) => (
            <div key={i}>{w}</div>
          ))}
        </div>
      )}

      {preview?.command && (
        <pre
          className="font-mono-num text-[11.5px] leading-relaxed p-2.5 rounded-lg overflow-x-auto whitespace-pre-wrap break-all m-0"
          style={{ background: "var(--bg-subtle)", color: "var(--text-primary)" }}
        >
          {preview.command}
        </pre>
      )}
    </div>
  );
};
