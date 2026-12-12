import React, { useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  Film,
  Loader2,
  Sparkles,
  Square,
  Terminal,
} from "lucide-react";
import { api } from "../api/client";
import { useStudio } from "../store/studio";

interface Props {
  emptyPrompts?: { title: string; prompt: string }[];
  onPickPrompt?: (prompt: string) => void;
  compact?: boolean;
}

export const ResultPanel: React.FC<Props> = ({ emptyPrompts, onPickPrompt, compact = false }) => {
  const { activeJob, activeJobLogs, cancelJob } = useStudio();
  const [showLogs, setShowLogs] = useState(false);

  if (!activeJob) {
    return (
      <div
        className={`apple-card flex flex-col items-center justify-center text-center px-6 ${
          compact ? "py-10 min-h-[240px]" : "py-12 min-h-[300px]"
        }`}
      >
        <div
          className="w-12 h-12 rounded-2xl flex items-center justify-center mb-3"
          style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
        >
          <Film className="w-6 h-6" />
        </div>
        <div className="text-[15px] font-semibold">创作预览舞台</div>
        <p className="text-[12.5px] mt-1 max-w-[340px]" style={{ color: "var(--text-secondary)" }}>
          输入一句话描述即可开始生成，结果视频与实时进度会直接呈现在这里
        </p>

        {emptyPrompts && emptyPrompts.length > 0 && onPickPrompt && (
          <div className="mt-5 flex flex-wrap items-center justify-center gap-2 max-w-xl">
            {emptyPrompts.map((item) => (
              <button
                key={item.title}
                type="button"
                onClick={() => onPickPrompt(item.prompt)}
                className="apple-btn-secondary !py-1.5 !px-3 !text-[12px] !rounded-full"
              >
                <Sparkles className="w-3 h-3" style={{ color: "var(--accent)" }} />
                <span>{item.title}</span>
              </button>
            ))}
          </div>
        )}
      </div>
    );
  }

  const isRunning = activeJob.status === "running" || activeJob.status === "queued";
  const hasVideo =
    activeJob.status === "completed" &&
    activeJob.output_path &&
    /\.(mp4|mov|webm|mkv)$/i.test(activeJob.output_path);
  const latestPreview =
    activeJob.stepwise_previews.length > 0
      ? activeJob.stepwise_previews[activeJob.stepwise_previews.length - 1]
      : null;

  return (
    <div className="apple-card p-4 space-y-3.5">
      {/* Compact Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0 flex items-center gap-2">
          {isRunning ? (
            <Loader2 className="w-4 h-4 animate-spin shrink-0" style={{ color: "var(--accent)" }} />
          ) : activeJob.status === "completed" ? (
            <CheckCircle2 className="w-4 h-4 text-[#34c759] shrink-0" />
          ) : activeJob.status === "failed" ? (
            <AlertCircle className="w-4 h-4 text-[#ff3b30] shrink-0" />
          ) : null}
          <span className="text-[13px] font-semibold truncate">{activeJob.label}</span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {hasVideo && activeJob.output_path && (
            <a
              href={api.mediaUrl(activeJob.output_path)}
              download
              className="apple-btn-secondary !py-1 !px-2.5 !text-[12px] no-underline"
            >
              <Download className="w-3.5 h-3.5" />
              <span>下载</span>
            </a>
          )}
          <button
            type="button"
            onClick={() => setShowLogs((s) => !s)}
            className="apple-btn-secondary !py-1 !px-2.5 !text-[12px]"
          >
            <Terminal className="w-3.5 h-3.5" />
            <span>{showLogs ? "隐藏日志" : "日志"}</span>
          </button>
          {isRunning && (
            <button
              type="button"
              onClick={() => cancelJob(activeJob.id)}
              className="apple-btn-secondary !py-1 !px-2.5 !text-[12px] !text-[#ff3b30]"
            >
              <Square className="w-3 h-3" />
              <span>停止</span>
            </button>
          )}
        </div>
      </div>

      {/* Progress bar */}
      {isRunning && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[12px]">
            <span style={{ color: "var(--text-secondary)" }}>
              {activeJob.progress.stage || (activeJob.status === "queued" ? "排队等待中..." : "正在生成...")}
            </span>
            <span className="font-mono-num font-medium" style={{ color: "var(--accent)" }}>
              {Math.round(activeJob.progress.percent)}%
            </span>
          </div>
          <div className="h-1.5 rounded-full overflow-hidden" style={{ background: "var(--bg-subtle)" }}>
            <div
              className="h-full rounded-full transition-all duration-300"
              style={{ width: `${Math.max(4, activeJob.progress.percent)}%`, background: "var(--accent)" }}
            />
          </div>
        </div>
      )}

      {/* Error */}
      {activeJob.status === "failed" && activeJob.error_summary && (
        <div className="p-3 rounded-[10px] bg-[#ff3b30]/10 text-[#ff3b30] text-[12.5px] leading-relaxed">
          {activeJob.error_summary}
        </div>
      )}

      {/* Enhanced prompt */}
      {activeJob.enhanced_prompt && (
        <div className="p-3 rounded-[10px] space-y-1" style={{ background: "var(--bg-subtle)" }}>
          <div className="text-[11.5px] font-semibold" style={{ color: "var(--accent)" }}>
            AI 扩写结果
          </div>
          <p className="text-[12.5px] leading-relaxed m-0 whitespace-pre-wrap">{activeJob.enhanced_prompt}</p>
        </div>
      )}

      {/* Video Stage */}
      {hasVideo && activeJob.output_path && (
        <div className="rounded-[12px] overflow-hidden bg-black">
          <video
            key={activeJob.output_path}
            src={api.mediaUrl(activeJob.output_path)}
            controls
            playsInline
            className="w-full max-h-[420px] object-contain"
          />
        </div>
      )}

      {/* Non-video output */}
      {activeJob.status === "completed" && !hasVideo && activeJob.output_path && (
        <div className="p-3 rounded-[10px] text-[12px] font-mono-num truncate" style={{ background: "var(--bg-subtle)" }}>
          已完成，输出位于：{activeJob.output_path}
        </div>
      )}

      {/* Stepwise preview */}
      {latestPreview && !hasVideo && (
        <img
          src={api.mediaUrl(latestPreview)}
          alt="Stepwise preview"
          className="w-full max-h-[360px] object-contain rounded-[10px] bg-black"
        />
      )}

      {/* Logs drawer */}
      {showLogs && (
        <pre
          className="p-2.5 rounded-[10px] font-mono-num text-[11px] leading-relaxed max-h-[200px] overflow-y-auto whitespace-pre-wrap break-all m-0"
          style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
        >
          {activeJobLogs.length > 0 ? activeJobLogs.join("\n") : "等待输出..."}
        </pre>
      )}
    </div>
  );
};
