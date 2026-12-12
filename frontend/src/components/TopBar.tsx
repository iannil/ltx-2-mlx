import React from "react";
import { Layers, Loader2, Moon, Sun } from "lucide-react";
import { useStudio } from "../store/studio";

export const TopBar: React.FC = () => {
  const {
    theme,
    toggleTheme,
    models,
    activeModelPath,
    setActiveModelPath,
    activeModel,
    jobs,
    setDrawerOpen,
  } = useStudio();

  const runningJob = jobs.find((j) => j.status === "running");
  const queuedCount = jobs.filter((j) => j.status === "queued").length;

  return (
    <header
      className="h-[54px] shrink-0 px-5 flex items-center justify-between gap-4 sticky top-0 z-20"
      style={{
        background: "var(--bg-glass)",
        backdropFilter: "blur(20px)",
        WebkitBackdropFilter: "blur(20px)",
        borderBottom: "1px solid var(--border-hairline)",
      }}
    >
      {/* Active Model Selector */}
      <div className="flex items-center gap-2.5 min-w-0 flex-1 max-w-xl">
        <span className="text-[12px] font-medium shrink-0" style={{ color: "var(--text-secondary)" }}>
          当前模型
        </span>
        {models.length > 0 ? (
          <select
            value={activeModelPath}
            onChange={(e) => setActiveModelPath(e.target.value)}
            className="apple-input !py-1.5 !text-[12.5px] max-w-[340px]"
          >
            {models.map((m) => (
              <option key={m.path} value={m.path}>
                {m.name} ({m.version !== "unknown" ? `LTX-${m.version}` : "自定义"} · {m.quantization})
              </option>
            ))}
          </select>
        ) : (
          <input
            type="text"
            value={activeModelPath}
            onChange={(e) => setActiveModelPath(e.target.value)}
            placeholder="输入本地模型目录或 HF Repo ID..."
            className="apple-input !py-1.5 !text-[12.5px] max-w-[340px]"
          />
        )}
        {activeModel && (
          <span
            className="text-[11px] font-mono-num px-2 py-0.5 rounded-full font-medium shrink-0"
            style={{
              background: activeModel.version === "2.5" ? "var(--accent-soft)" : "var(--bg-subtle)",
              color: activeModel.version === "2.5" ? "var(--accent)" : "var(--text-secondary)",
            }}
          >
            {activeModel.version !== "unknown" ? `LTX-${activeModel.version}` : "未知版本"}
            {activeModel.quantization !== "unknown" ? ` · ${activeModel.quantization}` : ""}
          </span>
        )}
      </div>

      {/* Right actions */}
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={() => setDrawerOpen(true)}
          className="apple-btn-secondary !py-1.5 !px-3 !text-[12.5px]"
        >
          {runningJob ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" style={{ color: "var(--accent)" }} />
              <span className="font-mono-num">
                运行中 {Math.round(runningJob.progress.percent)}%
              </span>
              {queuedCount > 0 && (
                <span className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
                  (+{queuedCount})
                </span>
              )}
            </>
          ) : (
            <>
              <Layers className="w-3.5 h-3.5" />
              <span>任务队列</span>
              {jobs.length > 0 && (
                <span className="text-[11px] font-mono-num" style={{ color: "var(--text-secondary)" }}>
                  {jobs.length}
                </span>
              )}
            </>
          )}
        </button>

        <button
          type="button"
          onClick={toggleTheme}
          title={theme === "dark" ? "切换浅色模式" : "切换深色模式"}
          className="apple-btn-secondary !p-2"
        >
          {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>
      </div>
    </header>
  );
};
