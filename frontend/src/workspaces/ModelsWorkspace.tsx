import React, { useState } from "react";
import { Check, Cpu, FolderPlus, HardDrive, RefreshCw } from "lucide-react";
import { api } from "../api/client";
import { useStudio } from "../store/studio";

export const ModelsWorkspace: React.FC = () => {
  const { models, refreshModels, activeModelPath, setActiveModelPath, systemInfo } = useStudio();
  const [newPath, setNewPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const handleAddModel = async () => {
    if (!newPath.trim()) return;
    setBusy(true);
    setMsg(null);
    try {
      const res = await api.inspectModel(newPath.trim(), true);
      await refreshModels();
      setActiveModelPath(res.model.path);
      setNewPath("");
      setMsg(`已识别并添加：${res.model.name} (LTX-${res.model.version})`);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : "添加失败");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5 max-w-5xl">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight m-0">模型权重与本机环境</h1>
          <p className="text-[12.5px] mt-0.5 m-0" style={{ color: "var(--text-secondary)" }}>
            自动发现仓库 models/ 与 HuggingFace 缓存中的权重包，并按 2.3 / 2.5 自动适配界面能力
          </p>
        </div>
        <button type="button" onClick={refreshModels} className="apple-btn-secondary">
          <RefreshCw className="w-3.5 h-3.5" />
          重新扫描
        </button>
      </div>

      {/* Host Environment Card */}
      {systemInfo && (
        <div className="apple-card p-4 grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div>
            <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
              芯片平台
            </div>
            <div className="text-[13px] font-semibold mt-0.5 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5" style={{ color: "var(--accent)" }} />
              <span className="truncate">{systemInfo.chip}</span>
            </div>
          </div>
          <div>
            <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
              统一内存
            </div>
            <div className="text-[13px] font-semibold font-mono-num mt-0.5">
              {systemInfo.memory_gb ? `${systemInfo.memory_gb} GB` : "未知"}
            </div>
          </div>
          <div>
            <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
              FFmpeg / FFprobe
            </div>
            <div className="text-[13px] font-semibold mt-0.5">
              {systemInfo.ffmpeg && systemInfo.ffprobe ? "已就绪" : "未检测到"}
            </div>
          </div>
          <div>
            <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
              可选扩展包
            </div>
            <div className="text-[12px] font-mono-num mt-0.5 flex items-center gap-1.5 flex-wrap">
              <span className={systemInfo.extras.trainer ? "text-[#34c759]" : "opacity-45"}>trainer</span>
              <span>·</span>
              <span className={systemInfo.extras.hdr ? "text-[#34c759]" : "opacity-45"}>hdr</span>
              <span>·</span>
              <span className={systemInfo.extras.demosaic_onnx ? "text-[#34c759]" : "opacity-45"}>demosaic</span>
            </div>
          </div>
        </div>
      )}

      {/* Add Local Path or HF Repo */}
      <div className="apple-card p-4 space-y-2.5">
        <div className="text-[13px] font-semibold">添加本地模型目录或 HuggingFace Repo ID</div>
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={newPath}
            onChange={(e) => setNewPath(e.target.value)}
            placeholder="/path/to/ltx-2.5-mlx-q8 或 account/ltx-2.5-mlx-q8"
            className="apple-input flex-1 font-mono-num"
          />
          <button type="button" onClick={handleAddModel} disabled={busy || !newPath.trim()} className="apple-btn-primary">
            <FolderPlus className="w-4 h-4" />
            <span>识别并添加</span>
          </button>
        </div>
        {msg && <div className="text-[12px]" style={{ color: "var(--accent)" }}>{msg}</div>}
      </div>

      {/* Discovered Models List */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {models.map((m) => {
          const isSelected = m.path === activeModelPath;
          return (
            <div
              key={m.path}
              className="apple-card p-4 flex flex-col justify-between gap-3"
              style={{
                borderColor: isSelected ? "var(--accent)" : "var(--border-hairline)",
              }}
            >
              <div className="space-y-2">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-[14px] font-semibold truncate">{m.name}</div>
                    <div className="text-[11px] font-mono-num truncate mt-0.5" style={{ color: "var(--text-tertiary)" }}>
                      {m.path}
                    </div>
                  </div>
                  <span
                    className="text-[11px] font-mono-num px-2 py-0.5 rounded-full shrink-0 font-medium"
                    style={{
                      background: m.version === "2.5" ? "var(--accent-soft)" : "var(--bg-subtle)",
                      color: m.version === "2.5" ? "var(--accent)" : "var(--text-secondary)",
                    }}
                  >
                    LTX-{m.version} · {m.quantization}
                  </span>
                </div>

                <div className="flex items-center gap-3 text-[12px] font-mono-num" style={{ color: "var(--text-secondary)" }}>
                  <span className="inline-flex items-center gap-1">
                    <HardDrive className="w-3.5 h-3.5" />
                    {m.size_gb > 0 ? `${m.size_gb} GB` : "远程/待下载"}
                  </span>
                  <span>{m.file_count} 个权重文件</span>
                  <span>来源: {m.source}</span>
                </div>

                <div className="flex flex-wrap gap-1.5 pt-1">
                  {m.capabilities.supports_dfr && (
                    <span className="text-[10.5px] px-2 py-0.5 rounded-md" style={{ background: "var(--bg-subtle)" }}>
                      DFR
                    </span>
                  )}
                  {m.capabilities.supports_auto_duration && (
                    <span className="text-[10.5px] px-2 py-0.5 rounded-md" style={{ background: "var(--bg-subtle)" }}>
                      DurationHead
                    </span>
                  )}
                  {m.capabilities.supports_hdr && (
                    <span className="text-[10.5px] px-2 py-0.5 rounded-md" style={{ background: "var(--bg-subtle)" }}>
                      HDR
                    </span>
                  )}
                  {m.capabilities.supports_diffusion_vae && (
                    <span className="text-[10.5px] px-2 py-0.5 rounded-md" style={{ background: "var(--bg-subtle)" }}>
                      Diffusion VAE
                    </span>
                  )}
                  {m.capabilities.supports_enhance && (
                    <span className="text-[10.5px] px-2 py-0.5 rounded-md" style={{ background: "var(--bg-subtle)" }}>
                      Prompt Enhance
                    </span>
                  )}
                  {m.capabilities.supports_teacache && (
                    <span className="text-[10.5px] px-2 py-0.5 rounded-md" style={{ background: "var(--bg-subtle)" }}>
                      TeaCache
                    </span>
                  )}
                </div>
              </div>

              <div className="flex items-center justify-end pt-2" style={{ borderTop: "1px solid var(--border-hairline)" }}>
                <button
                  type="button"
                  onClick={() => setActiveModelPath(m.path)}
                  className={isSelected ? "apple-btn-secondary !text-[#34c759]" : "apple-btn-primary !py-1.5 !px-3 !text-[12px]"}
                >
                  {isSelected ? (
                    <>
                      <Check className="w-3.5 h-3.5" />
                      <span>当前默认模型</span>
                    </>
                  ) : (
                    <span>设为默认</span>
                  )}
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
