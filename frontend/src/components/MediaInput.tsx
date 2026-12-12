import React, { useRef, useState } from "react";
import { CheckCircle2, FileAudio, FileImage, FileVideo, Link2, Loader2, UploadCloud, X } from "lucide-react";
import { api } from "../api/client";
import type { MediaProbeResult } from "../types";

interface Props {
  label: string;
  value: string;
  onChange: (path: string, probe?: MediaProbeResult) => void;
  accept?: string;
  kindHint?: "video" | "audio" | "image" | "any";
  helper?: string;
}

export const MediaInput: React.FC<Props> = ({
  label,
  value,
  onChange,
  accept,
  kindHint = "any",
  helper,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [showPathInput, setShowPathInput] = useState(false);
  const [probe, setProbe] = useState<MediaProbeResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const handleUpload = async (file: File) => {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.uploadMedia(file);
      setProbe(res.probe);
      onChange(res.path, res.probe);
      setShowPathInput(false);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "上传失败");
    } finally {
      setBusy(false);
    }
  };

  const handleProbe = async (pathVal: string) => {
    if (!pathVal.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.probeMedia(pathVal.trim());
      setProbe(res.probe);
      onChange(pathVal.trim(), res.probe);
      if (!res.probe.exists) setErr("本地文件不存在，请检查路径");
    } catch (e) {
      setErr(e instanceof Error ? e.message : "读取失败");
    } finally {
      setBusy(false);
    }
  };

  const fileName = value ? value.split("/").pop() || value : "";
  const isImage = kindHint === "image" || /\.(png|jpe?g|webp)$/i.test(value);
  const Icon = kindHint === "audio" ? FileAudio : kindHint === "image" ? FileImage : FileVideo;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[12.5px] font-medium">{label}</span>
        <button
          type="button"
          onClick={() => setShowPathInput((s) => !s)}
          className="inline-flex items-center gap-1 text-[11px] cursor-pointer bg-transparent border-none p-0"
          style={{ color: "var(--text-tertiary)" }}
        >
          <Link2 className="w-3 h-3" />
          <span>{showPathInput ? "收起路径" : "粘贴本地路径"}</span>
        </button>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUpload(f);
          e.target.value = "";
        }}
      />

      {!value ? (
        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const f = e.dataTransfer.files?.[0];
            if (f) handleUpload(f);
          }}
          className="rounded-[12px] px-4 py-5 flex flex-col items-center justify-center text-center cursor-pointer transition-all"
          style={{
            background: dragging ? "var(--accent-soft)" : "var(--bg-subtle)",
            border: `1.5px dashed ${dragging ? "var(--accent)" : "var(--border-strong)"}`,
          }}
        >
          {busy ? (
            <Loader2 className="w-5 h-5 animate-spin mb-1.5" style={{ color: "var(--accent)" }} />
          ) : (
            <UploadCloud className="w-5 h-5 mb-1.5" style={{ color: "var(--text-tertiary)" }} />
          )}
          <div className="text-[12.5px] font-medium">
            {busy ? "正在处理..." : "点击选择或拖入文件"}
          </div>
          {helper && (
            <div className="text-[11px] mt-0.5" style={{ color: "var(--text-tertiary)" }}>
              {helper}
            </div>
          )}
        </div>
      ) : (
        <div
          className="rounded-[12px] p-2.5 flex items-center justify-between gap-3"
          style={{ background: "var(--bg-subtle)", border: "1px solid var(--border-hairline)" }}
        >
          <div className="flex items-center gap-2.5 min-w-0">
            {isImage ? (
              <img
                src={api.mediaUrl(value)}
                alt={fileName}
                className="w-11 h-11 rounded-lg object-cover shrink-0 bg-black/10"
              />
            ) : (
              <div
                className="w-10 h-10 rounded-lg flex items-center justify-center shrink-0"
                style={{ background: "var(--bg-surface)", color: "var(--accent)" }}
              >
                <Icon className="w-5 h-5" />
              </div>
            )}
            <div className="min-w-0">
              <div className="text-[12.5px] font-medium truncate">{fileName}</div>
              <div className="text-[11px] font-mono-num truncate mt-0.5" style={{ color: "var(--text-secondary)" }}>
                {probe?.exists ? (
                  <>
                    <CheckCircle2 className="w-3 h-3 text-[#34c759] inline mr-1" />
                    {probe.width && probe.height ? `${probe.width}×${probe.height}` : probe.kind}
                    {probe.duration ? ` · ${probe.duration}s` : ""}
                    {probe.fps ? ` · ${probe.fps}fps` : ""}
                  </>
                ) : (
                  value
                )}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="apple-btn-secondary !py-1 !px-2 !text-[11px]"
            >
              更换
            </button>
            <button
              type="button"
              onClick={() => {
                onChange("");
                setProbe(null);
              }}
              className="apple-btn-secondary !p-1"
              title="清除"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {showPathInput && (
        <input
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onBlur={(e) => handleProbe(e.target.value)}
          placeholder="/Users/.../file.mp4（粘贴路径后自动识别）"
          className="apple-input font-mono-num !text-[12px] !py-1.5"
        />
      )}

      {err && <div className="text-[11.5px] text-[#ff3b30]">{err}</div>}
    </div>
  );
};
