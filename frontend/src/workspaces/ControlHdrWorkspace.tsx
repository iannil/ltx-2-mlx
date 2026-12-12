import React, { useEffect, useMemo, useState } from "react";
import { Play, SlidersHorizontal, Terminal } from "lucide-react";
import { CliPreviewCard } from "../components/CliPreviewCard";
import { MediaInput } from "../components/MediaInput";
import { ResultPanel } from "../components/ResultPanel";
import { useStudio } from "../store/studio";

type ControlTab = "ic_lora" | "hdr_ic_lora" | "demosaic" | "add_mosaic";

export const ControlHdrWorkspace: React.FC = () => {
  const { activeModelPath, activeModel, submitJob, recallPayload } = useStudio();
  const [tab, setTab] = useState<ControlTab>("ic_lora");
  const [showPro, setShowPro] = useState(false);
  const [showCli, setShowCli] = useState(false);

  // IC-LoRA
  const [prompt, setPrompt] = useState("");
  const [loraPath, setLoraPath] = useState("");
  const [controlPath, setControlPath] = useState("");
  const [topology, setTopology] = useState<"two-stage" | "stage-2-ic-lora" | "single-stage" | "upsample-only" | "skip-stage-2">("two-stage");

  // HDR
  const [hdrInput, setHdrInput] = useState("");
  const [hdrLora, setHdrLora] = useState("");
  const [hdrEmb, setHdrEmb] = useState("");
  const [highQuality, setHighQuality] = useState(false);

  // Demosaic
  const [dmInput, setDmInput] = useState("");
  const [dmLora, setDmLora] = useState("");
  const [dmDetector, setDmDetector] = useState<"auto" | "grid" | "onnx">("auto");
  const [dmOnnx, setDmOnnx] = useState("");

  // Add-Mosaic
  const [amInput, setAmInput] = useState("");
  const [amBlockSize, setAmBlockSize] = useState(16);

  const [lowRam, setLowRam] = useState(false);
  const [isValid, setIsValid] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const is23 = activeModel?.version === "2.3";

  useEffect(() => {
    if (!recallPayload) return;
    if (["ic_lora", "hdr_ic_lora", "demosaic", "add_mosaic"].includes(recallPayload.kind)) {
      setTab(recallPayload.kind as ControlTab);
      const p = recallPayload.params;
      if (typeof p.prompt === "string") setPrompt(p.prompt);
      if (typeof p.lora_path === "string") setLoraPath(p.lora_path);
      if (typeof p.video_conditioning === "string") setControlPath(p.video_conditioning);
      if (typeof p.input === "string") {
        setHdrInput(p.input);
        setDmInput(p.input);
        setAmInput(p.input);
      }
      if (typeof p.low_ram === "boolean") setLowRam(p.low_ram);
    }
  }, [recallPayload]);

  const params = useMemo(() => {
    if (tab === "ic_lora") {
      return {
        kind: "ic_lora",
        model: activeModelPath,
        prompt: prompt || "A cinematic controlled scene",
        lora_path: loraPath || "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
        lora_strength: 1.0,
        video_conditioning: controlPath || "depth.mp4",
        conditioning_strength: 1.0,
        width: 768,
        height: 512,
        frames: 97,
        frame_rate: 24,
        topology,
        low_ram: lowRam,
      };
    }
    if (tab === "hdr_ic_lora") {
      return {
        kind: "hdr_ic_lora",
        model: activeModelPath,
        input: hdrInput || "source_sdr.mp4",
        hdr_lora: hdrLora || "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors",
        text_embeddings: hdrEmb || "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors",
        high_quality: highQuality,
        low_ram: lowRam,
      };
    }
    if (tab === "demosaic") {
      const out: Record<string, unknown> = {
        kind: "demosaic",
        model: activeModelPath,
        input: dmInput || "mosaiced.mp4",
        lora: dmLora || "demosaic_lora.safetensors",
        detector: dmDetector,
        low_ram: lowRam,
      };
      if (dmOnnx.trim()) out.detector_onnx = dmOnnx.trim();
      return out;
    }
    return {
      kind: "add_mosaic",
      input: amInput || "clean.mp4",
      random_mosaic: true,
      block_size: amBlockSize,
    };
  }, [
    tab,
    activeModelPath,
    prompt,
    loraPath,
    controlPath,
    topology,
    lowRam,
    hdrInput,
    hdrLora,
    hdrEmb,
    highQuality,
    dmInput,
    dmLora,
    dmDetector,
    dmOnnx,
    amInput,
    amBlockSize,
  ]);

  const handleSubmit = async () => {
    setSubmitting(true);
    setErr(null);
    try {
      await submitJob(params);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "提交失败");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-5 pb-10">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight m-0">控制与增强</h1>
          <p className="text-[12.5px] mt-0.5 m-0" style={{ color: "var(--text-secondary)" }}>
            结构引导视频生成、SDR 转 HDR 调色升级与视频去马赛克
          </p>
        </div>
        <div className="apple-segmented">
          {(
            [
              { id: "ic_lora", label: "结构控制 (IC-LoRA)" },
              { id: "hdr_ic_lora", label: "SDR 转 HDR", disabled: is23 },
              { id: "demosaic", label: "视频去马赛克" },
              { id: "add_mosaic", label: "合成马赛克" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={"disabled" in item && item.disabled}
              onClick={() => setTab(item.id)}
              className={`apple-segmented-item ${tab === item.id ? "active" : ""}`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <ResultPanel compact />

      <div className="apple-card p-4 space-y-4">
        {tab === "ic_lora" && (
          <>
            <MediaInput
              label="1. 拖入控制视频或参考图（深度图 / 线稿 / 姿态）"
              value={controlPath}
              onChange={setControlPath}
              accept="video/*,image/*"
              kindHint="video"
            />
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="2. 描述期望生成的画面风格与内容..."
              className="apple-input resize-none !border-transparent focus:!border-[var(--accent)]"
              style={{ background: "var(--bg-subtle)" }}
            />
            <input
              type="text"
              value={loraPath}
              onChange={(e) => setLoraPath(e.target.value)}
              placeholder="3. IC-LoRA 权重路径或 HF 仓库 (如 Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details)"
              className="apple-input font-mono-num !text-[12px]"
            />
          </>
        )}

        {tab === "hdr_ic_lora" && (
          <>
            <MediaInput
              label="1. 拖入需要升级为 HDR 的 SDR 视频"
              value={hdrInput}
              onChange={setHdrInput}
              accept="video/*"
              kindHint="video"
              helper="输出 10-bit BT.2020 HLG 视频 + ACEScg EXR"
            />
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input
                type="text"
                value={hdrLora}
                onChange={(e) => setHdrLora(e.target.value)}
                placeholder="HDR IC-LoRA 本地 .safetensors 路径"
                className="apple-input font-mono-num !text-[12px]"
              />
              <input
                type="text"
                value={hdrEmb}
                onChange={(e) => setHdrEmb(e.target.value)}
                placeholder="Scene Embeddings 本地 .safetensors 路径"
                className="apple-input font-mono-num !text-[12px]"
              />
            </div>
          </>
        )}

        {tab === "demosaic" && (
          <>
            <MediaInput
              label="1. 拖入带马赛克的视频"
              value={dmInput}
              onChange={setDmInput}
              accept="video/*"
              kindHint="video"
              helper="流式 ROI 修复，无损保留原音频"
            />
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input
                type="text"
                value={dmLora}
                onChange={(e) => setDmLora(e.target.value)}
                placeholder="Demosaic LoRA (.safetensors)"
                className="apple-input font-mono-num !text-[12px]"
              />
              <div className="apple-segmented w-fit">
                {(["auto", "grid", "onnx"] as const).map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setDmDetector(d)}
                    className={`apple-segmented-item !py-1 !px-3 !text-[12px] ${dmDetector === d ? "active" : ""}`}
                  >
                    检测: {d.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
          </>
        )}

        {tab === "add_mosaic" && (
          <>
            <MediaInput
              label="1. 拖入清晰视频（生成马赛克测试样本）"
              value={amInput}
              onChange={setAmInput}
              accept="video/*"
              kindHint="video"
            />
            <div className="flex items-center gap-2">
              <span className="text-[12px]" style={{ color: "var(--text-secondary)" }}>
                像素块大小
              </span>
              <div className="apple-segmented">
                {[8, 12, 16, 24, 32].map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    onClick={() => setAmBlockSize(sz)}
                    className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] font-mono-num ${amBlockSize === sz ? "active" : ""}`}
                  >
                    {sz}px
                  </button>
                ))}
              </div>
            </div>
          </>
        )}

        <div className="flex items-center justify-between flex-wrap gap-2 pt-1">
          <div className="flex items-center gap-2">
            {tab !== "add_mosaic" && (
              <button
                type="button"
                onClick={() => setLowRam((v) => !v)}
                className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                style={lowRam ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
              >
                低显存
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowPro((s) => !s)}
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              style={showPro ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>更多</span>
            </button>
          </div>

          <button
            type="button"
            onClick={handleSubmit}
            disabled={submitting || !isValid || (tab !== "add_mosaic" && !activeModelPath)}
            className="apple-btn-primary !px-5"
          >
            <Play className="w-4 h-4" />
            <span>开始处理</span>
          </button>
        </div>
        {err && <div className="text-[12px] text-[#ff3b30]">{err}</div>}
      </div>

      {showPro && (
        <div className="apple-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold">高级选项</span>
            <button
              type="button"
              onClick={() => setShowCli((s) => !s)}
              className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px]"
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>{showCli ? "隐藏 CLI" : "查看 CLI"}</span>
            </button>
          </div>
          {tab === "ic_lora" && (
            <div className="flex items-center gap-2">
              <span className="text-[12px]" style={{ color: "var(--text-secondary)" }}>拓扑模式</span>
              <select value={topology} onChange={(e) => setTopology(e.target.value as typeof topology)} className="apple-input w-56">
                <option value="two-stage">两阶段 (默认)</option>
                <option value="stage-2-ic-lora">Stage 2 保留控制</option>
                <option value="single-stage">单阶段全分辨率</option>
                <option value="upsample-only">仅放大</option>
              </select>
            </div>
          )}
          {tab === "hdr_ic_lora" && (
            <label className="inline-flex items-center gap-2 text-[12.5px] cursor-pointer">
              <input type="checkbox" checked={highQuality} onChange={(e) => setHighQuality(e.target.checked)} />
              <span>高质量双倍帧率内部处理 (--high-quality)</span>
            </label>
          )}
          {tab === "demosaic" && (
            <input
              type="text"
              value={dmOnnx}
              onChange={(e) => setDmOnnx(e.target.value)}
              placeholder="ONNX 检测模型路径 (可选，如 rf-detr.onnx)"
              className="apple-input font-mono-num !text-[12px]"
            />
          )}
          {showCli && <CliPreviewCard params={params} onValidityChange={setIsValid} />}
        </div>
      )}
    </div>
  );
};
