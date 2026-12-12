import React, { useEffect, useMemo, useState } from "react";
import { Play, SlidersHorizontal, Terminal } from "lucide-react";
import { CliPreviewCard } from "../components/CliPreviewCard";
import { MediaInput } from "../components/MediaInput";
import { ResultPanel } from "../components/ResultPanel";
import { useStudio } from "../store/studio";
import type { MediaProbeResult } from "../types";

type EditTab = "a2v" | "retake" | "extend" | "lipdub";

const EXTEND_PRESETS = [
  { label: "+1.3 秒", latent: 4 },
  { label: "+2.7 秒", latent: 8 },
  { label: "+4 秒", latent: 12 },
  { label: "+8 秒", latent: 24 },
];

export const EditAudioWorkspace: React.FC = () => {
  const { activeModelPath, activeModel, submitJob, recallPayload } = useStudio();
  const [tab, setTab] = useState<EditTab>("a2v");
  const [prompt, setPrompt] = useState("");
  const [lowRam, setLowRam] = useState(false);
  const [showPro, setShowPro] = useState(false);
  const [showCli, setShowCli] = useState(false);

  // A2V
  const [a2vMode, setA2vMode] = useState<"distilled" | "dev" | "dfr">("distilled");
  const [audioPath, setAudioPath] = useState("");
  const [refImage, setRefImage] = useState("");
  const [width, setWidth] = useState(768);
  const [height, setHeight] = useState(512);
  const [frames, setFrames] = useState(97);

  // Retake / Extend
  const [videoPath, setVideoPath] = useState("");
  const [videoFps, setVideoFps] = useState(24);
  const [retakeStartSec, setRetakeStartSec] = useState(0.5);
  const [retakeEndSec, setRetakeEndSec] = useState(2.0);
  const [retakeDistilled, setRetakeDistilled] = useState(true);
  const [noRegenAudio, setNoRegenAudio] = useState(false);

  const [extendLatent, setExtendLatent] = useState(12);
  const [extendDistilled, setExtendDistilled] = useState(true);

  // LipDub
  const [lipdubLora, setLipdubLora] = useState("Lightricks/LTX-2.3-22b-IC-LoRA-LipDub");

  const [isValid, setIsValid] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const is25 = activeModel?.version === "2.5";

  useEffect(() => {
    if (!recallPayload) return;
    if (["a2v", "retake", "extend", "lipdub"].includes(recallPayload.kind)) {
      setTab(recallPayload.kind as EditTab);
      const p = recallPayload.params;
      if (typeof p.prompt === "string") setPrompt(p.prompt);
      if (typeof p.video === "string") setVideoPath(p.video);
      if (typeof p.reference_video === "string") setVideoPath(p.reference_video);
      if (typeof p.audio === "string") setAudioPath(p.audio);
      if (typeof p.low_ram === "boolean") setLowRam(p.low_ram);
    }
  }, [recallPayload]);

  const handleVideoChange = (path: string, probe?: MediaProbeResult) => {
    setVideoPath(path);
    if (probe?.fps) setVideoFps(probe.fps);
  };

  const retakeStartLatent = Math.max(0, Math.round((retakeStartSec * videoFps) / 8));
  const retakeEndLatent = Math.max(retakeStartLatent + 1, Math.round((retakeEndSec * videoFps) / 8));

  const params = useMemo(() => {
    if (tab === "a2v") {
      return {
        kind: "a2v",
        mode: a2vMode,
        model: activeModelPath,
        prompt: prompt || "A singer performing naturally",
        audio: audioPath || "audio.wav",
        width,
        height,
        frames,
        frame_rate: 24,
        images: refImage.trim() ? [{ path: refImage.trim(), frame_idx: "0", strength: 1.0, binding: "auto" }] : [],
        low_ram: lowRam,
      };
    }
    if (tab === "retake") {
      return {
        kind: "retake",
        model: activeModelPath,
        prompt: prompt || "New action",
        video: videoPath || "source.mp4",
        start: retakeStartLatent,
        end: retakeEndLatent,
        distilled: retakeDistilled,
        no_regen_audio: noRegenAudio,
        low_ram: lowRam,
      };
    }
    if (tab === "extend") {
      return {
        kind: "extend",
        model: activeModelPath,
        prompt: prompt || "Continue the scene smoothly",
        video: videoPath || "source.mp4",
        extend_frames: extendLatent,
        direction: "after",
        distilled: extendDistilled,
        images:
          extendDistilled && refImage.trim()
            ? [{ path: refImage.trim(), frame_idx: "last", strength: 0.7, binding: "guide" }]
            : [],
        low_ram: lowRam,
      };
    }
    return {
      kind: "lipdub",
      model: activeModelPath,
      prompt: prompt || "A person speaking clearly",
      reference_video: videoPath || "clip.mp4",
      lora_path: lipdubLora,
      lora_strength: 1.0,
      low_ram: lowRam,
    };
  }, [
    tab,
    a2vMode,
    activeModelPath,
    prompt,
    audioPath,
    width,
    height,
    frames,
    refImage,
    lowRam,
    videoPath,
    retakeStartLatent,
    retakeEndLatent,
    retakeDistilled,
    noRegenAudio,
    extendLatent,
    extendDistilled,
    lipdubLora,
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
      {/* Top Tabs */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight m-0">音视频编辑</h1>
          <p className="text-[12.5px] mt-0.5 m-0" style={{ color: "var(--text-secondary)" }}>
            拖入素材，选择场景即可完成配音生画、重拍片段或续写镜头
          </p>
        </div>
        <div className="apple-segmented">
          {(
            [
              { id: "a2v", label: "音频配画面" },
              { id: "retake", label: "局部重拍" },
              { id: "extend", label: "视频续写" },
              { id: "lipdub", label: "口型同步", disabled: is25 },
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

      {/* Preview Stage */}
      <ResultPanel compact />

      {/* Clean Action Card */}
      <div className="apple-card p-4 space-y-4">
        {tab === "a2v" && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <MediaInput
              label="1. 上传音频文件"
              value={audioPath}
              onChange={setAudioPath}
              accept="audio/*"
              kindHint="audio"
              helper="支持 WAV / MP3 / FLAC"
            />
            <MediaInput
              label="2. 人物/画面参考图 (可选)"
              value={refImage}
              onChange={setRefImage}
              accept="image/*"
              kindHint="image"
              helper="锚定出镜人物外观"
            />
          </div>
        )}

        {(tab === "retake" || tab === "extend" || tab === "lipdub") && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <MediaInput
              label="1. 上传源视频"
              value={videoPath}
              onChange={handleVideoChange}
              accept="video/*"
              kindHint="video"
              helper="自动读取分辨率与帧率"
            />
            {tab === "extend" && (
              <MediaInput
                label="2. 外观锚点图 (可选)"
                value={refImage}
                onChange={setRefImage}
                accept="image/*"
                kindHint="image"
                helper="防止长视频续写时人脸漂移"
              />
            )}
            {tab === "retake" && (
              <div
                className="rounded-[12px] p-3.5 flex flex-col justify-center space-y-2.5"
                style={{ background: "var(--bg-subtle)" }}
              >
                <div className="text-[12.5px] font-medium">2. 选择要重拍的时间段 (秒)</div>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    step={0.5}
                    min={0}
                    value={retakeStartSec}
                    onChange={(e) => setRetakeStartSec(Number(e.target.value))}
                    className="apple-input font-mono-num w-24"
                  />
                  <span style={{ color: "var(--text-secondary)" }}>至</span>
                  <input
                    type="number"
                    step={0.5}
                    min={0.5}
                    value={retakeEndSec}
                    onChange={(e) => setRetakeEndSec(Number(e.target.value))}
                    className="apple-input font-mono-num w-24"
                  />
                  <span className="text-[11.5px]" style={{ color: "var(--text-tertiary)" }}>
                    秒 (潜帧 {retakeStartLatent}–{retakeEndLatent})
                  </span>
                </div>
              </div>
            )}
            {tab === "lipdub" && (
              <div className="flex flex-col justify-center space-y-1.5">
                <label className="text-[12.5px] font-medium">LipDub LoRA</label>
                <input
                  type="text"
                  value={lipdubLora}
                  onChange={(e) => setLipdubLora(e.target.value)}
                  className="apple-input font-mono-num"
                />
              </div>
            )}
          </div>
        )}

        {/* Prompt */}
        <textarea
          rows={2}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder={
            tab === "a2v"
              ? "描述画面与表演状态，例如：一位女歌手在温暖舞台灯光下深情演唱..."
              : tab === "retake"
                ? "描述这段时间想替换成什么新动作..."
                : "描述接下来镜头如何自然延续..."
          }
          className="apple-input !text-[13.5px] resize-none !border-transparent focus:!border-[var(--accent)]"
          style={{ background: "var(--bg-subtle)" }}
        />

        {/* Quick Pills + Submit */}
        <div className="flex items-center justify-between flex-wrap gap-2.5">
          <div className="flex items-center flex-wrap gap-2">
            {tab === "a2v" && (
              <>
                <div className="apple-segmented">
                  {(
                    [
                      { id: "distilled", label: "极速" },
                      { id: "dev", label: "标准" },
                      { id: "dfr", label: "细节增强" },
                    ] as const
                  ).map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setA2vMode(m.id)}
                      className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${a2vMode === m.id ? "active" : ""}`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
                <div className="apple-segmented">
                  {[
                    { label: "横屏", w: 768, h: 512 },
                    { label: "竖屏", w: 512, h: 768 },
                  ].map((r) => (
                    <button
                      key={r.label}
                      type="button"
                      onClick={() => {
                        setWidth(r.w);
                        setHeight(r.h);
                      }}
                      className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${width === r.w ? "active" : ""}`}
                    >
                      {r.label}
                    </button>
                  ))}
                </div>
              </>
            )}

            {tab === "extend" && (
              <div className="apple-segmented">
                {EXTEND_PRESETS.map((p) => (
                  <button
                    key={p.latent}
                    type="button"
                    onClick={() => setExtendLatent(p.latent)}
                    className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${extendLatent === p.latent ? "active" : ""}`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            )}

            {tab === "retake" && (
              <label className="inline-flex items-center gap-1.5 text-[12px] cursor-pointer">
                <input type="checkbox" checked={noRegenAudio} onChange={(e) => setNoRegenAudio(e.target.checked)} />
                <span>保留原音频</span>
              </label>
            )}
          </div>

          <div className="flex items-center gap-2 ml-auto">
            <button
              type="button"
              onClick={() => setLowRam((v) => !v)}
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              style={lowRam ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            >
              低显存
            </button>
            <button
              type="button"
              onClick={() => setShowPro((s) => !s)}
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              style={showPro ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>更多</span>
            </button>
            <button
              type="button"
              onClick={handleSubmit}
              disabled={submitting || !isValid || !activeModelPath}
              className="apple-btn-primary !px-5"
            >
              <Play className="w-4 h-4" />
              <span>开始处理</span>
            </button>
          </div>
        </div>
        {err && <div className="text-[12px] text-[#ff3b30]">{err}</div>}
      </div>

      {showPro && (
        <div className="apple-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold">更多选项</span>
            <button
              type="button"
              onClick={() => setShowCli((s) => !s)}
              className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px]"
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>{showCli ? "隐藏 CLI" : "查看 CLI"}</span>
            </button>
          </div>
          <div className="flex flex-wrap gap-4 text-[12.5px]">
            {tab === "a2v" && (
              <div className="inline-flex items-center gap-2">
                <span style={{ color: "var(--text-secondary)" }}>总帧数</span>
                <input
                  type="number"
                  step={8}
                  value={frames}
                  onChange={(e) => setFrames(Number(e.target.value))}
                  className="apple-input w-24 font-mono-num !py-1"
                />
              </div>
            )}
            {tab === "retake" && (
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={retakeDistilled}
                  onChange={(e) => setRetakeDistilled(e.target.checked)}
                />
                <span>使用快速蒸馏模式 (--distilled)</span>
              </label>
            )}
            {tab === "extend" && (
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={extendDistilled}
                  onChange={(e) => setExtendDistilled(e.target.checked)}
                />
                <span>使用快速蒸馏续写 (--distilled)</span>
              </label>
            )}
          </div>
          {showCli && <CliPreviewCard params={params} onValidityChange={setIsValid} />}
        </div>
      )}
    </div>
  );
};
