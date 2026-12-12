import React from "react";
import {
  Clapperboard,
  Cpu,
  Film,
  FolderHeart,
  GraduationCap,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { useStudio } from "../store/studio";
import type { WorkspaceId } from "../types";

const NAV_ITEMS: { id: WorkspaceId; label: string; subtitle: string; icon: React.FC<{ className?: string }> }[] = [
  { id: "create", label: "创作生成", subtitle: "T2V · I2V · DFR", icon: Sparkles },
  { id: "edit", label: "音视频编辑", subtitle: "A2V · Retake · Extend", icon: Clapperboard },
  { id: "control", label: "控制与增强", subtitle: "IC-LoRA · HDR · Demosaic", icon: SlidersHorizontal },
  { id: "train", label: "LoRA 训练", subtitle: "Slice · Preprocess · Train", icon: GraduationCap },
  { id: "library", label: "作品画廊", subtitle: "历史输出与参数复用", icon: FolderHeart },
  { id: "models", label: "模型与系统", subtitle: "权重包 · 硬件环境", icon: Cpu },
];

export const Sidebar: React.FC = () => {
  const { workspace, setWorkspace, systemInfo } = useStudio();

  return (
    <aside
      className="w-[232px] shrink-0 flex flex-col justify-between select-none"
      style={{
        background: "var(--bg-sidebar)",
        backdropFilter: "blur(24px)",
        WebkitBackdropFilter: "blur(24px)",
        borderRight: "1px solid var(--border-hairline)",
      }}
    >
      <div className="p-4">
        {/* Brand */}
        <div className="flex items-center gap-2.5 px-2 pt-1 pb-5">
          <div
            className="w-8 h-8 rounded-[9px] flex items-center justify-center text-white shadow-sm"
            style={{ background: "linear-gradient(135deg, #0071e3, #5856d6)" }}
          >
            <Film className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="text-[14px] font-semibold tracking-tight leading-tight">LTX-2 Studio</div>
            <div className="text-[11px] leading-tight mt-0.5" style={{ color: "var(--text-secondary)" }}>
              Apple Silicon · MLX
            </div>
          </div>
        </div>

        {/* Navigation */}
        <nav className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = workspace === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setWorkspace(item.id)}
                className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-[10px] text-left transition-colors cursor-pointer"
                style={{
                  background: active ? "var(--accent-soft)" : "transparent",
                  color: active ? "var(--accent)" : "var(--text-primary)",
                }}
              >
                <Icon className="w-[17px] h-[17px] shrink-0" />
                <div className="min-w-0">
                  <div className="text-[13px] font-medium leading-snug truncate">{item.label}</div>
                  <div
                    className="text-[11px] leading-tight truncate"
                    style={{ color: active ? "var(--accent)" : "var(--text-tertiary)", opacity: active ? 0.85 : 1 }}
                  >
                    {item.subtitle}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Host Pill */}
      <div className="p-3.5" style={{ borderTop: "1px solid var(--border-hairline)" }}>
        <div className="px-2 py-1.5 rounded-lg" style={{ background: "var(--bg-subtle)" }}>
          <div className="text-[11px] font-medium truncate" style={{ color: "var(--text-primary)" }}>
            {systemInfo?.chip || "Apple Silicon"}
          </div>
          <div className="text-[11px] font-mono-num mt-0.5" style={{ color: "var(--text-secondary)" }}>
            {systemInfo?.memory_gb ? `${systemInfo.memory_gb} GB 统一内存` : "本地推理模式"}
          </div>
        </div>
      </div>
    </aside>
  );
};
