import { ScanFace } from "lucide-react";
import type { VisionResult } from "@/lib/api";

const likelihoodStyle = {
  high: "w-full bg-blush-500 shadow-[0_0_8px_rgba(255,20,147,0.8)]",
  moderate: "w-2/3 bg-blush-400",
  low: "w-1/3 bg-blush-300",
} as const;

export function VisionCard({ v }: { v: VisionResult }) {
  if (v.error) return null;
  const features = [
    ["Lesion", v.lesion_type],
    ["Colour", v.color],
    ["Texture", v.texture],
    ["Pattern", v.distribution],
    ["Location", v.body_location],
  ].filter(([, x]) => x && x !== "unknown");

  return (
    <div className="rounded-2xl border border-blush-100 bg-black/60 p-4">
      <div className="flex items-center gap-2 text-sm font-medium text-blush-700">
        <ScanFace className="h-4 w-4" /> Photo analysis
      </div>
      {v.image_quality === "poor" || v.is_skin_image === false ? (
        <p className="mt-2 text-sm text-muted">
          {v.is_skin_image === false ? "This doesn't look like a skin photo." : `Image quality too low: ${v.quality_issue}`}
        </p>
      ) : (
        <>
          {features.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {features.map(([k, x]) => (
                <span key={k} className="rounded-full bg-blush-50 px-2.5 py-1 text-xs text-ink/80">
                  <span className="text-muted">{k}:</span> {x}
                </span>
              ))}
            </div>
          )}
          {!!v.possible_conditions?.length && (
            <div className="mt-4 space-y-2.5">
              {v.possible_conditions.map((p) => (
                <div key={p.name}>
                  <div className="flex justify-between text-sm">
                    <span className="font-medium">{p.name}</span>
                    <span className="text-xs capitalize text-muted">{p.likelihood}</span>
                  </div>
                  <div className="mt-1 h-1.5 rounded-full bg-blush-100">
                    <div className={`h-1.5 rounded-full ${likelihoodStyle[p.likelihood]}`} />
                  </div>
                  <p className="mt-1 text-xs text-muted">{p.reasoning}</p>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
