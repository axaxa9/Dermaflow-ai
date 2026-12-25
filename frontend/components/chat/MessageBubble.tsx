"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertCircle, Loader2, Sparkles } from "lucide-react";
import { imageUrl, type Message } from "@/lib/api";
import { VisionCard } from "./Cards";

/** Chats saved by older versions still contain "[2]" markers: hide them. */
const hideMarkers = (md: string) => md.replace(/ ?\[\d{1,2}\](?!\()/g, "");

export function MessageBubble({ m }: { m: Message }) {
  if (m.role === "user") {
    return (
      <div className="animate-fade-up flex justify-end">
        <div className="max-w-[85%] space-y-2">
          {m.image_id && (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={imageUrl(m.image_id)} alt="Uploaded skin photo" className="ml-auto max-h-60 rounded-2xl object-cover shadow-sm" />
          )}
          {m.content && (
            <div className="rounded-3xl rounded-br-md bg-gradient-to-br from-blush-500 to-blush-400 px-4 py-2.5 text-[0.95rem] text-white shadow-[0_0_14px_rgba(255,20,147,0.45)]">
              {m.content}
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="animate-fade-up flex gap-3">
      <div className="mt-1 grid h-8 w-8 shrink-0 place-items-center rounded-full bg-gradient-to-br from-blush-200 to-blush-100 ring-1 ring-blush-400/60">
        <Sparkles className="h-4 w-4 text-blush-600" />
      </div>
      <div className="min-w-0 flex-1 space-y-3">
        {m.vision && <VisionCard v={m.vision} />}

        <div className="glass rounded-3xl rounded-tl-md px-5 py-3.5 shadow-sm">
          {m.status && !m.content && (
            <p className="flex items-center gap-2 text-sm text-muted">
              <Loader2 className="h-4 w-4 animate-spin text-blush-400" /> {m.status}
            </p>
          )}
          {m.content && (
            <div className={`prose-derma ${m.streaming ? "caret" : ""}`}>
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: ({ href, children }) => (
                    <a href={href} target="_blank" rel="noreferrer" className="text-blush-600 underline">
                      {children}
                    </a>
                  ),
                }}
              >
                {hideMarkers(m.content)}
              </ReactMarkdown>
            </div>
          )}
          {m.error && (
            <p className="mt-2 flex items-center gap-2 text-sm text-red-400">
              <AlertCircle className="h-4 w-4" /> {m.error}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
