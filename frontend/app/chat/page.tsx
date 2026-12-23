"use client";

import { useEffect, useRef, useState } from "react";
import { Camera, Globe, Menu, Search, ShieldAlert } from "lucide-react";
import { useChat } from "@/hooks/useChat";
import { Sidebar } from "@/components/chat/Sidebar";
import { Composer } from "@/components/chat/Composer";
import { MessageBubble } from "@/components/chat/MessageBubble";

const SUGGESTIONS = [
  { icon: Search, text: "What triggers eczema flare-ups?" },
  { icon: Globe, text: "Latest research on eczema treatments" },
  { icon: Search, text: "Is psoriasis contagious?" },
  { icon: Camera, text: "Upload a photo of a rash to analyse it" },
];

export default function ChatPage() {
  const chat = useChat();
  const [menuOpen, setMenuOpen] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);
  const last = chat.messages.at(-1);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [chat.messages.length, last?.content.length, last?.status]);

  const empty = chat.messages.length === 0;

  return (
    <div className="bg-aura flex h-dvh overflow-hidden">
      <Sidebar
        sessions={chat.sessions}
        activeId={chat.sessionId}
        onNew={chat.newChat}
        onOpen={chat.openSession}
        onDelete={chat.deleteSession}
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b border-blush-100/70 bg-black/50 px-4 py-3 backdrop-blur md:px-8">
          <button onClick={() => setMenuOpen(true)} className="rounded-lg p-1.5 hover:bg-blush-100 md:hidden" aria-label="Open menu">
            <Menu className="h-5 w-5" />
          </button>
          <p className="font-medium">{empty ? "New consultation" : "Consultation"}</p>
          <span className="ml-auto hidden items-center gap-1.5 text-xs text-muted sm:flex">
            <ShieldAlert className="h-3.5 w-3.5" /> Information only — not a diagnosis
          </span>
        </header>

        {chat.backendError && (
          <div className="bg-amber-500/10 px-4 py-2 text-center text-sm text-amber-300">{chat.backendError}</div>
        )}

        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-3xl px-4 py-8 md:px-6">
            {empty ? (
              <div className="pt-10 text-center md:pt-20">
                <h1 className="font-display text-gradient text-4xl font-semibold md:text-5xl">How&apos;s your skin today?</h1>
                <p className="mt-3 text-muted">Ask anything about your skin, or upload a photo.</p>
                <div className="mt-10 grid gap-3 sm:grid-cols-2">
                  {SUGGESTIONS.map(({ icon: Icon, text }) => (
                    <button
                      key={text}
                      onClick={() => !text.startsWith("Upload") && chat.send(text)}
                      className="glass flex items-center gap-3 rounded-2xl px-4 py-3.5 text-left text-sm transition hover:-translate-y-0.5 hover:border-blush-400 hover:shadow-[0_0_18px_rgba(255,20,147,0.35)]"
                    >
                      <Icon className="h-4 w-4 shrink-0 text-blush-500" />
                      {text}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="space-y-6">
                {chat.messages.map((m) => (
                  <MessageBubble key={m.id} m={m} />
                ))}
              </div>
            )}
            <div ref={endRef} />
          </div>
        </div>

        <div className="mx-auto w-full max-w-3xl px-4 pb-4 md:px-6">
          <Composer busy={chat.busy} onSend={chat.send} onStop={chat.stop} />
          <p className="mt-2 text-center text-[11px] text-muted">
            DermaFlow can make mistakes. For diagnosis or treatment, consult a dermatologist.
          </p>
        </div>
      </main>
    </div>
  );
}
