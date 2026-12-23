"use client";

import Link from "next/link";
import { MessageCircle, Plus, Trash2, X } from "lucide-react";
import type { Session } from "@/lib/api";

type Props = {
  sessions: Session[];
  activeId: string | null;
  onNew: () => void;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  open: boolean;
  onClose: () => void;
};

export function Sidebar({ sessions, activeId, onNew, onOpen, onDelete, open, onClose }: Props) {
  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-black/70 md:hidden" onClick={onClose} />}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-blush-100 bg-black/80 backdrop-blur-xl transition-transform md:static md:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between px-5 pb-3 pt-5">
          <Link href="/" className="font-display text-gradient text-xl font-semibold">
            DermaFlow AI
          </Link>
          <button onClick={onClose} className="rounded-lg p-1 text-muted hover:bg-blush-100 md:hidden" aria-label="Close menu">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="px-4">
          <button
            onClick={() => {
              onNew();
              onClose();
            }}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-blush-200 bg-blush-50 py-2.5 text-sm font-medium text-blush-600 transition hover:bg-blush-100"
          >
            <Plus className="h-4 w-4" /> New chat
          </button>
        </div>
        <p className="px-5 pb-1 pt-5 text-xs font-medium uppercase tracking-wide text-muted">History</p>
        <nav className="flex-1 space-y-0.5 overflow-y-auto px-3 pb-4">
          {sessions.length === 0 && <p className="px-2 py-3 text-sm text-muted">No conversations yet.</p>}
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`group flex items-center gap-2 rounded-xl px-2.5 py-2 text-sm transition ${
                s.id === activeId ? "bg-blush-100 text-ink shadow-sm" : "text-ink/75 hover:bg-blush-50"
              }`}
            >
              <button
                onClick={() => {
                  onOpen(s.id);
                  onClose();
                }}
                className="flex min-w-0 flex-1 items-center gap-2 text-left"
              >
                <MessageCircle className="h-4 w-4 shrink-0 text-blush-400" />
                <span className="truncate">{s.title || "Untitled"}</span>
              </button>
              <button
                onClick={() => onDelete(s.id)}
                className="rounded p-1 text-muted opacity-0 transition hover:text-blush-600 group-hover:opacity-100"
                aria-label="Delete conversation"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </nav>
      </aside>
    </>
  );
}
