"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, streamChat, type Message, type Session } from "@/lib/api";

const uid = () => Math.random().toString(36).slice(2);

function readSessionFromUrl(): string | null {
  if (typeof window === "undefined") return null;
  return new URLSearchParams(window.location.search).get("s");
}

function writeSessionToUrl(id: string | null) {
  const url = new URL(window.location.href);
  if (id) url.searchParams.set("s", id);
  else url.searchParams.delete("s");
  window.history.replaceState(null, "", url);
}

export function useChat() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const openChatRef = useRef<string | null>(null); // the chat the user is looking at right now
  const recheckRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await api.sessions());
      setBackendError(null);
    } catch {
      setBackendError("Can't reach the DermaFlow API. Is the backend running?");
    }
  }, []);

  const openSession = useCallback(async (id: string) => {
    abortRef.current?.abort();
    openChatRef.current = id;
    setSessionId(id);
    writeSessionToUrl(id);

    const load = async () => {
      clearTimeout(recheckRef.current);
      try {
        const { messages, pending } = await api.session(id);
        if (openChatRef.current !== id) return; // the user already opened another chat
        const saved = messages.map((m) => ({ ...m, id: uid() }));
        if (!pending) {
          setMessages(saved);
          return;
        }
        // The answer is still being written in the background: show what is saved,
        // and load the chat from the DB again in 2 seconds.
        setMessages([...saved, { id: uid(), role: "assistant", content: "", streaming: true, status: "Still answering…" }]);
        clearTimeout(recheckRef.current);
        recheckRef.current = setTimeout(load, 2000);
      } catch {
        setMessages([]);
        setSessionId(null);
        writeSessionToUrl(null);
      }
    };
    await load();
  }, []);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    clearTimeout(recheckRef.current);
    openChatRef.current = null;
    setSessionId(null);
    setMessages([]);
    writeSessionToUrl(null);
  }, []);

  const deleteSession = useCallback(
    async (id: string) => {
      await api.deleteSession(id).catch(() => {});
      if (id === sessionId) newChat();
      refreshSessions();
    },
    [sessionId, newChat, refreshSessions],
  );

  useEffect(() => {
    // Sync from the URL and the API once on mount (external systems -> state).
    // eslint-disable-next-line react-hooks/set-state-in-effect
    refreshSessions();
    const s = readSessionFromUrl();
    if (s) openSession(s);
  }, [refreshSessions, openSession]);

  const send = useCallback(
    async (text: string, imageId?: string | null, condition?: string | null) => {
      if (busy || (!text.trim() && !imageId)) return;
      const botId = uid();
      setMessages((m) => [
        ...m,
        { id: uid(), role: "user", content: text.trim(), image_id: imageId ?? null },
        { id: botId, role: "assistant", content: "", streaming: true, status: "Thinking…" },
      ]);
      setBusy(true);
      const patch = (fn: (m: Message) => Message) =>
        setMessages((all) => all.map((m) => (m.id === botId ? fn(m) : m)));

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      try {
        for await (const ev of streamChat(
          { message: text.trim(), session_id: sessionId, image_id: imageId, condition },
          ctrl.signal,
        )) {
          switch (ev.event) {
            case "session":
              if (ev.session_id !== sessionId) {
                setSessionId(ev.session_id);
                writeSessionToUrl(ev.session_id);
              }
              break;
            case "status":
              patch((m) => ({ ...m, status: ev.message }));
              break;
            case "route":
              patch((m) => ({ ...m, intent: ev.intent }));
              break;
            case "vision":
              patch((m) => ({ ...m, vision: ev.data }));
              break;
            case "token":
              patch((m) => ({ ...m, content: m.content + ev.text, status: null }));
              break;
            case "citations":
              patch((m) => ({ ...m, citations: ev.data }));
              break;
            case "done":
              patch((m) => ({ ...m, used_web: ev.used_web, intent: ev.intent }));
              break;
            case "error":
              patch((m) => ({ ...m, error: ev.message }));
              break;
          }
        }
      } catch (e) {
        if ((e as Error).name !== "AbortError") {
          patch((m) => ({ ...m, error: (e as Error).message || "Network error" }));
        }
      } finally {
        patch((m) => ({ ...m, streaming: false, status: null }));
        setBusy(false);
        refreshSessions();
      }
    },
    [busy, sessionId, refreshSessions],
  );

  const stop = useCallback(() => abortRef.current?.abort(), []);

  return { sessions, sessionId, messages, busy, backendError, send, stop, newChat, openSession, deleteSession };
}
