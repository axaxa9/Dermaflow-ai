export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

export type Citation = {
  n: number;
  kind: "kb" | "web";
  title: string | null;
  source: string | null;
  section: string | null;
  page: number | null;
  url: string | null;
  snippet: string;
};

export type PossibleCondition = {
  name: string;
  condition_key: string;
  likelihood: "high" | "moderate" | "low";
  reasoning: string;
};

export type VisionResult = {
  error?: string;
  is_skin_image?: boolean;
  image_quality?: "good" | "acceptable" | "poor";
  quality_issue?: string;
  lesion_type?: string;
  color?: string;
  distribution?: string;
  body_location?: string;
  texture?: string;
  description?: string;
  possible_conditions?: PossibleCondition[];
};

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  image_id?: string | null;
  intent?: string | null;
  citations?: Citation[];
  vision?: VisionResult | null;
  used_web?: boolean;
  // client-only
  status?: string | null;
  streaming?: boolean;
  error?: string | null;
};

export type Session = { id: string; title: string; created_at: string; updated_at: string };

export type StreamEvent =
  | { event: "session"; session_id: string }
  | { event: "status"; message: string }
  | { event: "route"; intent: string }
  | { event: "vision"; data: VisionResult }
  | { event: "token"; text: string }
  | { event: "citations"; data: Citation[] }
  | { event: "done"; intent: string; used_web: boolean }
  | { event: "error"; message: string };

export const imageUrl = (id: string) => `${API_URL}/api/uploads/${id}`;

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  sessions: () => fetch(`${API_URL}/api/sessions`).then((r) => json<Session[]>(r)),
  session: (id: string) =>
    fetch(`${API_URL}/api/sessions/${id}`).then((r) =>
      json<{ session: Session; messages: Omit<Message, "id">[]; pending: boolean }>(r),
    ),
  deleteSession: (id: string) => fetch(`${API_URL}/api/sessions/${id}`, { method: "DELETE" }).then((r) => json(r)),
  meta: () => fetch(`${API_URL}/api/meta`).then((r) => json<{ conditions: string[] }>(r)),
  upload: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return json<{ image_id: string; url: string }>(await fetch(`${API_URL}/api/uploads`, { method: "POST", body: fd }));
  },
};

/** POST /api/chat and yield parsed Server-Sent Events. */
export async function* streamChat(
  body: { message: string; session_id?: string | null; image_id?: string | null; condition?: string | null },
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const res = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {}
    throw new Error(detail || "Request failed");
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let i: number;
    while ((i = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { event, ...JSON.parse(data) } as StreamEvent;
    }
  }
}
