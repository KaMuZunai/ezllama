import DOMPurify from "dompurify";
import { marked } from "marked";
import { useEffect, useMemo, useRef, useState } from "react";
import { api, ChatEvent, ChatMessage, ChatPart, ModelState, on } from "./api";

type Turn = {
  role: "user" | "assistant";
  text: string;
  images: string[]; // data URLs (user turns)
  thinking: string;
  thoughtS: number | null;
  meta: string;
  failed: boolean;
};

const IDEAS = [
  "Explain how a graphics card works, like I'm new to PCs",
  "Write a small Python game I can run in a terminal",
  "Plan a weekend trip for two on a small budget",
];

marked.setOptions({ breaks: true, gfm: true });

export function Chat({ model, vision, onGoHome }: { model: ModelState; vision: boolean; onGoHome: () => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [shots, setShots] = useState<string[]>([]);
  const [running, setRunning] = useState<string | null>(null);
  const runRef = useRef<{ id: string; started: number; thoughtEnd: number | null } | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const boxRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(
    () =>
      on<ChatEvent>("chat", (e) => {
        const run = runRef.current;
        if (!run || e.id !== run.id) return;
        setTurns((ts) => {
          const last = ts[ts.length - 1];
          if (!last || last.role !== "assistant") return ts;
          const t = { ...last };
          if (e.kind === "thinking") t.thinking += e.text;
          else if (e.kind === "text") {
            if (run.thoughtEnd == null && t.thinking) run.thoughtEnd = Date.now();
            t.text += e.text;
          } else if (e.kind === "done") {
            t.meta =
              (e.tokensPerS != null ? e.tokensPerS.toFixed(0) + " tokens a second" : "") + (e.stopped ? " (stopped)" : "");
          } else if (e.kind === "error") {
            t.failed = true;
            t.text = t.text || e.message;
          }
          if (t.thinking) t.thoughtS = Math.max(1, Math.round(((run.thoughtEnd ?? Date.now()) - run.started) / 1000));
          return [...ts.slice(0, -1), t];
        });
        if (e.kind === "done" || e.kind === "error") {
          runRef.current = null;
          setRunning(null);
        }
      }),
    [],
  );

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  function send(text: string) {
    const body = text.trim();
    if ((!body && !shots.length) || running) return;
    const user: Turn = { role: "user", text: body, images: shots, thinking: "", thoughtS: null, meta: "", failed: false };
    const reply: Turn = { role: "assistant", text: "", images: [], thinking: "", thoughtS: null, meta: "", failed: false };
    const history = [...turns.filter((t) => !t.failed), user];
    const id = crypto.randomUUID();
    runRef.current = { id, started: Date.now(), thoughtEnd: null };
    setRunning(id);
    setTurns([...turns, user, reply]);
    setDraft("");
    setShots([]);
    if (boxRef.current) boxRef.current.style.height = "auto";
    api.chat(id, history.map(toMessage)).catch((err) => {
      setTurns((ts) => [...ts.slice(0, -1), { ...reply, failed: true, text: String(err) }]);
      runRef.current = null;
      setRunning(null);
    });
  }

  function addFiles(files: FileList | File[]) {
    for (const f of Array.from(files)) {
      if (!f.type.startsWith("image/")) continue;
      const r = new FileReader();
      r.onload = () => setShots((s) => [...s, String(r.result)]);
      r.readAsDataURL(f);
    }
  }

  if (model.status !== "ready") {
    return (
      <div className="gate">
        <h2>{model.status === "starting" ? "The model is loading" : "Load the model to chat"}</h2>
        <p className="muted">
          {model.status === "starting"
            ? "This takes about a minute. The chat opens as soon as it is ready."
            : "The model isn't in memory right now."}
        </p>
        {model.status !== "starting" && (
          <button
            className="btn big"
            onClick={() => {
              api.loadModel();
              onGoHome();
            }}
          >
            Load model
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="chat">
      <div className="thread-view">
        <div className="thread-inner">
          {turns.length === 0 && (
            <div className="empty">
              <h2>Ask it anything</h2>
              <p className="muted">It answers from this PC. Nothing is sent anywhere.</p>
              <div className="ideas">
                {IDEAS.map((i) => (
                  <button key={i} onClick={() => send(i)}>
                    {i}
                  </button>
                ))}
              </div>
            </div>
          )}
          {turns.map((t, i) => (
            <Message key={i} turn={t} live={!!running && i === turns.length - 1} />
          ))}
          <div ref={endRef} />
        </div>
      </div>

      <div className="composer">
        <div className="composer-inner">
          {shots.length > 0 && (
            <div className="shots">
              {shots.map((s, i) => (
                <div className="shot" key={i}>
                  <img src={s} alt="" />
                  <button aria-label="Remove picture" onClick={() => setShots(shots.filter((_, j) => j !== i))}>
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}
          <textarea
            ref={boxRef}
            rows={1}
            placeholder="Write a message"
            value={draft}
            onChange={(e) => {
              setDraft(e.target.value);
              e.target.style.height = "auto";
              e.target.style.height = e.target.scrollHeight + "px";
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(draft);
              }
            }}
            onPaste={(e) => {
              if (vision && e.clipboardData.files.length) addFiles(e.clipboardData.files);
            }}
          />
          <div className="bar">
            {vision && (
              <>
                <button className="icon-btn" onClick={() => fileRef.current?.click()}>
                  Add a picture
                </button>
                <input
                  ref={fileRef} type="file" accept="image/*" multiple hidden
                  onChange={(e) => {
                    if (e.target.files) addFiles(e.target.files);
                    e.target.value = "";
                  }}
                />
              </>
            )}
            {turns.length > 0 && !running && (
              <button className="icon-btn" onClick={() => setTurns([])}>
                New chat
              </button>
            )}
            <span className="spacer" />
            {running ? (
              <button className="btn quiet" onClick={() => api.chatStop(running)}>
                Stop
              </button>
            ) : (
              <button className="btn" disabled={!draft.trim() && !shots.length} onClick={() => send(draft)}>
                Send
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function toMessage(t: Turn): ChatMessage {
  if (t.role === "assistant" || !t.images.length) return { role: t.role, content: t.text };
  const parts: ChatPart[] = t.images.map((url) => ({ type: "image_url", image_url: { url } }));
  if (t.text) parts.push({ type: "text", text: t.text });
  return { role: "user", content: parts };
}

function Message({ turn, live }: { turn: Turn; live: boolean }) {
  const html = useMemo(
    () => (turn.role === "assistant" ? DOMPurify.sanitize(marked.parse(turn.text, { async: false }) as string) : ""),
    [turn.role, turn.text],
  );
  if (turn.role === "user")
    return (
      <div className="msg user">
        {turn.images.map((s, i) => (
          <img key={i} src={s} alt="Attached picture" />
        ))}
        {turn.text}
      </div>
    );
  const thinkingNow = live && !turn.text;
  return (
    <div className={"msg assistant" + (turn.failed ? " fail" : "")}>
      {turn.thinking && (
        <details className="thought">
          <summary>{thinkingNow ? "Thinking" : `Thought for ${turn.thoughtS ?? 1} s`}</summary>
          <div>{turn.thinking}</div>
        </details>
      )}
      {thinkingNow && !turn.thinking && <span className="muted">Reading your message</span>}
      <div dangerouslySetInnerHTML={{ __html: html }} />
      {turn.meta && <div className="meta num">{turn.meta}</div>}
    </div>
  );
}
