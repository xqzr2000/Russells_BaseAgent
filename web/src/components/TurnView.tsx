import { useState } from "react";
import type { Attachment } from "../types";
import { turnFiles, type Step, type ToolRun, type Turn } from "../turns";
import { Icon } from "./Icon";
import { FileIcon } from "./FileIcon";
import { JACK_AGENT, JackResponseLabel } from "./JackAvatar";
import { LESSON_AGENT, LessonBody } from "./LessonCards";
import { Markdown } from "./Markdown";

/** Download cards for the files a turn produced (e.g. the EDA notebook). */
function FileList({ files }: { files: Attachment[] }) {
  return (
    <div className="file-list" aria-label="Files">
      {files.map((file) => (
        <a key={file.url} className="file-card" href={file.url ?? undefined} download={file.title ?? true}>
          <FileIcon />
          <span className="file-name">{file.title ?? "file"}</span>
          <span className="file-action">Download</span>
        </a>
      ))}
    </div>
  );
}

function prettyArgs(raw: string): string {
  try {
    return JSON.stringify(JSON.parse(raw || "{}"), null, 2);
  } catch {
    return raw;
  }
}

function argsPreview(raw: string): string {
  try {
    const parsed = JSON.parse(raw || "{}");
    const parts = Object.entries(parsed).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`);
    const text = parts.join(", ");
    return text.length > 90 ? `${text.slice(0, 87)}...` : text;
  } catch {
    return raw.slice(0, 90);
  }
}

function AttachmentView({ item }: { item: Attachment }) {
  if (item.kind === "image") {
    const src = item.url ?? `data:${item.mime};base64,${item.data}`;
    return (
      <figure className="attachment">
        <img src={src} alt={item.title ?? "Chart produced by the tool"} />
        {item.title && <figcaption>{item.title}</figcaption>}
      </figure>
    );
  }
  if (item.kind === "table") {
    return item.mime === "text/html" ? (
      <div className="attachment table-html" dangerouslySetInnerHTML={{ __html: item.data }} />
    ) : (
        <div className="attachment">
          <Markdown text={item.data} />
        </div>
      );
    }
    if (item.kind === "file" && item.url) {
      return (
        <a className="attachment file" href={item.url} download>
          Download {item.title ?? "file"}
        </a>
      );
    }
    return <pre className="attachment code">{item.data}</pre>;
  }

  function ToolRow({ run }: { run: ToolRun }) {
    const [open, setOpen] = useState(false);
    const running = run.result === undefined;
    const status = running ? "running" : run.isError ? "error" : "ok";
    // Downloadable files are listed once under the turn's answer instead.
    const inline = run.attachments.filter((a) => !(a.kind === "file" && a.url));
    return (
      <div className={`tool tool-${status}`}>
        <button className="tool-head" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          <span className="tool-name">{run.name}</span>
          <span className="tool-args">{argsPreview(run.args)}</span>
          <span className="tool-status">
            {running ? "running" : run.isError ? "failed" : formatDuration(run.durationMs ?? 0)}
          </span>
        </button>
        {running && run.progress && (
          <div className="tool-progress" aria-live="polite">
            {run.progress}
          </div>
      )}
      {open && (
        <div className="tool-body">
          <div className="tool-label">Arguments</div>
          <pre className="code">{prettyArgs(run.args)}</pre>
          <div className="tool-label">{run.isError ? "Error returned to the model" : "Result returned to the model"}</div>
          <pre className="code">{running ? "Waiting for the tool..." : run.result}</pre>
        </div>
      )}
      {inline.length > 0 && (
        <div className="attachments">
          {inline.map((a, i) => (
            <AttachmentView key={i} item={a} />
          ))}
        </div>
      )}
    </div>
  );
}

function formatDuration(ms: number): string {
  return ms < 10_000 ? `${ms} ms` : `${(ms / 1000).toFixed(0)} s`;
}

function TraceStep({ step, live }: { step: Step; live: boolean }) {
  const active = live && (!step.done || step.tools.some((t) => t.result === undefined));
  return (
    <li className={`trace-step ${active ? "is-active" : ""} ${step.hasToolCalls ? "has-tools" : ""}`}>
      <span className="trace-node" aria-hidden />
      <div className="trace-content">
        <div className="trace-title">Step {step.index}</div>
        {step.text && <div className="trace-note">{step.text}</div>}
        {!step.text && !step.hasToolCalls && active && <div className="trace-note muted">Thinking...</div>}
        {step.tools.map((run, i) => (
          <ToolRow key={`${run.id}-${i}`} run={run} />
        ))}
      </div>
    </li>
  );
}

// Cached input is the repeated start of the prompt (instructions and tool definitions),
// which OpenAI bills at a discount.
function usageDetail(usage: { cached_tokens: number; reasoning_tokens: number }): string {
  const parts: string[] = [];
  if (usage.cached_tokens > 0) parts.push(`${usage.cached_tokens.toLocaleString()} cached`);
  if (usage.reasoning_tokens > 0) parts.push(`${usage.reasoning_tokens.toLocaleString()} reasoning`);
  return parts.join(", ");
}

const STOP_MESSAGES: Record<string, string> = {
  step_limit: "Stopped at the step limit. Raise Max steps in Settings or ask the agent to continue.",
  cancelled: "Stopped by you.",
  error: "The turn failed.",
};

export function TurnView({ turn, live, agentTitle }: { turn: Turn; live: boolean; agentTitle?: string }) {
  const lastStep = turn.steps[turn.steps.length - 1];
  // Steps that called tools form the trace; a step without tool calls is the answer.
  const traced = turn.steps.filter((s) => s.hasToolCalls || (s !== lastStep && s.text));
  const answerStep = lastStep && !lastStep.hasToolCalls ? lastStep : undefined;
  const answer = turn.ended
    ? turn.stopReason === "final"
      ? turn.finalText ?? ""
      : ""
    : answerStep?.text ?? "";
  const isJack = turn.agent === JACK_AGENT;
  const isLesson = turn.agent === LESSON_AGENT; // cards instead of the trace
  const jackWaiting = isJack && live && !turn.ended && !turn.steps.some((step) => step.text.trim());
  const showThinkingNode = !jackWaiting && live && !turn.ended && (!lastStep || (lastStep.done && lastStep.hasToolCalls));
  const steps = turn.usage ? turn.steps.length : undefined;
  const files = turnFiles(turn);
  const fileList = files.length > 0 ? <FileList files={files} /> : null;

  // The agent went on by itself: no message from the user, and no new speaker to announce.
  const ownMessage = turn.auto || turn.via === turn.agent;

  return (
    <article className={`turn ${ownMessage ? "is-continued" : ""}`}>
      {ownMessage ? null : turn.via ? (
        <div className="handoff-divider" role="note">
          <span>{agentTitle ?? turn.agent} joined</span>
        </div>
      ) : (
        <div className="user-msg">
          <div className="user-bubble">
            {turn.userMessage.includes("```") ? (
              <div className="user-markdown">
                <Markdown text={turn.userMessage} />
              </div>
            ) : (
              turn.userMessage
            )}
            {turn.userFiles.length > 0 && (
              <div className="bubble-files">
                {turn.userFiles.map((path) => (
                  <span key={path} className="bubble-file">
                    <FileIcon />
                    {path.split("/").pop()}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
      <div className="agent-msg">
        {ownMessage ? null : isJack ? (
          <JackResponseLabel waiting={jackWaiting} title={agentTitle ?? "Jack"} />
        ) : (
          <div className="response-label">
            <span className="brand-mark"><Icon name="brand" size={14} /></span>
            <span>{agentTitle ?? turn.agent}</span>
          </div>
        )}
        {isLesson && <LessonBody turn={turn} live={live} answer={answer} download={fileList} />}
        {!isLesson && (traced.length > 0 || showThinkingNode) && (
          <ol className="trace">
            {traced.map((step) => (
              <TraceStep key={step.index} step={step} live={live && !turn.ended} />
            ))}
            {showThinkingNode && (
              <li className="trace-step is-active">
                <span className="trace-node" aria-hidden />
                <div className="trace-content">
                  <div className="trace-note muted">Waiting for the model...</div>
                </div>
              </li>
            )}
          </ol>
        )}
        {turn.notes.map((note, i) => (
          <div key={i} className={`note note-${note.kind}`}>
            {note.text}
            {note.detail && (
              <details>
                <summary>Show working memory</summary>
                <Markdown text={note.detail} />
              </details>
            )}
          </div>
        ))}
        {!isLesson && answer && (
          <div className={`answer ${!turn.ended ? "is-streaming" : ""}`}>
            <Markdown text={answer} />
          </div>
        )}
        {!isLesson && fileList}
        {turn.ended && turn.stopReason !== "final" && (
          <div className={`note note-${turn.stopReason === "error" ? "error" : "warning"}`}>
            {STOP_MESSAGES[turn.stopReason ?? ""] ?? turn.finalText}
            {turn.stopReason === "error" && turn.finalText && <div className="muted">{turn.finalText}</div>}
          </div>
        )}
        {turn.ended && turn.usage && (
          <div className="turn-meta">
            {turn.model === "none" ? (
              "Answered without calling the model"
            ) : (
              <>
                {/* A lesson has its own numbered steps; the model's would only confuse. */}
                {!isLesson && `${steps} ${steps === 1 ? "step" : "steps"}, `}
                {turn.usage.total_tokens > 0 && `${turn.usage.total_tokens.toLocaleString()} tokens`}
                {usageDetail(turn.usage) && ` (${usageDetail(turn.usage)})`}
                {turn.usage.total_tokens > 0 && ", "}
                {turn.model}
              </>
            )}
          </div>
        )}
      </div>
    </article>
  );
}
