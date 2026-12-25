// A data-analyst lesson: each message is a card with the step and what it teaches, instead of
// the trace of tool calls other agents show. The data comes from
// src/baseagent/agents/analyst/cards.py.
import { Fragment, type ReactNode } from "react";
import { highlight } from "../highlight";
import type { ToolRun, Turn } from "../turns";
import type { LessonCard, ResultBlock } from "../types";
import { Markdown } from "./Markdown";

export const LESSON_AGENT = "analyst_lesson";

function parse<T>(raw: string): Partial<T> {
  try {
    return JSON.parse(raw || "{}");
  } catch {
    return {};
  }
}

function cardOf(run: ToolRun): LessonCard | null {
  const item = run.attachments.find((a) => a.kind === "card");
  const card = item && parse<LessonCard>(item.data);
  return card?.type ? (card as LessonCard) : null;
}

function More({ count, what }: { count: number; what: string }) {
  if (!count) return null;
  return <div className="lesson-more">and {count.toLocaleString()} more {count === 1 ? what : `${what}s`}</div>;
}

const isNumber = (cell: string) => /^-?[\d,]*\.?\d+(?:e[-+]?\d+)?%?$/i.test(cell) || cell === "NaN";

function Block({ block }: { block: ResultBlock }) {
  if (block.type === "image") {
    return <img className="lesson-chart" src={`data:image/png;base64,${block.data}`} alt="Chart from this step" />;
  }
  if (block.type === "text") {
    return (
      <>
        <pre className="lesson-output">{block.text}</pre>
        <More count={block.more} what="line" />
      </>
    );
  }
  const numeric = block.columns.map((_, i) => block.rows.every((row) => isNumber(row[i])));
  return (
    <>
      <div className="lesson-table">
        <table>
          <thead>
            <tr>
              {block.columns.map((name, i) => (
                <th key={i} className={numeric[i] ? "is-number" : undefined}>{name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {block.rows.map((row, r) => (
              <tr key={r}>
                {row.map((cell, i) => (
                  <td key={i} className={numeric[i] ? "is-number" : undefined}>{cell}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <More count={block.more} what="row" />
    </>
  );
}

function Section({ label, children, className = "" }: { label: string; children: ReactNode; className?: string }) {
  return (
    <section className={`lesson-section ${className}`}>
      <div className="lesson-label">{label}</div>
      {children}
    </section>
  );
}

function Code({ text, language }: { text: string; language: string }) {
  return (
    <pre className="lesson-code">
      <code>{highlight(text, language)}</code>
    </pre>
  );
}

/** What a step's call says before (or without) its card. */
function called(run: ToolRun) {
  const { title = "", why = "", code, sql } = parse<{ title: string; why: string; code: string; sql: string }>(run.args);
  return { title, why, code: sql ?? code ?? "", language: sql === undefined ? "python" : "sql" };
}

function StepCard({ run, teaching }: { run: ToolRun; teaching: ReactNode }) {
  const done = cardOf(run);
  // While the code runs there is no card yet, but the call already says what the step is.
  const step = done?.type === "step" ? done : called(run);
  return (
    <div className="lesson-card">
      <header className="lesson-head">
        <span className="lesson-number">{done?.type === "step" ? `Step ${done.number}` : "Next step"}</span>
        <h3>{step.title}</h3>
      </header>
      <p className="lesson-why">{step.why}</p>
      <Section label={step.language === "sql" ? "SQL" : "Code"}>
        <Code text={step.code} language={step.language} />
      </Section>
      <Section label="Result">
        {done?.type === "step" ? (
          done.result.length ? done.result.map((block, i) => <Block key={i} block={block} />) : <p className="muted">Nothing was printed.</p>
        ) : (
          <p className="muted" aria-live="polite">{step.language === "sql" ? "Running the query..." : "Running the code..."}</p>
        )}
      </Section>
      {done && teaching && <Section label="What it teaches" className="lesson-teaching">{teaching}</Section>}
    </div>
  );
}

/** Code that really failed stays on screen: fixing it is part of the work. */
function FailedStep({ run }: { run: ToolRun }) {
  const { title, code, language } = called(run);
  return (
    <details className="lesson-failed">
      <summary>{title ? `“${title}” failed` : "This step failed"}. He looks at the error and fixes it.</summary>
      {code && <Code text={code} language={language} />}
      <pre className="lesson-output">{run.result}</pre>
    </details>
  );
}

function QuestionCard({ card }: { card: Extract<LessonCard, { type: "question" }> }) {
  return (
    <div className="lesson-card">
      <header className="lesson-head">
        <span className="lesson-number">{card.how}</span>
        <h3>{card.label}</h3>
      </header>
      <p className="lesson-question">{card.question}</p>
      {card.guidelines && <p className="lesson-guidelines">{card.guidelines}</p>}
      {card.database && (
        <p className="lesson-guidelines">
          Database: {card.database}{card.knowledge && `. Comes with definitions: ${card.knowledge}`}
        </p>
      )}
    </div>
  );
}

const VERDICTS = { right: "Right", wrong: "Wrong", unchecked: "Can't be checked" };

function VerdictCard({ card }: { card: Extract<LessonCard, { type: "verdict" }> }) {
  return (
    <div className={`lesson-card lesson-verdict is-${card.status}`}>
      <header className="lesson-head">
        <span className="lesson-number">Submitted</span>
        <h3>{VERDICTS[card.status]}</h3>
      </header>
      {card.code ? (
        <>
          <p className="lesson-guidelines">Checked by: {card.how}.</p>
          <Section label="The table he submitted">
            {card.result?.map((block, i) => <Block key={i} block={block} />)}
          </Section>
          <details className="lesson-section lesson-query">
            <summary>Show the final query</summary>
            <Code text={card.code} language={card.language ?? "sql"} />
          </details>
        </>
      ) : (
        <>
          <p className="lesson-answer">{card.answer || "(empty: no items)"}</p>
          <p className="lesson-guidelines">Checked by: {card.how}.</p>
        </>
      )}
    </div>
  );
}

function activity(run: ToolRun): string {
  const args = parse<{ path: string; name: string; table: string; column: string }>(run.args);
  if (run.name === "read_file") return `Read ${args.path?.split("/").pop() ?? "a document"}`;
  if (run.name === "describe_table") return `Looked at the table ${args.table}`;
  if (run.name === "profile_column") return `Looked at the column ${args.table}.${args.column}`;
  if (run.name === "invoke_skill" || run.name === "read_skill_file") return `Used his notes on ${(args.name ?? "this kind of problem").replace(/-/g, " ")}`;
  return run.name.replace(/_/g, " ");
}

/**
 * What the viewer can do now, under the last card: while the lesson runs by itself, the next step is
 * on its way; stopped halfway, "go on" resumes it. Nothing before the first step or after the verdict.
 */
export function LessonStatus({ turns, busy }: { turns: Turn[]; busy: boolean }) {
  const last = turns[turns.length - 1];
  if (!last || last.agent !== LESSON_AGENT || !last.ended) return null;
  const cards = turns.flatMap((turn) => turn.steps.flatMap((step) => step.tools.map(cardOf)));
  const kinds = cards.filter((card) => card !== null).map((card) => card.type);
  if (busy) {
    if (kinds[kinds.length - 1] === "verdict") return null;
    return <p className="lesson-status is-coming" role="status">The next step is coming. To ask something, press Stop.</p>;
  }
  if (kinds[kinds.length - 1] !== "step") return null;
  return <p className="lesson-status" role="status">Ask anything about this step, or say “go on”.</p>;
}

/** The body of one lesson message: what he looked at, the card, and his words. */
export function LessonBody({ turn, live, answer, download }: { turn: Turn; live: boolean; answer: string; download: ReactNode }) {
  const runs = turn.steps.flatMap((step) => step.tools).filter((run) => !run.quiet);
  const steps = runs.filter((run) => run.name === "show_step" && !run.isError);
  const lastStep = steps[steps.length - 1];
  const words = answer && (
    <div className={`answer ${!turn.ended ? "is-streaming" : ""}`}>
      <Markdown text={answer} />
    </div>
  );
  const lookups = runs.filter((run) => !["show_step", "submit_answer", "draw_task", "handoff_back"].includes(run.name));
  const running = runs.some((run) => run.result === undefined);
  return (
    <>
      {lookups.length > 0 && <p className="lesson-lookups">{[...new Set(lookups.map(activity))].join(" · ")}</p>}
      {runs.map((run, i) => {
        if (lookups.includes(run)) return null;
        if (run.isError) return run.name === "show_step" ? <FailedStep key={i} run={run} /> : null;
        if (run.name === "show_step") {
          const waiting = live && !answer ? <p className="muted">Explaining...</p> : null;
          return <StepCard key={i} run={run} teaching={run === lastStep ? words || waiting : null} />;
        }
        const card = cardOf(run);
        if (card?.type === "question") return <QuestionCard key={i} card={card} />;
        if (card?.type === "verdict") {
          return (
            <Fragment key={i}>
              <VerdictCard card={card} />
              {/* Written again when the message ends, with his closing words: offered then. */}
              {turn.ended && download && <div className="lesson-download">{download}</div>}
            </Fragment>
          );
        }
        return null;
      })}
      {live && !turn.ended && !answer && !running && !lastStep && <p className="muted" aria-live="polite">Thinking...</p>}
      {!lastStep && words}
    </>
  );
}
