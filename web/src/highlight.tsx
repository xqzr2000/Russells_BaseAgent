// A small highlighter for the code on lesson cards (Python and SQL): enough to make a dozen
// lines easy to read, without a library.
import type { ReactNode } from "react";

const KEYWORDS: Record<string, string> = {
  python:
    "and as assert async await break class continue def del elif else except finally for from global if import in is lambda not or pass raise return try while with yield None True False",
  sql: "select from where group by order having join left right inner outer full cross on as and or not in is null like between case when then else end union all distinct limit offset with over partition desc asc exists cast",
};

const TOKENS: Record<string, RegExp> = {
  python: /(#[^\n]*)|([rbfRBF]{0,2}(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(\b\d[\d_.]*(?:e[-+]?\d+)?\b)|([A-Za-z_]\w*)/g,
  sql: /(--[^\n]*|\/\*[\s\S]*?\*\/)|('(?:''|[^'])*')|(\b\d[\d.]*\b)|([A-Za-z_]\w*)/g,
};

export function highlight(code: string, language: string): ReactNode[] {
  const pattern = TOKENS[language];
  if (!pattern) return [code];
  const keywords = new Set(KEYWORDS[language].split(" "));
  const out: ReactNode[] = [];
  let last = 0;
  for (const match of code.matchAll(pattern)) {
    const [text, comment, string, number, word] = match;
    const at = match.index;
    let kind = comment ? "comment" : string ? "string" : number ? "number" : null;
    if (word) {
      if (keywords.has(language === "sql" ? word.toLowerCase() : word)) kind = "keyword";
      else if (code[at + word.length] === "(") kind = "call";
    }
    if (!kind) continue;
    if (at > last) out.push(code.slice(last, at));
    out.push(<span key={at} className={`hl-${kind}`}>{text}</span>);
    last = at + text.length;
  }
  out.push(code.slice(last));
  return out;
}
