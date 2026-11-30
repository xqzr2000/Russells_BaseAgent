import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";
import type { AgentSettings, ServerConfig } from "../types";

const MODEL_LABELS: Record<string, string> = {
  "gpt-6-luna": "GPT-6 Luna",
  "gpt-6.2-sol": "GPT-6.2 Sol",
  "gpt-6.2-astra": "GPT-6.2 Astra",
};

// GPT-6 Luna also takes "none"; GPT-6.2 Sol and Astra reject it. No GPT-6 model takes "minimal".
const EFFORTS: { value: string | null; label: string }[] = [
  { value: null, label: "Default" },
  { value: "none", label: "None" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
];

interface Props {
  open: boolean;
  settings: AgentSettings | null;
  showNotebookCompute: boolean;
  config: ServerConfig | null;
  onSave: (settings: AgentSettings) => Promise<void>;
  onClose: () => void;
}

export function SettingsPanel({ open, settings, showNotebookCompute, config, onSave, onClose }: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState<AgentSettings | null>(settings);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDraft(settings);
    setError(null);
  }, [open, settings]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (open && dialog && !dialog.open) dialog.showModal();
    if (!open && dialog?.open) dialog.close();
  }, [open]);

  const set = <K extends keyof AgentSettings>(key: K, value: AgentSettings[K]) =>
    setDraft((current) => current && { ...current, [key]: value });
  const models = config?.suggested_models ?? [];
  const isGpt62 = draft?.model === "gpt-6.2-sol" || draft?.model === "gpt-6.2-astra";
  const effort = draft?.reasoning_effort;
  // Shown as the server will send it (see reasoning_effort_for in core/llm.py).
  const displayedEffort = effort === "minimal" || (isGpt62 && effort === "none") ? "low" : effort;

  const save = async () => {
    if (!draft) return;
    setSaving(true);
    setError(null);
    try {
      await onSave(draft);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="settings-panel"
      aria-labelledby="settings-heading"
      onCancel={(e) => {
        e.preventDefault();
        if (!saving) onClose();
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget && !saving) onClose();
      }}
    >
      {draft && (
        <div className="settings-content">
          <header className="panel-head">
            <h2 id="settings-heading">Settings</h2>
            <button type="button" className="icon-btn" onClick={onClose} disabled={saving} aria-label="Close settings">
              <Icon name="close" />
            </button>
          </header>

          <p className={`key-status ${config?.openai_key_configured ? "ok" : "missing"}`}>
            {config?.openai_key_configured
              ? `OpenAI key found (${config.base_url_host}).`
              : `New chats use the offline ${config?.fake_model ?? "fake-echo"} model. Add OPENAI_API_KEY as a Codespaces secret to enable GPT-6.`}
          </p>

          <fieldset className="field" disabled={saving || !config?.openai_key_configured}>
            <legend>Model</legend>
            <div className="segmented">
              {models.map((model) => (
                <label key={model}>
                  <input
                    type="radio"
                    name="chat-model"
                    value={model}
                    checked={draft.model === model}
                    onChange={() => set("model", model)}
                  />
                  <span>{MODEL_LABELS[model] ?? model}</span>
                </label>
              ))}
            </div>
            {config?.openai_key_configured && !models.includes(draft.model) && (
              <p className="hint">Current model is <code>{draft.model}</code>.</p>
            )}
          </fieldset>

          {showNotebookCompute && (
            <fieldset className="field">
              <legend>Notebook compute</legend>
              <div className="segmented">
                <label>
                  <input
                    type="radio"
                    name="notebook-runtime"
                    checked={draft.notebook_runtime !== "colab-t4"}
                    onChange={() => set("notebook_runtime", "local")}
                  />
                  <span>Local CPU</span>
                </label>
                <label>
                  <input
                    type="radio"
                    name="notebook-runtime"
                    checked={draft.notebook_runtime === "colab-t4"}
                    onChange={() => set("notebook_runtime", "colab-t4")}
                  />
                  <span>Colab T4</span>
                </label>
              </div>
              <p className="hint">Colab runs use your configured Google account and transfer the notebook's input files to Colab.</p>
            </fieldset>
          )}

          <fieldset className="field">
            <legend>Reasoning effort</legend>
            <div className="segmented">
              {EFFORTS.filter(({ value }) => !isGpt62 || value !== "none").map(({ value, label }) => (
                <label key={label}>
                  <input
                    type="radio"
                    name="reasoning-effort"
                    checked={displayedEffort === value}
                    onChange={() => set("reasoning_effort", value)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
            <p className="hint">Default leaves it to the model. Agents keep reasoning between tool calls.</p>
          </fieldset>

          {!isGpt62 && (
            <section className="field">
              <span className="label">Temperature</span>
              <label className="check">
                <input
                  type="checkbox"
                  checked={draft.temperature === null}
                  onChange={(e) => set("temperature", e.target.checked ? null : 0.7)}
                />
                Use the model's default
              </label>
              {draft.temperature !== null && (
                <div className="row">
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.1}
                    value={draft.temperature}
                    onChange={(e) => set("temperature", Number(e.target.value))}
                    aria-label="Temperature"
                  />
                  <span className="value">{draft.temperature.toFixed(1)}</span>
                </div>
              )}
            </section>
          )}

          <div className="field-grid">
            <section className="field">
              <label htmlFor="max-steps">Max steps per message</label>
              <input
                id="max-steps"
                type="number"
                min={1}
                max={200}
                value={draft.max_steps}
                onChange={(e) => set("max_steps", Math.max(1, Number(e.target.value)))}
              />
            </section>
            <section className="field">
              <label htmlFor="max-out">Max output tokens</label>
              <input
                id="max-out"
                type="number"
                min={256}
                step={256}
                value={draft.max_output_tokens}
                onChange={(e) => set("max_output_tokens", Math.max(256, Number(e.target.value)))}
              />
            </section>
          </div>

          <section className="field">
            <span className="label">Context compaction</span>
            <label className="check">
              <input
                type="checkbox"
                checked={draft.compact_threshold_tokens !== null}
                onChange={(e) => set("compact_threshold_tokens", e.target.checked ? 8000 : null)}
              />
              Summarize old steps when the prompt grows past a limit
            </label>
            {draft.compact_threshold_tokens !== null && (
              <div className="field-grid">
                <div>
                  <label htmlFor="threshold">Token limit</label>
                  <input
                    id="threshold"
                    type="number"
                    min={500}
                    step={500}
                    value={draft.compact_threshold_tokens}
                    onChange={(e) => set("compact_threshold_tokens", Math.max(500, Number(e.target.value)))}
                  />
                </div>
                <div>
                  <label htmlFor="keep">Recent steps kept</label>
                  <input
                    id="keep"
                    type="number"
                    min={1}
                    max={10}
                    value={draft.compaction_keep_recent_steps}
                    onChange={(e) => set("compaction_keep_recent_steps", Math.max(1, Number(e.target.value)))}
                  />
                </div>
              </div>
            )}
          </section>

          {error && <p className="form-error" role="alert">{error}</p>}
          <footer className="panel-foot">
            <p className="hint">Model and agent settings become defaults for new chats. Notebook compute applies to this chat.</p>
            <button className="btn primary" onClick={save} disabled={saving}>
              {saving ? "Saving..." : "Save settings"}
            </button>
          </footer>
        </div>
      )}
    </dialog>
  );
}
