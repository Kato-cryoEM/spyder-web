import { useState } from "react";

import type { ChallengeState } from "./useChallenge";
import { useLang } from "../i18n/LangContext";
import { pick } from "../i18n/pick";
import "./challenge.css";

interface Props {
  state: ChallengeState;
  /** True when the picker modal should be shown. */
  pickerOpen: boolean;
  onClosePicker: () => void;
  /** Called when the user picks a challenge; the parent clears the canvas,
   *  drops the fixture nodes, then kicks off `state.begin()`. */
  onPickChallenge: (challengeId: string) => void;
  /** Hands the parent the "submit" trigger — the parent builds the engine
   *  graph from React Flow state and designates the answer node id. */
  onSubmit: () => void;
  onEnd: () => void;
  /** Currently-selected node id, surfaced so the submit button can tell the
   *  student which node will be judged. */
  selectedNodeId: string | null;
  selectedNodeLabel: string | null;
}


export default function ChallengePanel({
  state, pickerOpen, onClosePicker, onPickChallenge,
  onSubmit, onEnd, selectedNodeId, selectedNodeLabel,
}: Props) {
  const { lang } = useLang();
  const [showHint, setShowHint] = useState(false);

  // Fixture generation can take a few seconds (3D volume projection,
  // noisy averaging). Show a blocking overlay so the user sees something
  // is happening instead of staring at an empty canvas.
  const loading = state.busy && !state.session;

  return (
    <>
      {loading && (
        <div className="challenge-loading-backdrop">
          <div className="challenge-loading-card">
            <div className="challenge-loading-spinner" />
            <div className="challenge-loading-text">
              {lang === "ja" ? "問題を準備中…" : "Preparing the puzzle…"}
            </div>
            <div className="challenge-loading-sub">
              {lang === "ja" ? "フィクスチャを生成中 (スタック + 正解)"
                             : "Building fixtures (stack + ground truth)"}
            </div>
          </div>
        </div>
      )}
      {pickerOpen && (
        <div className="challenge-picker-backdrop" onClick={onClosePicker}>
          <div className="challenge-picker" onClick={(e) => e.stopPropagation()}>
            <div className="challenge-picker-title">
              🎯 {lang === "ja" ? "チャレンジを選択" : "Choose a challenge"}
            </div>
            {!state.loaded && (
              <div style={{ color: "var(--muted)", fontSize: 12 }}>
                {lang === "ja" ? "読み込み中…" : "Loading…"}
              </div>
            )}
            {state.loaded && state.available.length === 0 && (
              <div style={{ color: "var(--muted)", fontSize: 12 }}>
                {lang === "ja" ? "チャレンジが見つかりません。"
                               : "No challenges found. Add JSON files under"}
                <code>&nbsp;backend/challenges/</code>{lang === "ja" ? " または" : " or"}
                <code>&nbsp;~/.spyder/challenges/</code>{lang === "ja" ? " に JSON を配置してください。" : "."}
              </div>
            )}
            {state.available.map((c) => {
              const isCleared = state.cleared.has(c.id);
              const summaryTxt = pick(c.summary, lang);
              const promptTxt = pick(c.prompt, lang);
              return (
                <button key={c.id}
                        className={"challenge-picker-item"
                          + (isCleared ? " is-cleared" : "")}
                        onClick={() => onPickChallenge(c.id)}>
                  <div className="challenge-picker-item-title">
                    {isCleared && (
                      <span className="challenge-cleared-badge">
                        ✅ {lang === "ja" ? "クリア済" : "Cleared"}
                      </span>
                    )}
                    {pick(c.title, lang)}
                  </div>
                  <div className="challenge-picker-item-summary">
                    {summaryTxt || promptTxt.split("\n")[0]}
                  </div>
                </button>
              );
            })}
            <button className="challenge-picker-close" onClick={onClosePicker}>
              {lang === "ja" ? "キャンセル" : "Cancel"}
            </button>
          </div>
        </div>
      )}

      {/* If startChallenge threw before a session materialised, surface
          the error standalone — otherwise the user sees "nothing happens"
          because the challenge-panel block below only renders when a
          session exists. */}
      {state.error && !state.session && (
        <div className="challenge-panel">
          <h2 style={{ color: "#ff6b6b" }}>
            {lang === "ja" ? "チャレンジを開始できませんでした" : "Could not start challenge"}
          </h2>
          <pre style={{
            background: "#0b0c10", color: "#eee", fontSize: 11,
            padding: 12, borderRadius: 4, whiteSpace: "pre-wrap",
          }}>{state.error}</pre>
          <button onClick={onEnd}>{lang === "ja" ? "閉じる" : "Close"}</button>
        </div>
      )}

      {state.session && (
        <div className="challenge-panel">
          <h2>🎯 {pick(state.session.title, lang)}</h2>

          <div className="challenge-prompt">{pick(state.session.prompt, lang)}</div>

          <div className="challenge-fixtures">
            {state.session.fixtures.map((f) => (
              <figure key={f.name}>
                {state.previews[f.name]
                  ? <img src={state.previews[f.name]} alt={f.name} />
                  : <div style={{
                      width: "100%", aspectRatio: "1 / 1",
                      background: "#000", border: "1px solid #2a2a35",
                      borderRadius: 4, display: "grid", placeItems: "center",
                      color: "#555", fontSize: 11,
                    }}>…</div>}
                <figcaption>
                  {f.judge_only && (
                    <span title="Judge-only — cannot be used as a graph input"
                          style={{ marginRight: 4 }}>🔒</span>
                  )}
                  {f.name}
                </figcaption>
              </figure>
            ))}
          </div>

          <div className="challenge-allowed-nodes">
            {lang === "ja" ? "利用可能ノード:" : "Available nodes:"}{" "}
            {state.session.allowed_nodes.map((id) => (
              <code key={id}>{id}</code>
            ))}
          </div>

          <div className="challenge-actions">
            <button
              className="primary"
              disabled={state.busy || !selectedNodeId}
              onClick={onSubmit}
              title={selectedNodeId
                ? (lang === "ja"
                    ? `"${selectedNodeLabel ?? selectedNodeId}" を判定`
                    : `Judge "${selectedNodeLabel ?? selectedNodeId}"`)
                : (lang === "ja"
                    ? "判定するノードを選択してください"
                    : "Select the node whose output should be judged")}
            >
              {state.busy
                ? (lang === "ja" ? "判定中…" : "Judging…")
                : (lang === "ja" ? "送信" : "Submit")}
            </button>
            <button onClick={() => setShowHint((v) => !v)}>
              {showHint
                ? (lang === "ja" ? "ヒント ▴" : "Hint ▴")
                : (lang === "ja" ? "ヒント ▾" : "Hint ▾")}
            </button>
            <button onClick={onEnd}>{lang === "ja" ? "終了" : "End"}</button>
          </div>

          {!selectedNodeId && (
            <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 6 }}>
              {lang === "ja"
                ? "判定するノードを選択してから送信してください。"
                : "Select the node to be judged, then press Submit."}
            </div>
          )}

          {showHint && state.session.hint && (
            <div className="challenge-hint">{pick(state.session.hint, lang)}</div>
          )}

          {state.result && (
            <div className={`challenge-result ${state.result.pass ? "pass" : "fail"}`}>
              {state.result.pass
                ? (lang === "ja" ? "✓ クリア" : "✓ Passed")
                : (lang === "ja" ? "✗ まだです" : "✗ Not yet")}
              {state.result.score != null && (
                <div className="challenge-result-score">
                  {state.result.metric ?? (lang === "ja" ? "スコア" : "score")} = {state.result.score.toFixed(4)}
                  {state.result.threshold != null && (
                    <> &nbsp;({lang === "ja" ? "合格閾値" : "pass threshold"}: {state.result.threshold.toFixed(2)})</>
                  )}
                </div>
              )}
              {state.result.error && (
                <div className="challenge-result-score">
                  {state.result.error}
                </div>
              )}
            </div>
          )}

          {state.error && (
            <div className="challenge-error">{lang === "ja" ? "エラー:" : "Error:"} {state.error}</div>
          )}
        </div>
      )}
    </>
  );
}
