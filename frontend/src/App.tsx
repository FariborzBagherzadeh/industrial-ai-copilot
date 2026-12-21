import {
  useEffect,
  useRef,
  useState,
} from "react";

import type { FormEvent } from "react";

import {
  askQuestion,
  checkReadiness,
} from "./api";

import type {
  HealthStatus,
  Turn,
} from "./types";

import "./App.css";

const EXAMPLE_QUESTIONS = [
  "What is LinuxCNC?",
  "Can I try LinuxCNC without installing it?",
  "Welche Hardwareanforderungen hat LinuxCNC?",
  "Warum ist Echtzeitfähigkeit wichtig?",
];

function App() {
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);

  const [health, setHealth] =
    useState<HealthStatus>("checking");

  const [busy, setBusy] = useState(false);

  const [selectedTurnId, setSelectedTurnId] =
    useState<string | null>(null);

  const [activeSourceId, setActiveSourceId] =
    useState<string | null>(null);

  const inFlight = useRef(false);

  const scrollContainer =
    useRef<HTMLDivElement>(null);

  const selectedTurn = turns.find(
    (turn) => turn.id === selectedTurnId,
  );

  const selectedResponse =
    selectedTurn?.response;

  useEffect(() => {
    let active = true;

    async function updateHealth() {
      const ready = await checkReadiness();

      if (active) {
        setHealth(
          ready ? "ready" : "unavailable",
        );
      }
    }

    void updateHealth();

    const interval = window.setInterval(
      updateHealth,
      15000,
    );

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    const container = scrollContainer.current;

    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  }, [turns]);

  async function submitQuestion(text: string) {
    const normalized = text.trim();

    if (
      !normalized ||
      normalized.length > 2000 ||
      inFlight.current
    ) {
      return;
    }

    const id = crypto.randomUUID();

    inFlight.current = true;
    setBusy(true);
    setQuestion("");

    setSelectedTurnId(id);
    setActiveSourceId(null);

    setTurns((previous) => [
      ...previous,
      {
        id,
        question: normalized,
        status: "loading",
      },
    ]);

    try {
      const response = await askQuestion(
        normalized,
      );

      setTurns((previous) =>
        previous.map((turn) =>
          turn.id === id
            ? {
                ...turn,
                status: "success",
                response,
              }
            : turn,
        ),
      );
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : "An unexpected error occurred.";

      setTurns((previous) =>
        previous.map((turn) =>
          turn.id === id
            ? {
                ...turn,
                status: "error",
                error: message,
              }
            : turn,
        ),
      );
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }

  function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();

    void submitQuestion(question);
  }

  function openSource(
    turnId: string,
    sourceId: string,
  ) {
    setSelectedTurnId(turnId);
    setActiveSourceId(sourceId);
  }

  function clearSession() {
    if (inFlight.current) {
      return;
    }

    setTurns([]);
    setQuestion("");
    setSelectedTurnId(null);
    setActiveSourceId(null);
  }

  const healthLabels: Record<
    HealthStatus,
    string
  > = {
    checking: "Checking API",
    ready: "API ready",
    unavailable: "API unavailable",
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-mark">
              IC
            </div>

            <div>
              <h1>Industrial AI Copilot</h1>
              <p>
                Technical documentation assistant
              </p>
            </div>
          </div>

          <div className="header-actions">
            <div
              className="health-status"
              role="status"
            >
              <span
                className={`status-dot ${health}`}
              />

              {healthLabels[health]}
            </div>

            <button
              className="secondary-button"
              onClick={clearSession}
              disabled={busy || turns.length === 0}
            >
              New session
            </button>
          </div>
        </div>
      </header>

      <main className="workspace">
        <section className="chat-panel">
          <div className="panel-heading">
            <div>
              <h2>Documentation assistant</h2>

              <p>
                Ask a question in English or German.
              </p>
            </div>

            <span className="language-label">
              EN / DE
            </span>
          </div>

          <div
            className="conversation"
            ref={scrollContainer}
            aria-live="polite"
            aria-busy={busy}
          >
            {turns.length === 0 && (
              <div className="empty-state">
                <h2>
                  Find answers in your manuals.
                </h2>

                <p>
                  Ask about LinuxCNC and inspect
                  the documentation behind each
                  response.
                </p>

                <div className="examples">
                  {EXAMPLE_QUESTIONS.map(
                    (example) => (
                      <button
                        key={example}
                        className="example-button"
                        onClick={() =>
                          void submitQuestion(
                            example,
                          )
                        }
                      >
                        {example}
                        <span aria-hidden="true">
                          ↗
                        </span>
                      </button>
                    ),
                  )}
                </div>
              </div>
            )}

            {turns.map((turn) => (
              <article
                key={turn.id}
                className="conversation-turn"
              >
                <div className="user-message">
                  {turn.question}
                </div>

                <div className="assistant-message">
                  <div className="assistant-label">
                    <span className="assistant-avatar">
                      IC
                    </span>
                    Copilot
                  </div>

                  {turn.status === "loading" && (
                    <div className="loading-state">
                      <span className="spinner" />
                      Retrieving and analyzing
                      documentation...
                    </div>
                  )}

                  {turn.status === "error" && (
                    <div
                      className="error-state"
                      role="alert"
                    >
                      <strong>
                        Unable to process the
                        request.
                      </strong>

                      <p>{turn.error}</p>

                      <button
                        className="secondary-button"
                        disabled={busy}
                        onClick={() =>
                          void submitQuestion(
                            turn.question,
                          )
                        }
                      >
                        Retry
                      </button>
                    </div>
                  )}

                  {turn.response && (
                    <>
                      {turn.response.answerable ? (
                        <div className="claims">
                          {turn.response.claims.map(
                            (claim, index) => (
                              <p key={index}>
                                {claim.text}{" "}

                                {claim.source_ids.map(
                                  (sourceId) => (
                                    <button
                                      key={sourceId}
                                      className="citation"
                                      onClick={() =>
                                        openSource(
                                          turn.id,
                                          sourceId,
                                        )
                                      }
                                      aria-label={`View source ${sourceId}`}
                                    >
                                      {sourceId}
                                    </button>
                                  ),
                                )}
                              </p>
                            ),
                          )}
                        </div>
                      ) : (
                        <div className="abstention">
                          <strong>
                            Insufficient evidence
                          </strong>

                          <p>
                            The retrieved
                            documentation does not
                            contain enough
                            information to answer
                            this question.
                          </p>
                        </div>
                      )}

                      <div className="response-meta">
                        <span>
                          {(
                            turn.response.latency_ms /
                            1000
                          ).toFixed(2)}{" "}
                          s
                        </span>

                        <span>
                          {turn.response.usage
                            .input_tokens +
                            turn.response.usage
                              .output_tokens}{" "}
                          API tokens
                        </span>

                        <button
                          className="text-button"
                          onClick={() => {
                            setSelectedTurnId(
                              turn.id,
                            );
                            setActiveSourceId(null);
                          }}
                        >
                          {turn.response.sources
                            .length}{" "}
                          cited sources
                        </button>
                      </div>
                    </>
                  )}
                </div>
              </article>
            ))}
          </div>

          <form
            className="composer"
            onSubmit={handleSubmit}
          >
            <label
              htmlFor="question"
              className="sr-only"
            >
              Your technical question
            </label>

            <div className="composer-input">
              <textarea
                id="question"
                rows={3}
                maxLength={2000}
                value={question}
                placeholder="Ask a technical question..."
                onChange={(event) =>
                  setQuestion(event.target.value)
                }
              />

              <button
                className="send-button"
                type="submit"
                disabled={
                  busy ||
                  question.trim().length === 0
                }
              >
                {busy ? "Processing..." : "Ask"}
              </button>
            </div>

            <div className="composer-footer">
              <span>
                Questions are processed
                independently.
              </span>

              <span>
                {question.length}/2000
              </span>
            </div>
          </form>
        </section>

        <aside className="evidence-panel">
          <div className="panel-heading">
            <div>
              <h2>Source evidence</h2>
              <p>Inspect cited documentation.</p>
            </div>
          </div>

          <div className="evidence-content">
            {!selectedResponse && (
              <p className="muted">
                Sources will appear here after
                the assistant answers a question.
              </p>
            )}

            {selectedResponse && (
              <>
                <div className="selected-question">
                  {selectedTurn?.question}
                </div>

                {selectedResponse.sources.length ===
                  0 && (
                  <p className="muted">
                    No sources were cited in this
                    response.
                  </p>
                )}

                {selectedResponse.sources.map(
                  (source) => {
                    const expanded =
                      activeSourceId ===
                      source.source_id;

                    return (
                      <div
                        key={source.source_id}
                        className={`source-card ${
                          expanded ? "expanded" : ""
                        }`}
                      >
                        <button
                          className="source-header"
                          aria-expanded={expanded}
                          onClick={() =>
                            setActiveSourceId(
                              expanded
                                ? null
                                : source.source_id,
                            )
                          }
                        >
                          <span className="source-id">
                            {source.source_id}
                          </span>

                          <span className="source-info">
                            <strong>
                              {source.document_name}
                            </strong>

                            <small>
                              PDF page{" "}
                              {source.page_number}
                            </small>
                          </span>

                          <span aria-hidden="true">
                            {expanded ? "−" : "+"}
                          </span>
                        </button>

                        {expanded && (
                          <div className="source-excerpt">
                            {source.text}

                            <div className="chunk-id">
                              Chunk: {source.chunk_id}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  },
                )}

                <div className="request-details">
                  <h3>Response details</h3>

                  <dl>
                    <dt>Latency</dt>
                    <dd>
                      {(
                        selectedResponse.latency_ms /
                        1000
                      ).toFixed(2)}{" "}
                      s
                    </dd>

                    <dt>Context tokens (est.)</dt>
                    <dd>
                      {
                        selectedResponse.usage
                          .context_tokens
                      }
                    </dd>

                    <dt>Input tokens</dt>
                    <dd>
                      {
                        selectedResponse.usage
                          .input_tokens
                      }
                    </dd>

                    <dt>Output tokens</dt>
                    <dd>
                      {
                        selectedResponse.usage
                          .output_tokens
                      }
                    </dd>
                  </dl>

                  <small className="request-id">
                    Request:{" "}
                    {selectedResponse.request_id}
                  </small>
                </div>
              </>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;