import type { AskResponse } from "./types";

function isAskResponse(
  value: unknown,
): value is AskResponse {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const data = value as Record<string, unknown>;

  return (
    typeof data.request_id === "string" &&
    typeof data.answerable === "boolean" &&
    Array.isArray(data.claims) &&
    Array.isArray(data.sources) &&
    typeof data.usage === "object" &&
    data.usage !== null &&
    typeof data.latency_ms === "number"
  );
}

export async function askQuestion(
  question: string,
): Promise<AskResponse> {
  const response = await fetch("/api/v1/ask", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ question }),
  });

  const data: unknown = await response
    .json()
    .catch(() => null);

  if (!response.ok) {
    if (
      typeof data === "object" &&
      data !== null &&
      "detail" in data &&
      typeof data.detail === "string"
    ) {
      throw new Error(data.detail);
    }

    throw new Error(
      `Request failed with status ${response.status}`,
    );
  }

  if (!isAskResponse(data)) {
    throw new Error(
      "The backend returned an invalid response.",
    );
  }

  return data;
}

export async function checkReadiness(): Promise<boolean> {
  try {
    const response = await fetch("/health/ready", {
      signal: AbortSignal.timeout(5000),
    });

    if (!response.ok) {
      return false;
    }

    const data = await response.json();

    return data.status === "ready";
  } catch {
    return false;
  }
}