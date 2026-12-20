import {
  afterEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import {
  askQuestion,
  checkReadiness,
} from "./api";

import type { AskResponse } from "./types";

const exampleResponse: AskResponse = {
  request_id: "request-1",
  answerable: true,
  claims: [
    {
      text: "LinuxCNC controls CNC machines.",
      source_ids: ["S1"],
    },
  ],
  sources: [],
  usage: {
    context_tokens: 100,
    input_tokens: 200,
    output_tokens: 30,
  },
  latency_ms: 4500,
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("askQuestion", () => {
  it("sends a POST request", async () => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify(exampleResponse),
        { status: 200 },
      ),
    );

    vi.stubGlobal("fetch", mockFetch);

    const result = await askQuestion(
      "What is LinuxCNC?",
    );

    expect(mockFetch).toHaveBeenCalledWith(
      "/api/v1/ask",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: "What is LinuxCNC?",
        }),
      },
    );

    expect(result.answerable).toBe(true);
    expect(result.request_id).toBe("request-1");
  });

  it("handles backend errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: "Service is busy.",
          }),
          { status: 503 },
        ),
      ),
    );

    await expect(
      askQuestion("LinuxCNC"),
    ).rejects.toThrow("Service is busy.");
  });

  it("rejects malformed responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response("{}", { status: 200 }),
      ),
    );

    await expect(
      askQuestion("LinuxCNC"),
    ).rejects.toThrow(
      "The backend returned an invalid response.",
    );
  });
});

describe("checkReadiness", () => {
  it("recognizes a ready backend", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({ status: "ready" }),
          { status: 200 },
        ),
      ),
    );

    expect(
      await checkReadiness(),
    ).toBe(true);
  });

  it("handles unavailable services", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response("", { status: 503 }),
      ),
    );

    expect(
      await checkReadiness(),
    ).toBe(false);
  });

  it("handles network failures", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(
        new Error("Network error"),
      ),
    );

    expect(
      await checkReadiness(),
    ).toBe(false);
  });
});