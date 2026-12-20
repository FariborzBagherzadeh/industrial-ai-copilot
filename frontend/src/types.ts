export interface Claim {
  text: string;
  source_ids: string[];
}

export interface Source {
  source_id: string;
  chunk_id: string;
  document_name: string;
  page_number: number;
  text: string;
}

export interface Usage {
  context_tokens: number;
  input_tokens: number;
  output_tokens: number;
}

export interface AskResponse {
  request_id: string;
  answerable: boolean;
  claims: Claim[];
  sources: Source[];
  usage: Usage;
  latency_ms: number;
}

export interface Turn {
  id: string;
  question: string;
  status: "loading" | "success" | "error";
  response?: AskResponse;
  error?: string;
}

export type HealthStatus =
  | "checking"
  | "ready"
  | "unavailable";