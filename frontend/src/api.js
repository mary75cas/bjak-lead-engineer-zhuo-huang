// Backend requests and error handling. All failures become an ApiError with a message
// that is safe to show to the user; nothing else in the UI needs try/catch logic.

const BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, ""); // "" = same origin (Vite proxy)
const TIMEOUT_MS = 30000;

export class ApiError extends Error {
  constructor(message, { status = null, kind = "error" } = {}) {
    super(message);
    this.status = status;
    this.kind = kind; // "network" | "timeout" | "http" | "error"
  }
}

async function request(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let res;
  try {
    res = await fetch(`${BASE_URL}${path}`, { ...options, signal: controller.signal });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new ApiError("The assistant took too long to respond. Please try again.", { kind: "timeout" });
    }
    throw new ApiError("Can't reach the assistant's server. Is the back end running on port 8000?", { kind: "network" });
  } finally {
    clearTimeout(timer);
  }

  let body = null;
  try {
    body = await res.json();
  } catch {
    /* non-JSON body */
  }
  if (!res.ok) {
    const detail = body && (typeof body.detail === "string" ? body.detail : body.detail?.[0]?.msg);
    const message =
      res.status === 422
        ? `That question couldn't be processed: ${detail || "check its length (1-500 characters)."}`
        : detail || `The server returned an error (HTTP ${res.status}).`;
    throw new ApiError(message, { status: res.status, kind: "http" });
  }
  return body;
}

export function askQuestion(question) {
  return request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

export function getHealth() {
  return request("/health");
}

export function getSuggestions() {
  return request("/api/suggestions");
}
