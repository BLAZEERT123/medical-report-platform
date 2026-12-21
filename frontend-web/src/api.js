// All calls to the FastAPI backend go through this one helper.
export const BACKEND_URL = 'http://127.0.0.1:8000';

// Fetches `path` from the backend and returns the parsed JSON.
// On an HTTP error it throws an Error whose message is the backend's `detail`
// (FastAPI's error field), plus `status` and the raw `detail` for special cases
// such as the 409 "already uploaded" response.
export async function api(path, options = {}) {
  const res = await fetch(`${BACKEND_URL}${path}`, options);
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    let message = `Request failed (HTTP ${res.status})`;
    if (typeof detail === 'string') message = detail;
    else if (detail?.message) message = detail.message;
    else if (Array.isArray(detail) && detail[0]?.msg) message = detail[0].msg; // 422 validation error
    const error = new Error(message);
    error.status = res.status;
    error.detail = detail;
    throw error;
  }
  return body;
}

// POST a JSON body.
export function postJson(path, data) {
  return api(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}
