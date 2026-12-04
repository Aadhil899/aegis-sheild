// Thin client for the AegisShield server. All numbers shown in the UI come from these calls.
export class ApiError extends Error {
  constructor(message, detail) { super(message); this.detail = detail; }
}

async function parse(res) {
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const d = body?.detail;
    throw new ApiError(typeof d === "string" ? d : d?.message || `Request failed (${res.status})`, typeof d === "object" ? d : null);
  }
  return body;
}

export const api = {
  get: url => fetch(url).then(parse),
  post(url, fields = {}) {
    const fd = new FormData();
    for (const [k, v] of Object.entries(fields)) if (v !== undefined && v !== null) fd.append(k, v);
    return fetch(url, { method: "POST", body: fd }).then(parse);
  },
  /** Poll a job until it finishes; onTick gets {progress, message}. Resolves with the finished job. */
  async wait(job, onTick) {
    for (;;) {
      const j = await api.get(`/api/jobs/${job.id}`);
      onTick?.(j);
      if (j.status === "done") return j;
      if (j.status === "error") throw new ApiError(j.error || "The job failed.");
      await new Promise(r => setTimeout(r, 500));
    }
  },
};
