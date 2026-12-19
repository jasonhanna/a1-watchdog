// A1 footage intake: browser -> Worker -> R2 (multipart, 25 MB parts).
// One batch per visit: the contributor drops a folder or many clips, answers a
// couple of questions once, and every file lands under one batch prefix:
//   incoming/<date>/<batch>/meta.json
//   incoming/<date>/<batch>/files/<nnn>-<original name>
// No R2 credentials leave Cloudflare; each request carries an HMAC-signed token.
const PART_SIZE = 25 * 1024 * 1024; // every part but the last is exactly this size
const EXT = { mp4: "video/mp4", mov: "video/quicktime", avi: "video/x-msvideo", mkv: "video/x-matroska", webm: "video/webm" };
const PRINTERS = ["A1", "A1 mini", "other"];
const OUTCOMES = ["some_failed", "all_good", "not_sure"];
const FAILURES = ["spaghetti", "part_came_loose", "nozzle_blob", "layer_shift", "warping", "other"];

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    try {
      const route = `${req.method} ${url.pathname}`;
      if (route === "GET /api/config")
        return json({ sitekey: env.TURNSTILE_SITEKEY, partSize: PART_SIZE, maxBytes: +env.MAX_BYTES, maxFiles: +env.MAX_FILES, maxBatchBytes: +env.MAX_BATCH_BYTES, license: env.LICENSE_ID });
      if (route === "POST /api/batch") return await batch(req, env);
      if (route === "POST /api/start") return await start(req, env);
      if (route === "PUT /api/part") return await part(req, env, url);
      if (route === "POST /api/complete") return await complete(req, env);
      if (route === "POST /api/abort") return await abort(req, env);
      if (route === "POST /api/finish") return await finish(req, env);
      if (url.pathname.startsWith("/api/")) return json({ error: "not found" }, 404);
      return env.ASSETS.fetch(req);
    } catch (e) {
      if (e instanceof HttpError) return json({ error: e.message }, e.status);
      console.error(e);
      return json({ error: "Server error, please try again." }, 500);
    }
  },
};

class HttpError extends Error { constructor(status, msg) { super(msg); this.status = status; } }
const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });
const ip = (req) => req.headers.get("cf-connecting-ip") || "local";
const clean = (s, n) => String(s ?? "").replace(/[\u0000-\u001f<>]/g, "").trim().slice(0, n);
const safeName = (s) => String(s).split(/[\\/]/).pop().replace(/[^\w.\-]+/g, "_").slice(-120);
const extOf = (n) => String(n || "").toLowerCase().split(".").pop();

async function limit(binding, key) {
  if (!binding) return;
  const { success } = await binding.limit({ key });
  if (!success) throw new HttpError(429, "Too many requests, please wait a minute and try again.");
}

const b64u = (bytes) => btoa(String.fromCharCode(...bytes)).replace(/[+/=]/g, (c) => ({ "+": "-", "/": "_", "=": "" }[c]));
async function hmac(env, data) {
  if (!env.SIGNING_SECRET) throw new HttpError(503, "Uploads aren't switched on yet.");
  const k = await crypto.subtle.importKey("raw", new TextEncoder().encode(env.SIGNING_SECRET), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return b64u(new Uint8Array(await crypto.subtle.sign("HMAC", k, new TextEncoder().encode(data))));
}
async function makeToken(env, t) { const body = b64u(new TextEncoder().encode(JSON.stringify(t))); return body + "." + (await hmac(env, body)); }
async function readToken(env, tok, kind) {
  const [body, sig] = String(tok || "").split(".");
  if (!body || !sig || sig !== (await hmac(env, body))) throw new HttpError(403, "Bad upload token, please reload the page.");
  const t = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(body.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0))));
  if (t.k !== kind) throw new HttpError(403, "Bad upload token, please reload the page.");
  if (Date.now() > t.exp) throw new HttpError(403, "This upload session expired, please reload the page and start again.");
  return t;
}

async function verifyTurnstile(env, token, remoteip) {
  if (env.DEV_SKIP_TURNSTILE === "1") return; // local testing only (.dev.vars)
  if (!env.TURNSTILE_SECRET) throw new HttpError(503, "Uploads aren't switched on yet.");
  const r = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
    method: "POST", body: new URLSearchParams({ secret: env.TURNSTILE_SECRET, response: token || "", remoteip }),
  });
  const d = await r.json();
  if (!d.success) throw new HttpError(403, "The human check failed, please reload the page and try again.");
}

// 1. One per visit: Turnstile, answers, and the list of files to come.
async function batch(req, env) {
  await limit(env.BATCH_LIMIT, ip(req));
  const b = await req.json();
  await verifyTurnstile(env, b.turnstile, ip(req));
  const m = b.meta || {};
  if (m.consent !== true) throw new HttpError(400, "Please tick the consent box.");
  if (!PRINTERS.includes(m.printer)) throw new HttpError(400, "Pick which printer the clips are from.");
  if (!OUTCOMES.includes(m.outcome)) throw new HttpError(400, "Say whether any of these prints failed.");

  const files = Array.isArray(b.files) ? b.files : [];
  const maxBytes = +env.MAX_BYTES, maxFiles = +env.MAX_FILES, maxBatch = +env.MAX_BATCH_BYTES;
  if (!files.length) throw new HttpError(400, "No video files found.");
  if (files.length > maxFiles) throw new HttpError(413, `That's ${files.length} files; please send at most ${maxFiles} at a time.`);
  const list = files.map((f, i) => {
    const size = Number(f.size), name = clean(f.name, 200), ext = extOf(name);
    if (!EXT[ext]) throw new HttpError(415, `${name} isn't a video file.`);
    if (!Number.isInteger(size) || size < 10 * 1024) throw new HttpError(400, `${name} is too small to be a video.`);
    if (size > maxBytes) throw new HttpError(413, `${name} is over ${Math.round(maxBytes / 1048576)} MB.`);
    return { n: i + 1, name, path: clean(f.path, 300), size, last_modified: Number(f.lastModified) || null };
  });
  const total = list.reduce((a, f) => a + f.size, 0);
  if (total > maxBatch) throw new HttpError(413, `That's ${(total / 1073741824).toFixed(1)} GB; please send at most ${(maxBatch / 1073741824).toFixed(0)} GB at a time.`);

  const id = crypto.randomUUID();
  const prefix = `incoming/${new Date().toISOString().slice(0, 10)}/${id}`;
  const meta = {
    batch_id: id, received_at: new Date().toISOString(), status: "uploading",
    printer: m.printer, outcome: m.outcome,
    failure_types: (Array.isArray(m.failure_types) ? m.failure_types : []).filter((x) => FAILURES.includes(x)),
    note: clean(m.note, 2000), filament: clean(m.filament, 100),
    credit_name: clean(m.credit_name, 80),
    consent: { agreed: true, license: env.LICENSE_ID, text_version: clean(m.consent_version, 20) },
    uploader_country: req.cf?.country ?? null,
    files: list, total_bytes: total,
  };
  await putJson(env, `${prefix}/meta.json`, meta);
  const token = await makeToken(env, { k: "batch", prefix, sizes: list.map((f) => f.size), names: list.map((f) => f.name), exp: Date.now() + 24 * 3600e3 });
  return json({ batchToken: token, count: list.length, uploadId: id.slice(0, 8) });
}

// 2. Per file: open a multipart upload for file n of the batch.
async function start(req, env) {
  await limit(env.START_LIMIT, ip(req));
  const b = await req.json();
  const bt = await readToken(env, b.batchToken, "batch");
  const n = Number(b.n);
  if (!Number.isInteger(n) || n < 1 || n > bt.sizes.length) throw new HttpError(400, "bad file number");
  const size = bt.sizes[n - 1], name = bt.names[n - 1], ext = extOf(name);
  const key = `${bt.prefix}/files/${String(n).padStart(3, "0")}-${safeName(name)}`;
  const mpu = await env.BUCKET.createMultipartUpload(key, { httpMetadata: { contentType: EXT[ext] }, customMetadata: { original_name: name } });
  const parts = Math.max(1, Math.ceil(size / PART_SIZE));
  const token = await makeToken(env, { k: "file", key, prefix: bt.prefix, uploadId: mpu.uploadId, size, parts, exp: bt.exp });
  return json({ token, partSize: PART_SIZE, parts });
}

async function part(req, env, url) {
  await limit(env.PART_LIMIT, ip(req));
  const t = await readToken(env, req.headers.get("x-upload-token"), "file");
  const n = Number(url.searchParams.get("n"));
  if (!Number.isInteger(n) || n < 1 || n > t.parts) throw new HttpError(400, "bad part number");
  const expected = n < t.parts ? PART_SIZE : t.size - PART_SIZE * (t.parts - 1);
  if (Number(req.headers.get("content-length")) !== expected) throw new HttpError(400, `part ${n} should be ${expected} bytes`);
  const p = await env.BUCKET.resumeMultipartUpload(t.key, t.uploadId).uploadPart(n, req.body); // streamed, not buffered
  return json({ partNumber: p.partNumber, etag: p.etag });
}

function looksLikeVideo(h) {
  const s = (a, b) => String.fromCharCode(...h.slice(a, b));
  return s(4, 8) === "ftyp" || ["moov", "mdat", "wide", "free", "skip"].includes(s(4, 8)) ||
    (s(0, 4) === "RIFF" && s(8, 11) === "AVI") || (h[0] === 0x1a && h[1] === 0x45 && h[2] === 0xdf && h[3] === 0xa3);
}

async function complete(req, env) {
  const b = await req.json();
  const t = await readToken(env, b.token, "file");
  const parts = (b.parts || []).map((p) => ({ partNumber: Number(p.partNumber), etag: String(p.etag) }));
  if (parts.length !== t.parts) throw new HttpError(400, "missing parts");
  const obj = await env.BUCKET.resumeMultipartUpload(t.key, t.uploadId).complete(parts);
  const head = new Uint8Array(await (await env.BUCKET.get(t.key, { range: { offset: 0, length: 16 } })).arrayBuffer());
  if (obj.size !== t.size || !looksLikeVideo(head)) {
    await env.BUCKET.delete(t.key);
    throw new HttpError(415, "This file doesn't look like a video, so it was skipped.");
  }
  return json({ ok: true });
}

async function abort(req, env) {
  const b = await req.json();
  const t = await readToken(env, b.token, "file");
  try { await env.BUCKET.resumeMultipartUpload(t.key, t.uploadId).abort(); } catch {}
  return json({ ok: true });
}

// 3. After the last file: record what actually arrived.
async function finish(req, env) {
  const b = await req.json();
  const bt = await readToken(env, b.batchToken, "batch");
  const got = [];
  let cursor;
  do {
    const l = await env.BUCKET.list({ prefix: `${bt.prefix}/files/`, cursor });
    for (const o of l.objects) got.push({ key: o.key, size: o.size });
    cursor = l.truncated ? l.cursor : undefined;
  } while (cursor);
  const metaObj = await env.BUCKET.get(`${bt.prefix}/meta.json`);
  if (!metaObj) throw new HttpError(404, "batch not found");
  const meta = await metaObj.json();
  meta.status = got.length ? (got.length === meta.files.length ? "complete" : "partial") : "empty";
  meta.finished_at = new Date().toISOString();
  meta.uploaded = got;
  await putJson(env, `${bt.prefix}/meta.json`, meta);
  return json({ ok: true, received: got.length, expected: meta.files.length });
}

const putJson = (env, key, o) => env.BUCKET.put(key, JSON.stringify(o, null, 2), { httpMetadata: { contentType: "application/json" } });
