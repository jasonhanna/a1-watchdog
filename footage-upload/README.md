# A1 footage upload page

Public page where A1 / A1 mini owners drop their SD card's `ipcam` or `timelapse` folder (or any clips).
Browser -> Cloudflare Worker -> R2 bucket `a1-footage`, via R2 multipart upload in 25 MB parts.
Contributors answer only: printer (A1 / A1 mini / other), "did any of these prints fail?" (some_failed / all_good / not_sure), CC0 consent.
Optional: note on which prints failed and when, failure types, filament, credit name.

Stored layout (one batch per upload session):
- `incoming/<date>/<batch>/meta.json` (answers, consent, list of files with original names/paths/sizes/lastModified, status, uploaded list)
- `incoming/<date>/<batch>/files/<nnn>-<original name>` (original file names kept: they carry the recording timestamps)

Protection: Turnstile once per batch, per-IP rate limits, 500 MB per file, 300 files and 10 GB per batch,
video extension + magic-byte check (non-videos deleted), HMAC-signed tokens (24 h).
Abandoned uploads: R2 aborts incomplete multipart uploads after 7 days by default.
Uploads are refused until TURNSTILE_SECRET and SIGNING_SECRET are set.

Deploy: `npm i`, `npx wrangler login`, `npx wrangler r2 bucket create a1-footage`, `npx wrangler deploy`,
`npx wrangler secret put SIGNING_SECRET` (random), `npx wrangler secret put TURNSTILE_SECRET`, set TURNSTILE_SITEKEY in wrangler.toml, redeploy.
License: LICENSE_ID in wrangler.toml (CC0-1.0 chosen by Jason; CC-BY-4.0 also supported); the consent text follows it.
Local test: `.dev.vars` with DEV_SKIP_TURNSTILE=1 and SIGNING_SECRET=x, then `npx wrangler dev`.
