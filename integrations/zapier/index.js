'use strict';

// Unleak for Zapier: remove personal data from files and text, and check what a file gives
// away, with your own Unleak server. Built on the Zapier Platform CLI (`zapier push`).
//
// Zapier gives an action about 30 seconds. Documents and photos are done well within that;
// a long video or recording may not be, and the action then says so plainly instead of
// timing out (n8n, Make or the API itself have no such limit).

const FormData = require('form-data');
const { version: platformVersion } = require('zapier-platform-core');
const { version } = require('./package.json');

const BUDGET_MS = 25 * 1000; // inside Zapier's limit, with room to hand the file back
const EXT = {
  'application/pdf': 'pdf', 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp', 'image/tiff': 'tif',
  'video/mp4': 'mp4', 'video/quicktime': 'mov', 'video/webm': 'webm', 'video/x-matroska': 'mkv',
};

const server = (bundle) => String(bundle.authData.server || '').trim().replace(/\/+$/, '');

const addToken = (request, z, bundle) => {
  if (bundle.authData && bundle.authData.token) {
    request.headers = { ...(request.headers || {}), Authorization: `Bearer ${bundle.authData.token}` };
  }
  return request;
};

const asJson = (text) => {
  try {
    return JSON.parse(text);
  } catch (e) {
    return {};
  }
};

const why = (status, body) => {
  if (status === 415) return 'Unleak does not read this kind of file';
  if (status === 413) return 'the file is larger than your Unleak server takes';
  if (status === 429) return 'your Unleak server is busy; try again in a minute';
  return typeof body.detail === 'string' ? body.detail : `the Unleak server answered ${status}`;
};

// One request to the server: the status, the headers and the body as a Buffer.
const ask = async (z, options) => {
  const response = await z.request({ raw: true, skipThrowForStatus: true, ...options });
  const body = response.buffer ? await response.buffer() : Buffer.from(await response.arrayBuffer());
  return { status: response.status, headers: response.headers, body };
};

const form = (file, filename, fields) => {
  const f = new FormData();
  Object.entries(fields).forEach(([k, v]) => f.append(k, v));
  f.append('file', file, { filename, contentType: 'application/octet-stream', knownLength: file.length });
  return f;
};

// A file field holds a URL (Zapier's own, or the app's that produced it): fetch it.
const fetchFile = async (z, url) => {
  const got = await ask(z, { url, method: 'GET' });
  if (got.status >= 400) throw new z.errors.Error(`Could not fetch the file (${got.status})`, 'FileFetch', got.status);
  const disposition = got.headers.get('content-disposition') || '';
  const named = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
  let filename = named ? decodeURIComponent(named[1]) : decodeURIComponent(new URL(url).pathname.split('/').pop() || '');
  return { data: got.body, filename: filename || 'file' };
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const redact = async (z, bundle, data, filename) => {
  const fields = { partial_aadhaar: String(Boolean(bundle.inputData.keep_last_four_aadhaar)) };
  const base = server(bundle);
  const started = Date.now();
  if (!bundle.inputData.names) {
    const quick = await ask(z, { url: `${base}/v1/quick`, method: 'POST', body: form(data, filename, fields) });
    if (quick.status === 200) {
      return { data: quick.body, type: (quick.headers.get('content-type') || '').split(';')[0],
        removed: Number(quick.headers.get('x-unleak-edits') || 0), still_found: Number(quick.headers.get('x-unleak-leaks') || 0) };
    }
    const body = asJson(quick.body.toString('utf8'));
    if (!(quick.status === 422 && why(quick.status, body).includes('POST /v1/jobs'))) {
      throw new z.errors.Error(`Not redacted: ${why(quick.status, body)}`, 'Refused', quick.status);
    }
  }
  const created = await ask(z, { url: `${base}/v1/jobs`, method: 'POST',
    body: form(data, filename, { ...fields, names: String(Boolean(bundle.inputData.names)) }) });
  let job = asJson(created.body.toString('utf8'));
  if (created.status !== 202) throw new z.errors.Error(`Not redacted: ${why(created.status, job)}`, 'Refused', created.status);
  while (!['ready', 'failed', 'expired', 'destroyed'].includes(job.state)) {
    if (Date.now() - started > BUDGET_MS) {
      await ask(z, { url: `${base}/v1/jobs/${job.id}`, method: 'DELETE' }); // do not leave it waiting on the server
      throw new z.errors.Error(
        'This file takes Unleak longer than Zapier lets an action run (about 30 seconds), as long videos and ' +
        'recordings can. Use n8n, Make or the Unleak API for it.', 'TooLong', 408);
    }
    await sleep(1000);
    job = asJson((await ask(z, { url: `${base}/v1/jobs/${job.id}`, method: 'GET' })).body.toString('utf8'));
  }
  if (job.state !== 'ready') throw new z.errors.Error(`Not redacted: ${job.error || `the job ${job.state}`}`, 'Failed', 422);
  const got = await ask(z, { url: `${base}${job.download}`, method: 'GET' });
  if (got.status !== 200) throw new z.errors.Error(`Not redacted: ${why(got.status, asJson(got.body.toString('utf8')))}`, 'Failed', got.status);
  return { data: got.body, type: (got.headers.get('content-type') || '').split(';')[0],
    removed: (job.summary && job.summary.edits) || 0, still_found: 0 };
};

const renamed = (name, type) => {
  const dot = name.lastIndexOf('.');
  const stem = dot > 0 ? name.slice(0, dot) : name;
  const ext = EXT[type] || (dot > 0 ? name.slice(dot + 1) : 'bin');
  return `${stem}.redacted.${ext}`;
};

const where = (location) => String((location && location.part) || '').replace(/:/g, ' ').replace(/_/g, ' ');

// ---- actions ---------------------------------------------------------------------------------

const redactFile = {
  key: 'redact_file',
  noun: 'File',
  display: {
    label: 'Redact File',
    description: 'Removes personal data from a document, photo, video or recording, checks the result, and gives back the redacted file.',
  },
  operation: {
    inputFields: [
      { key: 'file', label: 'File', type: 'file', required: true },
      { key: 'filename', label: 'File Name', required: false, helpText: 'Used when the file has no name of its own.' },
      { key: 'keep_last_four_aadhaar', label: 'Keep Last Four Aadhaar Digits', type: 'boolean', default: 'false' },
      { key: 'names', label: 'Also Find Names and Addresses', type: 'boolean', default: 'false', helpText: 'Slower.' },
    ],
    perform: async (z, bundle) => {
      const src = await fetchFile(z, bundle.inputData.file);
      const name = src.filename === 'file' && bundle.inputData.filename ? bundle.inputData.filename : src.filename;
      const done = await redact(z, bundle, src.data, name);
      const filename = renamed(name, done.type);
      const file = await z.stashFile(done.data, done.data.length, filename, done.type || 'application/octet-stream');
      return { file, filename, removed: done.removed, still_found: done.still_found };
    },
    sample: { file: 'https://example.com/lease.redacted.pdf', filename: 'lease.redacted.pdf', removed: 8, still_found: 0 },
    outputFields: [
      { key: 'file', label: 'Redacted File', type: 'file' },
      { key: 'filename', label: 'File Name' },
      { key: 'removed', label: 'Items Removed', type: 'integer' },
      { key: 'still_found', label: 'Leaks Still Found', type: 'integer' },
    ],
  },
};

const checkFile = {
  key: 'check_file',
  noun: 'Check',
  display: {
    label: 'Check File',
    description: 'Finds what a file gives away, visible or hidden (text under black boxes, old revisions, metadata), without changing it.',
  },
  operation: {
    inputFields: [{ key: 'file', label: 'File', type: 'file', required: true }],
    perform: async (z, bundle) => {
      const src = await fetchFile(z, bundle.inputData.file);
      const r = await ask(z, { url: `${server(bundle)}/v1/verify`, method: 'POST', body: form(src.data, src.filename, {}) });
      const report = asJson(r.body.toString('utf8'));
      if (r.status !== 200) throw new z.errors.Error(`Not checked: ${why(r.status, report)}`, 'Refused', r.status);
      const findings = (report.findings || []).filter((f) => f.type !== 'not_checked').map((f) => ({
        type: f.type, severity: f.severity, detail: f.detail, where: where(f.location), preview: f.preview || '',
      }));
      const visible = findings.filter((f) => f.type === 'remaining_pii').length;
      return {
        filename: src.filename,
        clean: report.leaks === 0 && visible === 0,
        hidden_leaks: report.leaks,
        visible_personal_data: visible,
        summary: findings.map((f) => `${f.detail}${f.where ? ` (${f.where})` : ''}`).join('; '),
        findings,
      };
    },
    sample: { filename: 'lease.pdf', clean: false, hidden_leaks: 0, visible_personal_data: 2,
      summary: 'visible pan (page 1); visible email (page 1)', findings: [] },
    outputFields: [
      { key: 'clean', label: 'Clean', type: 'boolean' },
      { key: 'hidden_leaks', label: 'Hidden Leaks', type: 'integer' },
      { key: 'visible_personal_data', label: 'Visible Personal Data', type: 'integer' },
      { key: 'summary', label: 'Summary' },
    ],
  },
};

const redactText = {
  key: 'redact_text',
  noun: 'Text',
  display: { label: 'Redact Text', description: 'Removes personal data from text before it is posted or sent on.' },
  operation: {
    inputFields: [
      { key: 'text', label: 'Text', type: 'text', required: true },
      { key: 'keep_last_four_aadhaar', label: 'Keep Last Four Aadhaar Digits', type: 'boolean', default: 'false' },
    ],
    perform: async (z, bundle) => {
      const text = String(bundle.inputData.text || '');
      if (!text.trim()) return { text, removed: 0 };
      const done = await redact(z, bundle, Buffer.from(text, 'utf8'), 'text.txt');
      return { text: done.data.toString('utf8'), removed: done.removed };
    },
    sample: { text: 'Call me on [redacted].', removed: 1 },
    outputFields: [{ key: 'text', label: 'Redacted Text' }, { key: 'removed', label: 'Items Removed', type: 'integer' }],
  },
};

module.exports = {
  version,
  platformVersion,
  authentication: {
    type: 'custom',
    fields: [
      { key: 'server', label: 'Unleak Server', required: true, type: 'string', helpText: 'For example https://unleak.example.org' },
      { key: 'token', label: 'Access Token', required: false, type: 'password',
        helpText: 'Only if your Unleak server sits behind a gateway that asks for one.' },
    ],
    test: async (z, bundle) => {
      const r = await ask(z, { url: `${server(bundle)}/healthz`, method: 'GET' });
      if (r.status !== 200) throw new z.errors.Error(`The Unleak server answered ${r.status}`, 'AuthTest', r.status);
      return { server: server(bundle) };
    },
    connectionLabel: '{{bundle.authData.server}}',
  },
  beforeRequest: [addToken],
  creates: { [redactFile.key]: redactFile, [checkFile.key]: checkFile, [redactText.key]: redactText },
};
