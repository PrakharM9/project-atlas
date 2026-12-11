/**
 * PROJECT ATLAS — Engineering Black Box (Level 2)
 *
 * Persistent shift-handover store. The single source of truth is
 * `candidate/black-box/handover.json` (committed to Git, survives restarts).
 * This module reads/writes it and renders a concise handover for a fresh
 * teammate or AI chat.
 *
 * CLI (run from the repo root):
 *   node candidate/black-box/store.js summary            # print the handover (Markdown)
 *   node candidate/black-box/store.js export             # regenerate candidate/black-box/handover.md
 *   node candidate/black-box/store.js query <text>       # search entries (id/topic/status/text/sources)
 *   node candidate/black-box/store.js list [status]      # list entry ids + statements
 *   node candidate/black-box/store.js add '<json>'       # append an entry, e.g.
 *       '{"category":"limit","status":"verified","topic":"x","statement":"...","sources":["packages/..."]}'
 */

// This module is imported both by Node (CLI, validator) and by the browser dashboard
// (apps/dashboard/src/main.js). It must therefore have NO top-level Node imports:
// Node built-ins are loaded lazily only when running under Node. In the browser the
// store is read-only and handover.json is fetched over HTTP from the dev server.
const IS_NODE = typeof process !== 'undefined' && Boolean(process.versions?.node);
const STORE_URL = new URL('./handover.json', import.meta.url);
const MARKDOWN_URL = new URL('./handover.md', import.meta.url);

let nodeModsPromise = null;
function nodeMods() {
  if (!nodeModsPromise) {
    nodeModsPromise = Promise.all([import('node:fs/promises'), import('node:url'), import('node:path')]).then(
      ([fs, url, path]) => ({ fs: fs.default ?? fs, url, path: path.default ?? path })
    );
  }
  return nodeModsPromise;
}

export const VALID_STATUSES = Object.freeze([
  'verified',
  'outdated',
  'false',
  'misdiagnosis',
  'partially-verified',
  'resolved',
  'open',
]);
const DEBUNKED = new Set(['outdated', 'false', 'misdiagnosis']);

export const BLACK_BOX_STATUS = {
  implemented: true,
  message: 'Black Box handover active (candidate/black-box/handover.json).',
};

async function load() {
  let raw;
  if (IS_NODE) {
    const { fs, url } = await nodeMods();
    raw = await fs.readFile(url.fileURLToPath(STORE_URL), 'utf8');
  } else {
    const res = await fetch(STORE_URL, { cache: 'no-store' });
    if (!res.ok) throw new Error(`Could not load handover.json (HTTP ${res.status}).`);
    raw = await res.text();
  }
  const data = JSON.parse(raw);
  if (!Array.isArray(data.entries)) throw new Error('handover.json is missing an "entries" array.');
  return data;
}

async function persist(data) {
  if (!IS_NODE) throw new Error('The Black Box is read-only in the browser; use the CLI to add entries.');
  const { fs, url } = await nodeMods();
  const target = url.fileURLToPath(STORE_URL);
  // Write to a temp file then rename, so a crash never leaves a half-written store.
  const tmp = `${target}.tmp`;
  await fs.writeFile(tmp, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
  await fs.rename(tmp, target);
}

function nextId(entries) {
  const max = entries.reduce((m, e) => Math.max(m, Number(String(e.id).replace(/\D/g, '')) || 0), 0);
  return `BB-${String(max + 1).padStart(2, '0')}`;
}

/**
 * Save a contextual engineering record (persisted to handover.json).
 * Required: category, status (one of VALID_STATUSES), topic, statement, sources (non-empty array).
 * @param {object} entry
 */
export async function saveEntry(entry) {
  const errors = [];
  if (!entry || typeof entry !== 'object') errors.push('entry must be an object');
  else {
    for (const k of ['category', 'status', 'topic', 'statement']) {
      if (typeof entry[k] !== 'string' || !entry[k].trim()) errors.push(`"${k}" must be a non-empty string`);
    }
    if (entry.status && !VALID_STATUSES.includes(entry.status)) {
      errors.push(`"status" must be one of: ${VALID_STATUSES.join(', ')}`);
    }
    if (!Array.isArray(entry.sources) || entry.sources.length === 0) {
      errors.push('"sources" must cite at least one shift record or source file');
    }
  }
  if (errors.length) return { ok: false, code: 'INVALID_ENTRY', errors };
  if (!IS_NODE) {
    return { ok: false, code: 'READ_ONLY_IN_BROWSER', message: 'Add entries with: node candidate/black-box/store.js add <json>' };
  }

  const data = await load();
  const saved = {
    id: entry.id && !data.entries.some((e) => e.id === entry.id) ? entry.id : nextId(data.entries),
    category: entry.category,
    status: entry.status,
    topic: entry.topic,
    statement: entry.statement,
    ...(entry.truth ? { truth: entry.truth } : {}),
    ...(entry.evidence ? { evidence: entry.evidence } : {}),
    sources: entry.sources,
  };
  data.entries.push(saved);
  data.lastUpdated = new Date().toISOString().slice(0, 10);
  await persist(data);
  return { ok: true, entry: saved };
}

/** List stored entries, optionally filtered by status. */
export async function listEntries(filter = {}) {
  const data = await load();
  const entries = filter.status ? data.entries.filter((e) => e.status === filter.status) : data.entries;
  return { ok: true, count: entries.length, entries };
}

/**
 * Query entries by free text (matched against id, topic, status, category, statement,
 * truth, evidence and sources) and/or exact status / category.
 * @param {{ text?: string, status?: string, category?: string }} query
 */
export async function queryEntries(query = {}) {
  const data = await load();
  const terms = String(query.text || '')
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  const entries = data.entries.filter((e) => {
    if (query.status && e.status !== query.status) return false;
    if (query.category && e.category !== query.category) return false;
    if (!terms.length) return true;
    const hay = [e.id, e.topic, e.status, e.category, e.statement, e.truth, e.evidence, ...(e.sources || [])]
      .join(' ')
      .toLowerCase();
    return terms.every((t) => hay.includes(t));
  });
  return { ok: true, count: entries.length, entries };
}

function line(e) {
  const body = e.truth ? `${e.statement} **Reality:** ${e.truth}` : e.statement;
  return `- **${e.id}** [${e.status}] _${e.topic}_ — ${body}\n  - Sources: ${e.sources.join('; ')}`;
}

/** Generate the shift handover for a fresh engineer / AI session. */
export async function exportHandover() {
  const data = await load();
  const by = (pred) => data.entries.filter(pred);
  const verified = by((e) => e.status === 'verified' && !['next-action', 'workcell-change', 'status'].includes(e.category));
  const debunked = by((e) => DEBUNKED.has(e.status) || e.status === 'partially-verified');
  const changes = by((e) => e.category === 'workcell-change' || e.category === 'status' || e.status === 'resolved');
  const next = by((e) => e.category === 'next-action' || e.status === 'open');
  const codeFiles = [
    ...new Set(
      data.entries.flatMap((e) => e.sources.map((s) => s.split(' ')[0])).filter((s) => /^(packages|candidate)\//.test(s))
    ),
  ].sort();

  const summary = [
    `# ATLAS-6R Shift Handover (Black Box)`,
    ``,
    `System: ${data.system} — last updated ${data.lastUpdated} by ${data.maintainer}.`,
    `Source of truth: candidate/black-box/handover.json (${data.entries.length} entries). Statuses: ${VALID_STATUSES.join(', ')}.`,
    ``,
    `## 1. Verified facts & physical limits`,
    ...verified.map(line),
    ``,
    `## 2. Outdated / false / misdiagnosed claims — do NOT repeat`,
    ...debunked.map(line),
    ``,
    `## 3. What changed in the workcell & current controller state`,
    ...changes.map(line),
    ``,
    `## 4. Code files that matter`,
    ...codeFiles.map((f) => `- ${f}`),
    ``,
    `## 5. Next actions for the incoming engineer`,
    ...next.map(line),
    ``,
  ].join('\n');

  return {
    ok: true,
    generatedFrom: 'candidate/black-box/handover.json',
    counts: {
      total: data.entries.length,
      verified: verified.length,
      outdatedOrFalse: debunked.length,
      changes: changes.length,
      nextActions: next.length,
    },
    verified,
    outdatedOrFalse: debunked,
    changes,
    nextActions: next,
    codeFiles,
    summary,
  };
}

async function cli(argv) {
  const [cmd = 'summary', ...rest] = argv;
  if (cmd === 'summary') {
    console.log((await exportHandover()).summary);
  } else if (cmd === 'export') {
    const { fs, url, path } = await nodeMods();
    const h = await exportHandover();
    const mdPath = url.fileURLToPath(MARKDOWN_URL);
    await fs.writeFile(mdPath, `<!-- Generated by: node candidate/black-box/store.js export — edit handover.json, not this file. -->\n${h.summary}`, 'utf8');
    console.log(`Wrote ${path.relative(process.cwd(), mdPath)} (${h.counts.total} entries).`);
  } else if (cmd === 'query') {
    const res = await queryEntries({ text: rest.join(' ') });
    console.log(res.entries.length ? res.entries.map(line).join('\n') : 'No matching entries.');
  } else if (cmd === 'list') {
    const res = await listEntries(rest[0] ? { status: rest[0] } : {});
    for (const e of res.entries) console.log(`${e.id} [${e.status}] ${e.topic}: ${e.statement.slice(0, 100)}`);
  } else if (cmd === 'add') {
    let entry;
    try {
      entry = JSON.parse(rest.join(' '));
    } catch (err) {
      console.error(`Invalid JSON: ${err.message}`);
      process.exitCode = 1;
      return;
    }
    const res = await saveEntry(entry);
    console.log(JSON.stringify(res, null, 2));
    if (!res.ok) process.exitCode = 1;
  } else {
    console.error('Usage: node candidate/black-box/store.js [summary|export|query <text>|list [status]|add <json>]');
    process.exitCode = 1;
  }
}

// Run the CLI only when this file is executed directly with Node (not when imported).
if (IS_NODE && process.argv[1]) {
  nodeMods()
    .then(({ url, path }) => {
      if (import.meta.url === url.pathToFileURL(path.resolve(process.argv[1])).href) {
        return cli(process.argv.slice(2));
      }
      return null;
    })
    .catch((err) => {
      console.error(err.message);
      process.exitCode = 1;
    });
}
