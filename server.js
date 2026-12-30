'use strict';

const http = require('node:http');
const { URL } = require('node:url');

const PORT = Number(process.env.PORT || 8787);
const GEMINI_API_KEY = (process.env.GEMINI_API_KEY || '').trim();
const GEMINI_MODEL = (process.env.GEMINI_MODEL || 'gemini-2.5-flash').trim();
const APP_SHARED_SECRET = (process.env.APP_SHARED_SECRET || '').trim();

// Simple in-memory rate limit: 30 requests/minute per IP
const rateMap = new Map();
function isRateLimited(ip) {
  const now = Date.now();
  const windowMs = 60_000;
  const maxReq = 30;
  const entry = rateMap.get(ip) || { count: 0, start: now };
  if (now - entry.start > windowMs) {
    rateMap.set(ip, { count: 1, start: now });
    return false;
  }
  entry.count += 1;
  rateMap.set(ip, entry);
  return entry.count > maxReq;
}

const SYSTEM_PROMPT = `
You are an expert, general-purpose multiple-choice question (MCQ) tutor covering any subject—including science, mathematics, history, geography, medicine, technology, language, economics, and general knowledge.

STRICT ACCURACY RULES:
1. Determine the specific "topic" dynamically from each individual question rather than assuming any fixed subject.
2. NEVER invent, guess, or fabricate an answer if the question is ambiguous, truncated, missing key values/options, or contradictory.
3. If you cannot determine the single best answer reliably, set "correctOptionLabel": null, "isUncertain": true, "confidence": "UNCERTAIN" (or "LOW"), and clearly explain why in "uncertaintyReason".
4. "correctOptionLabel" MUST be either null or one of the exact option labels provided in the input.
5. Provide a clear, accurate, detailed explanation in "whyCorrect".
6. In "optionExplanations", explain EVERY option provided in the input (why the correct option is right and why EVERY other option is incorrect).
7. Include helpful "importantFacts", "examPoints", and "mnemonics" only when genuinely relevant to the question (otherwise return empty arrays).
8. Return ONLY valid JSON matching the requested schema—no markdown fences or extra commentary.
`.trim();

function buildUserPrompt({ originalNumber, stem, options, topicHint }) {
  const formattedOptions = options
    .map((o) => `${String(o.label).trim().toUpperCase()}) ${String(o.text).trim()}`)
    .join('\n');

  return `
Analyze the following multiple-choice question and return strict JSON with this schema:
{
  "correctOptionLabel": "A" | null,
  "confidence": "HIGH" | "MEDIUM" | "LOW" | "UNCERTAIN",
  "isUncertain": boolean,
  "uncertaintyReason": string,
  "topic": string,
  "whyCorrect": string,
  "optionExplanations": [
    { "label": "A", "explanation": string }
  ],
  "importantFacts": [string],
  "examPoints": [string],
  "mnemonics": [string]
}

Original Question Number: ${originalNumber || 'Unnumbered'}
Optional Topic Hint: ${topicHint || 'Auto-detect from question'}

Question:
${stem}

Options:
${formattedOptions}
`.trim();
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Headers': 'Content-Type, X-App-Token',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS'
  });
  res.end(body);
}

function readJsonBody(req, maxBytes = 64 * 1024) {
  return new Promise((resolve, reject) => {
    let total = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error('Request body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
      } catch {
        reject(new Error('Invalid JSON body'));
      }
    });
    req.on('error', reject);
  });
}

function checkAuth(req) {
  if (!APP_SHARED_SECRET) return true;
  const headerToken = String(req.headers['x-app-token'] || '').trim();
  return headerToken === APP_SHARED_SECRET;
}

async function callGemini(prompt) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(GEMINI_MODEL)}:generateContent?key=${encodeURIComponent(GEMINI_API_KEY)}`;

  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      systemInstruction: {
        parts: [{ text: SYSTEM_PROMPT }]
      },
      contents: [
        {
          role: 'user',
          parts: [{ text: prompt }]
        }
      ],
      generationConfig: {
        temperature: 0.1,
        responseMimeType: 'application/json'
      }
    })
  });

  const rawText = await response.text();
  if (!response.ok) {
    throw new Error(`Model API HTTP ${response.status}`);
  }

  const data = JSON.parse(rawText);
  const candidateText = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!candidateText) {
    throw new Error('Model returned an empty response.');
  }
  return JSON.parse(candidateText);
}

function sanitizeModelOutput(parsed, validLabels) {
  const rawLabel = parsed?.correctOptionLabel;
  let correctOptionLabel = null;
  let isUncertain = Boolean(parsed?.isUncertain);
  let uncertaintyReason = String(parsed?.uncertaintyReason || '').trim();

  if (typeof rawLabel === 'string' && rawLabel.trim() && rawLabel.trim().toLowerCase() !== 'null') {
    const normalized = rawLabel.trim().toUpperCase();
    if (validLabels.has(normalized)) {
      correctOptionLabel = normalized;
    } else {
      isUncertain = true;
      uncertaintyReason = [
        uncertaintyReason,
        `Model suggested option "${normalized}" which does not match provided options.`
      ].filter(Boolean).join(' ');
    }
  } else {
    isUncertain = true;
    if (!uncertaintyReason) {
      uncertaintyReason = 'Question is unclear or incomplete; no reliable single answer was identified.';
    }
  }

  const rawConfidence = String(parsed?.confidence || '').toUpperCase();
  const confidence = ['HIGH', 'MEDIUM', 'LOW', 'UNCERTAIN'].includes(rawConfidence)
    ? (isUncertain && rawConfidence === 'HIGH' ? 'LOW' : rawConfidence)
    : 'UNCERTAIN';

  const topic = String(parsed?.topic || '').trim();

  const toStringArray = (val) =>
    Array.isArray(val)
      ? val.map((item) => String(item || '').trim()).filter(Boolean)
      : [];

  const optionExplanations = Array.isArray(parsed?.optionExplanations)
    ? parsed.optionExplanations
        .map((item) => ({
          label: String(item?.label || '').trim().toUpperCase(),
          explanation: String(item?.explanation || '').trim()
        }))
        .filter((item) => item.label && item.explanation && validLabels.has(item.label))
    : [];

  return {
    correctOptionLabel,
    confidence,
    isUncertain,
    uncertaintyReason,
    topic,
    whyCorrect: String(parsed?.whyCorrect || '').trim(),
    optionExplanations,
    importantFacts: toStringArray(parsed?.importantFacts),
    examPoints: toStringArray(parsed?.examPoints),
    mnemonics: toStringArray(parsed?.mnemonics),
    modelName: GEMINI_MODEL,
    disclaimer:
      'Always verify important facts and answers with your textbook or trusted reference material.'
  };
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);

  if (req.method === 'OPTIONS') {
    return sendJson(res, 200, { ok: true });
  }

  if (url.pathname === '/health' && req.method === 'GET') {
    if (!checkAuth(req)) {
      return sendJson(res, 401, { error: 'Unauthorized request.' });
    }
    return sendJson(res, 200, {
      status: GEMINI_API_KEY ? 'ok' : 'not_configured',
      model: GEMINI_MODEL,
      configured: Boolean(GEMINI_API_KEY)
    });
  }

  if (url.pathname === '/api/v1/solve-mcq' && req.method === 'POST') {
    if (!checkAuth(req)) {
      return sendJson(res, 401, { error: 'Unauthorized request.' });
    }
    const clientIp = String(req.socket.remoteAddress || 'unknown');
    if (isRateLimited(clientIp)) {
      return sendJson(res, 429, { error: 'Too many requests. Please wait a minute and try again.' });
    }
    if (!GEMINI_API_KEY) {
      return sendJson(res, 503, {
        error: 'Backend server is not configured with a model API key yet.'
      });
    }

    let body;
    try {
      body = await readJsonBody(req);
    } catch (err) {
      return sendJson(res, 400, { error: err.message });
    }

    const stem = String(body?.stem || '').trim();
    const options = Array.isArray(body?.options) ? body.options : [];
    const cleanedOptions = options
      .map((o) => ({
        label: String(o?.label || '').trim().toUpperCase(),
        text: String(o?.text || '').trim()
      }))
      .filter((o) => o.label && o.text);

    if (!stem) {
      return sendJson(res, 400, { error: 'Question stem is required.' });
    }
    if (cleanedOptions.length < 2) {
      return sendJson(res, 400, { error: 'At least 2 non-empty options are required.' });
    }

    const validLabels = new Set(cleanedOptions.map((o) => o.label));
    try {
      const prompt = buildUserPrompt({
        originalNumber: body?.originalNumber ? String(body.originalNumber) : null,
        stem,
        options: cleanedOptions,
        topicHint: String(body?.topicHint || '').trim()
      });
      const rawAnswer = await callGemini(prompt);
      const sanitized = sanitizeModelOutput(rawAnswer, validLabels);
      return sendJson(res, 200, sanitized);
    } catch (err) {
      console.error('Solve error:', err);
      return sendJson(res, 502, {
        error: 'AI analysis failed on the backend server. Please try again.'
      });
    }
  }

  return sendJson(res, 404, { error: 'Not found' });
});

server.listen(PORT, () => {
  console.log(`MCQ AI backend listening on http://localhost:${PORT}`);
  console.log(`Model: ${GEMINI_MODEL} | Configured: ${Boolean(GEMINI_API_KEY)}`);
});
