// predict.js: score a job posting in the browser (or in Node, for the parity test).
//
// This file must reproduce src/preprocess.py and the scikit-learn model EXACTLY.
// tests/test_parity.py runs it with Node and compares its probabilities with Python's.
//
// Steps (same as Python):
//   1. replace HTML tags with spaces          <[^>]*>
//   2. take runs of ASCII letters/digits      [A-Za-z0-9]+  and lowercase them
//   3. count single words and word pairs ("bigrams") that are in the vocabulary
//   4. TF-IDF: count × idf, then scale the vector to length 1 (L2 norm)
//   5. score = Σ tfidf × coef + intercept;  probability = 1 / (1 + e^(−score))

const TAG_RE = /<[^>]*>/g;
const TOKEN_RE = /[A-Za-z0-9]+/g;

export function stripHtml(text) {
  return text.replace(TAG_RE, " ");
}

export function tokenize(text) {
  const tokens = stripHtml(text).match(TOKEN_RE) || [];
  return tokens.map((t) => t.toLowerCase());
}

/** Turn the raw model.json object into a ready-to-use model (adds a term → index lookup). */
export function prepareModel(raw) {
  if (raw.format !== 1) throw new Error(`Unsupported model.json format: ${raw.format}`);
  const index = new Map();
  raw.terms.forEach((term, i) => index.set(term, i));
  return { ...raw, index };
}

/** Fetch and prepare model.json (browser). */
export async function loadModel(url = "model.json") {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status})`);
  return prepareModel(await response.json());
}

/** Count the n-grams of `tokens` that are in the vocabulary. Returns Map(index → count). */
function countTerms(model, tokens) {
  const [minN, maxN] = model.preprocessing.ngram_range;
  const counts = new Map();
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) {
      const gram = n === 1 ? tokens[i] : tokens.slice(i, i + n).join(" ");
      const idx = model.index.get(gram);
      if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
    }
  }
  return counts;
}

/**
 * Score one posting.
 * Returns { probability, contributions } where contributions are the terms found,
 * each with how much it pushed the score toward "fake" (+) or "real" (−).
 */
export function predict(model, text) {
  const counts = countTerms(model, tokenize(text));

  const weights = new Map();
  let sumSquares = 0;
  for (const [idx, count] of counts) {
    const w = count * model.idf[idx];
    weights.set(idx, w);
    sumSquares += w * w;
  }
  const norm = Math.sqrt(sumSquares);

  let score = model.intercept;
  const contributions = [];
  for (const [idx, w] of weights) {
    const value = norm > 0 ? w / norm : 0;
    const contribution = value * model.coef[idx];
    score += contribution;
    contributions.push({ term: model.terms[idx], contribution });
  }
  contributions.sort((a, b) => b.contribution - a.contribution);

  return { probability: 1 / (1 + Math.exp(-score)), contributions };
}
