/**
 * Cached JSON loader for static web artifacts.
 * Baseline metadata + draws load on initial view; OAT sweep JSONs lazy-load on demand.
 */

let baselinePromise = null;
let baselineValue = null;
const oatCache = new Map();
const oatInFlight = new Map();

function joinUrl(basePath, filename) {
  const clean = String(basePath || "./data").replace(/\/+$/, "");
  return `${clean}/${filename}`;
}

async function fetchJson(url, fetchImpl) {
  const res = await fetchImpl(url);
  if (!res || !res.ok) {
    const status = res ? res.status : "network error";
    throw new Error(`Failed to load ${url} (${status})`);
  }
  return res.json();
}

export function clearDataCache() {
  baselinePromise = null;
  baselineValue = null;
  oatCache.clear();
  oatInFlight.clear();
}

export async function loadBaselineData(basePath = "./data", fetchImpl = globalThis.fetch) {
  if (baselineValue) return baselineValue;
  if (baselinePromise) return baselinePromise;

  baselinePromise = Promise.all([
    fetchJson(joinUrl(basePath, "constants.json"), fetchImpl),
    fetchJson(joinUrl(basePath, "schools.json"), fetchImpl),
    fetchJson(joinUrl(basePath, "draws_baseline.json"), fetchImpl),
    fetchJson(joinUrl(basePath, "validation.json"), fetchImpl),
  ])
    .then(([constants, schools, baselineDraws, validation]) => {
      baselineValue = { constants, schools, baselineDraws, validation };
      return baselineValue;
    })
    .catch((err) => {
      baselinePromise = null;
      throw err;
    });

  return baselinePromise;
}

export async function loadOatDraws(
  configName,
  constants,
  basePath = "./data",
  fetchImpl = globalThis.fetch,
) {
  if (configName === "baseline") {
    if (baselineValue) return baselineValue.baselineDraws;
    const base = await loadBaselineData(basePath, fetchImpl);
    return base.baselineDraws;
  }

  if (oatCache.has(configName)) return oatCache.get(configName);
  if (oatInFlight.has(configName)) return oatInFlight.get(configName);

  const cfg = (constants.oat_configs || []).find((c) => c.name === configName);
  if (!cfg || !cfg.file) {
    throw new Error(`Unknown OAT config: ${String(configName)}`);
  }

  const req = fetchJson(joinUrl(basePath, cfg.file), fetchImpl)
    .then((draws) => {
      oatCache.set(configName, draws);
      oatInFlight.delete(configName);
      return draws;
    })
    .catch((err) => {
      oatInFlight.delete(configName);
      throw err;
    });

  oatInFlight.set(configName, req);
  return req;
}
