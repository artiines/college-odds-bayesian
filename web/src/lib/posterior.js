/**
 * Exact browser JS mirror of src/college_odds/inference/evaluator.py.
 * Shared statistical constants come strictly from web/public/data/constants.json.
 */

const VALID_ROUNDS = new Set(["RD", "EA_or_REA", "ED"]);
const QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95];

const ED_CAVEAT =
  "Observational CDS difference only: reflects applicant pool composition, recruited/hooked applicants, and binding-commitment selection, not a causal ED effect.";
const SUBMIT_CAVEAT =
  "Observational comparison only: non-submitter offset delta_miss absorbs unobserved application differences and cannot be interpreted as a causal effect of omitting scores.";

function requireFinite(value, name) {
  if (value === null || value === undefined || typeof value === "boolean") {
    throw new Error(`${name} must be a finite number, got ${String(value)}`);
  }
  const num = Number(value);
  if (!Number.isFinite(num)) {
    throw new Error(`${name} must be a finite number, got ${String(value)}`);
  }
  return num;
}

function clamp(value, low, high, name) {
  const num = requireFinite(value, name);
  return Math.min(high, Math.max(low, num));
}

export function clampGpa(gpa) {
  return clamp(gpa, 2.0, 4.0, "gpa");
}

export function clampSat(sat) {
  return clamp(sat, 400.0, 1600.0, "sat");
}

export function clampAct(act) {
  return clamp(act, 12.0, 36.0, "act");
}

/**
 * Complementary error function erfc(x) using W. J. Cody's rational Chebyshev
 * approximation (relative accuracy ~1e-15 across the entire IEEE-754 tail range,
 * avoiding saturation in extreme low-GPA / low-SAT draws).
 */
function erfcExact(x) {
  const ax = Math.abs(x);
  if (ax > 27.0) {
    return x > 0 ? 0.0 : 2.0;
  }

  let res;
  if (ax <= 0.46875) {
    const a = [3.1611237438705656, 113.864154151050156, 377.485237685302021, 3209.37758913846947, 0.185777706184603153];
    const b = [23.6012909523441209, 244.024637934444173, 1282.61652607737228, 2844.23683343917062];
    const ysq = x * x;
    let xnum = a[4] * ysq;
    let xden = ysq;
    for (let i = 0; i < 3; i += 1) {
      xnum = (xnum + a[i]) * ysq;
      xden = (xden + b[i]) * ysq;
    }
    const erf = (x * (xnum + a[3])) / (xden + b[3]);
    return 1.0 - erf;
  }

  if (ax <= 4.0) {
    const c = [
      0.564188496988670089, 8.88314979438837594, 66.1191906371416295, 298.635138197400131,
      881.95222124176909, 1712.04761263407058, 2051.07837782607147, 1230.33935479799725,
      2.15311535474403846e-8,
    ];
    const d = [
      15.7449261107098347, 117.693950891312499, 537.181101862009858, 1621.38957456669019,
      3290.79923573345963, 4362.61909014324716, 3439.36767414372164, 1230.33935480374942,
    ];
    let xnum = c[8] * ax;
    let xden = ax;
    for (let i = 0; i < 7; i += 1) {
      xnum = (xnum + c[i]) * ax;
      xden = (xden + d[i]) * ax;
    }
    res = (xnum + c[7]) / (xden + d[7]);
    const ysq = Math.trunc(ax * 16.0) / 16.0;
    const del = (ax - ysq) * (ax + ysq);
    res = Math.exp(-ysq * ysq) * Math.exp(-del) * res;
  } else {
    const p = [
      0.305326634961232344, 0.360344899949804439, 0.125781726111229246, 0.0160837851487422766,
      6.58749161529837803e-4, 0.0163153871373020978,
    ];
    const q = [
      2.56852019228982242, 1.87295284992346047, 0.527905102951428412, 0.0605183413124413191,
      0.00233520497626869185,
    ];
    const ysq = 1.0 / (ax * ax);
    let xnum = p[5] * ysq;
    let xden = ysq;
    for (let i = 0; i < 4; i += 1) {
      xnum = (xnum + p[i]) * ysq;
      xden = (xden + q[i]) * ysq;
    }
    const base = (ysq * (xnum + p[4])) / (xden + q[4]);
    res = (1.0 / Math.sqrt(Math.PI) - base) / ax;
    const ysqE = Math.trunc(ax * 16.0) / 16.0;
    const del = (ax - ysqE) * (ax + ysqE);
    res = Math.exp(-ysqE * ysqE) * Math.exp(-del) * res;
  }

  return x < 0 ? 2.0 - res : res;
}

/**
 * Standard normal CDF matching scipy.special.ndtr across center and far tails.
 */
export function normalCdf(x) {
  const val = requireFinite(x, "x");
  const cdf = 0.5 * erfcExact(-val / Math.SQRT2);
  if (cdf <= 0) return 0;
  if (cdf >= 1) return 1;
  return cdf;
}

export function actToSat(act, constants) {
  const table = constants.act_to_sat_table;
  const keys = Object.keys(table).map(Number);
  const minKey = Math.min(...keys);
  const maxKey = Math.max(...keys);
  const clamped = clamp(act, minKey, maxKey, "act");
  const low = Math.floor(clamped);
  const high = Math.ceil(clamped);
  if (low === high) {
    return clampSat(Number(table[String(low)]));
  }
  const weight = clamped - low;
  const vLow = Number(table[String(low)]);
  const vHigh = Number(table[String(high)]);
  return clampSat(vLow + weight * (vHigh - vLow));
}

function standardizeGpa(gpa, constants) {
  return (clampGpa(gpa) - constants.reference_gpa_mean) / constants.reference_gpa_sd;
}

function standardizeSat(sat, constants) {
  return (clampSat(sat) - constants.reference_sat_mean) / constants.reference_sat_sd;
}

function resolveStandardizedScore(sat, act, constants) {
  if (sat !== null && sat !== undefined && sat !== "") {
    return { hasScore: true, zTest: standardizeSat(clampSat(sat), constants) };
  }
  if (act !== null && act !== undefined && act !== "") {
    const satEq = actToSat(clampAct(act), constants);
    return { hasScore: true, zTest: standardizeSat(satEq, constants) };
  }
  return { hasScore: false, zTest: null };
}

function clampSigmaMultiplier(value, constants) {
  return clamp(value, constants.sigma_h_min, constants.sigma_h_max, "sigma_h_multiplier");
}

function resolveCycleContext(schoolMeta, requestedCycle, nCycles) {
  const cyclesMap = schoolMeta.cycles || {};
  const cycleYears = Array.isArray(schoolMeta.cycle_years) && schoolMeta.cycle_years.length > 0
    ? schoolMeta.cycle_years
    : Object.keys(cyclesMap).sort().slice(0, nCycles);

  if (cycleYears.length !== nCycles) {
    throw new Error(
      `schoolMeta cycle_years length (${cycleYears.length}) != draws T (${nCycles})`,
    );
  }

  let latestCycle = schoolMeta.latest_verified_cycle;
  if (!cycleYears.includes(latestCycle)) {
    const published = cycleYears.filter((y) => (cyclesMap[y] ? cyclesMap[y].published !== false : true));
    latestCycle = published.length > 0 ? published[published.length - 1] : cycleYears[cycleYears.length - 1];
  }

  const badges = [];
  if (requestedCycle === "2026-27_forecast") {
    const tIdx = cycleYears.indexOf(latestCycle);
    const baseMeta = { ...(cyclesMap[latestCycle] || {}) };
    if (schoolMeta.announced_2026_27_test_policy) {
      baseMeta.test_policy = schoolMeta.announced_2026_27_test_policy;
    } else if (!("test_policy" in baseMeta)) {
      baseMeta.test_policy = schoolMeta.test_policy || "optional";
    }
    if (!("ea_reporting_status" in baseMeta)) {
      baseMeta.ea_reporting_status = schoolMeta.ea_reporting_status || "not_offered";
    }
    badges.push("forecast_2026_27");
    return {
      cycleUsed: "2026-27_forecast",
      isForecast: true,
      tIdx,
      cycleMeta: baseMeta,
      badges,
    };
  }

  if (requestedCycle === "latest" || !requestedCycle) {
    const tIdx = cycleYears.indexOf(latestCycle);
    const cMeta = cyclesMap[latestCycle]
      ? { ...cyclesMap[latestCycle] }
      : {
          test_policy: schoolMeta.test_policy || "optional",
          ea_reporting_status: schoolMeta.ea_reporting_status || "not_offered",
          published: true,
        };
    return {
      cycleUsed: latestCycle,
      isForecast: false,
      tIdx,
      cycleMeta: cMeta,
      badges,
    };
  }

  const tIdx = cycleYears.indexOf(requestedCycle);
  if (tIdx === -1) {
    throw new Error(
      `Unknown cycle ${String(requestedCycle)}; expected 'latest', '2026-27_forecast', or one of ${cycleYears.join(", ")}`,
    );
  }

  const cMeta = cyclesMap[requestedCycle] ? { ...cyclesMap[requestedCycle] } : null;
  if (cMeta && cMeta.published === false) {
    const fallbackIdx = cycleYears.indexOf(latestCycle);
    return {
      cycleUsed: latestCycle,
      isForecast: false,
      tIdx: fallbackIdx,
      cycleMeta: { ...(cyclesMap[latestCycle] || {}) },
      badges: ["cycle_fallback_latest"],
    };
  }

  return {
    cycleUsed: requestedCycle,
    isForecast: false,
    tIdx,
    cycleMeta: cMeta || {
      test_policy: schoolMeta.test_policy || "optional",
      ea_reporting_status: schoolMeta.ea_reporting_status || "not_offered",
      published: true,
    },
    badges,
  };
}

function linearQuantiles(values, probs) {
  const sorted = Float64Array.from(values).sort();
  const n = sorted.length;
  const out = new Array(probs.length);
  for (let i = 0; i < probs.length; i += 1) {
    const pos = probs[i] * (n - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    const val = lo === hi ? sorted[lo] : sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
    out[i] = i > 0 ? Math.max(out[i - 1], val) : val;
  }
  return out;
}

function summarizeProbabilities(probs, constants) {
  const reachCut = constants.reach_threshold;
  const targetCut = constants.target_threshold;
  const n = probs.length;
  let reachCount = 0;
  let targetCount = 0;

  for (let d = 0; d < n; d += 1) {
    const p = probs[d];
    if (p < reachCut) {
      reachCount += 1;
    } else if (p <= targetCut) {
      targetCount += 1;
    }
  }

  const qs = linearQuantiles(probs, QUANTILES).map((q) => Math.min(1.0, Math.max(0.0, q)));
  const pReach = reachCount / n;
  const pTarget = targetCount / n;
  const pSafety = Math.max(0.0, 1.0 - pReach - pTarget);
  return { qs, pReach, pTarget, pSafety };
}

function summarizeDiff(diff, caveat) {
  const qs = linearQuantiles(diff, QUANTILES);
  let posCount = 0;
  for (let d = 0; d < diff.length; d += 1) {
    if (diff[d] > 0.0) posCount += 1;
  }
  return {
    enabled: true,
    reason: null,
    diff_q05: qs[0],
    diff_q25: qs[1],
    diff_q50: qs[2],
    diff_q75: qs[3],
    diff_q95: qs[4],
    p_positive: posCount / diff.length,
    caveat,
  };
}

function disabledCounterfactual(reason, caveat) {
  return {
    enabled: false,
    reason,
    diff_q05: null,
    diff_q25: null,
    diff_q50: null,
    diff_q75: null,
    diff_q95: null,
    p_positive: null,
    caveat,
  };
}

function evaluateSchoolDraws(draws, schoolIdx, schoolMeta, profile, constants) {
  const D = draws.alpha.length;
  const S = draws.alpha[0].length;
  const T = draws.alpha[0][0].length;
  if (schoolIdx < 0 || schoolIdx >= S) {
    throw new RangeError(`schoolIdx ${schoolIdx} out of range for S=${S}`);
  }

  const round = profile.round || "RD";
  if (!VALID_ROUNDS.has(round)) {
    throw new Error(`Invalid round ${String(round)}`);
  }

  const zGpa = standardizeGpa(profile.gpa, constants);
  const { hasScore, zTest } = resolveStandardizedScore(profile.sat, profile.act, constants);
  const sigmaMult = clampSigmaMultiplier(
    profile.sigma_h_multiplier === undefined ? 1.0 : profile.sigma_h_multiplier,
    constants,
  );

  const { cycleUsed, isForecast, tIdx, cycleMeta, badges } = resolveCycleContext(
    schoolMeta,
    profile.cycle || "latest",
    T,
  );

  const testPolicy = String(cycleMeta.test_policy || "optional").trim().toLowerCase();
  const eaStatus = String(cycleMeta.ea_reporting_status || "not_offered").trim().toLowerCase();

  const zDrift = constants.z_drift;
  if (isForecast && (!Array.isArray(zDrift) || zDrift.length !== D)) {
    throw new Error(`constants.z_drift length mismatch for D=${D}`);
  }

  const offersEd = Boolean(schoolMeta.offers_ed);
  const offersEa = Boolean(schoolMeta.offers_ea);
  let eaPooledUnreported = false;
  let roundSupported = true;
  let useGammaEd = false;
  let useGammaEa = false;

  if (round === "ED") {
    if (offersEd) {
      useGammaEd = true;
    } else {
      roundSupported = false;
      badges.push("ed_not_offered");
    }
  } else if (round === "EA_or_REA") {
    if (offersEa) {
      useGammaEa = true;
      if (eaStatus === "pooled_unreported") {
        eaPooledUnreported = true;
        badges.push("ea_pooled_unreported");
      }
    } else {
      roundSupported = false;
      badges.push("ea_not_offered");
    }
  }

  const homeState = String(profile.home_state || "").trim().toUpperCase();
  const schoolState = String(schoolMeta.state || "").trim().toUpperCase();
  const control = String(schoolMeta.control || "private").trim().toLowerCase();
  let residencyUsed = "neutral_private";
  let useRhoOos = false;
  let useRhoIntl = false;

  if (profile.is_international) {
    residencyUsed = "international";
    useRhoIntl = true;
  } else if (control === "public") {
    if (homeState === schoolState) {
      residencyUsed = "in_state";
    } else {
      residencyUsed = "out_of_state";
      useRhoOos = true;
    }
  }

  const testUsed = testPolicy === "blind" ? 0.0 : 1.0;
  const missActive = testPolicy === "optional" || testPolicy === "flexible" ? 1.0 : 0.0;

  let scoreSubmitted = false;
  if (testPolicy === "blind") {
    scoreSubmitted = false;
    if (hasScore) badges.push("score_ignored_test_blind");
  } else if (testPolicy === "required") {
    if (hasScore && zTest !== null) {
      scoreSubmitted = true;
    } else {
      scoreSubmitted = false;
      badges.push("test_required_missing_score");
    }
  } else if (testPolicy === "optional" || testPolicy === "flexible") {
    scoreSubmitted = hasScore && zTest !== null;
  } else {
    throw new Error(`Unsupported test_policy ${testPolicy} for ${schoolMeta.slug}`);
  }

  const probs = new Float64Array(D);
  for (let d = 0; d < D; d += 1) {
    let alphaT = draws.alpha[d][schoolIdx][tIdx];
    if (isForecast) {
      alphaT += draws.sigma_drift[d] * zDrift[d];
    }

    let offset = 0.0;
    if (useGammaEd) offset += draws.gamma_ed[d][schoolIdx];
    else if (useGammaEa) offset += draws.gamma_ea[d][schoolIdx];
    if (useRhoIntl) offset += draws.rho_intl[d][schoolIdx];
    else if (useRhoOos) offset += draws.rho_oos[d][schoolIdx];

    const betaGpa = draws.beta_gpa[d][schoolIdx];
    const betaTest = draws.beta_test[d][schoolIdx];
    const muTest = draws.mu_test[d][schoolIdx];
    const deltaMissT = draws.delta_miss[d][schoolIdx][tIdx];
    const sigmaHEff = draws.sigma_h[d][schoolIdx] * sigmaMult;
    const denom = Math.sqrt(1.0 + sigmaHEff * sigmaHEff);

    const baseEta = alphaT + betaGpa * zGpa + offset;
    let eta;
    if (testPolicy === "blind") {
      eta = baseEta;
    } else if (testPolicy === "required") {
      eta = scoreSubmitted
        ? baseEta + testUsed * betaTest * zTest
        : baseEta + testUsed * betaTest * muTest;
    } else {
      // Exact parity to evaluator.py: eta_m0 includes test_used * beta_test * mu_test + miss_active * delta_miss
      eta = scoreSubmitted
        ? baseEta + testUsed * betaTest * zTest
        : baseEta + testUsed * betaTest * muTest + missActive * deltaMissT;
    }

    const p = normalCdf(eta / denom);
    probs[d] = Math.min(1.0, Math.max(0.0, p));
  }

  return {
    probs,
    info: {
      cycleUsed,
      isForecast,
      residencyUsed,
      eaPooledUnreported,
      roundSupported,
      testPolicy,
      scoreSubmitted,
      badges,
    },
  };
}

export function evaluateSchool(draws, schoolIdx, schoolMeta, profile, constants) {
  const { probs, info } = evaluateSchoolDraws(draws, schoolIdx, schoolMeta, profile, constants);
  const { qs, pReach, pTarget, pSafety } = summarizeProbabilities(probs, constants);
  return {
    slug: String(schoolMeta.slug),
    name: String(schoolMeta.name || schoolMeta.slug),
    cycle_used: info.cycleUsed,
    is_forecast: info.isForecast,
    p_q05: qs[0],
    p_q25: qs[1],
    p_q50: qs[2],
    p_q75: qs[3],
    p_q95: qs[4],
    p_reach: pReach,
    p_target: pTarget,
    p_safety: pSafety,
    residency_used: info.residencyUsed,
    ea_pooled_unreported: info.eaPooledUnreported,
    round_supported: info.roundSupported,
    test_policy: info.testPolicy,
    score_submitted: info.scoreSubmitted,
    badges: info.badges,
  };
}

export function evaluateAll(draws, schools, profile, constants) {
  return schools.map((meta, idx) => evaluateSchool(draws, idx, meta, profile, constants));
}

export function evaluateCounterfactuals(draws, schoolIdx, schoolMeta, profile, constants) {
  let edVsRd;
  if (!schoolMeta.offers_ed) {
    edVsRd = disabledCounterfactual(
      "This institution does not offer Early Decision.",
      ED_CAVEAT,
    );
  } else {
    const ed = evaluateSchoolDraws(draws, schoolIdx, schoolMeta, { ...profile, round: "ED" }, constants);
    const rd = evaluateSchoolDraws(draws, schoolIdx, schoolMeta, { ...profile, round: "RD" }, constants);
    const diff = new Float64Array(ed.probs.length);
    for (let d = 0; d < diff.length; d += 1) {
      diff[d] = ed.probs[d] - rd.probs[d];
    }
    edVsRd = summarizeDiff(diff, ED_CAVEAT);
  }

  const base = evaluateSchoolDraws(draws, schoolIdx, schoolMeta, profile, constants);
  const policy = base.info.testPolicy;
  const { hasScore } = resolveStandardizedScore(profile.sat, profile.act, constants);

  let submitVsOmit;
  if (policy === "blind") {
    submitVsOmit = disabledCounterfactual(
      "Test-blind policy: standardized scores are ignored in review.",
      SUBMIT_CAVEAT,
    );
  } else if (policy === "required") {
    submitVsOmit = disabledCounterfactual(
      "Test-required policy: omitting standardized scores is not permitted.",
      SUBMIT_CAVEAT,
    );
  } else if (!hasScore) {
    submitVsOmit = disabledCounterfactual(
      "Enter an SAT or ACT score to compare submitting vs. omitting.",
      SUBMIT_CAVEAT,
    );
  } else {
    const omit = evaluateSchoolDraws(
      draws,
      schoolIdx,
      schoolMeta,
      { ...profile, sat: null, act: null },
      constants,
    );
    const diff = new Float64Array(base.probs.length);
    for (let d = 0; d < diff.length; d += 1) {
      diff[d] = base.probs[d] - omit.probs[d];
    }
    submitVsOmit = summarizeDiff(diff, SUBMIT_CAVEAT);
  }

  return {
    ed_vs_rd: edVsRd,
    submit_vs_omit: submitVsOmit,
  };
}
