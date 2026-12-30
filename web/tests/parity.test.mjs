import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
  loadBaselineData,
  loadOatDraws,
  clearDataCache,
} from "../src/lib/data.js";
import {
  actToSat,
  clampAct,
  clampGpa,
  clampSat,
  evaluateAll,
  evaluateCounterfactuals,
  evaluateSchool,
  normalCdf,
} from "../src/lib/posterior.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, "../public/data");
const TOL = 1e-4;

function readJson(filename) {
  return JSON.parse(fs.readFileSync(path.join(DATA_DIR, filename), "utf8"));
}

const constants = readJson("constants.json");
const schools = readJson("schools.json");
const baselineDraws = readJson("draws_baseline.json");
const fixtureBundle = readJson("parity_fixtures.json");
const fixtures = fixtureBundle.fixtures;

function assertClose(actual, expected, label, tol = TOL) {
  assert.equal(typeof actual, "number", `${label}: expected number, got ${typeof actual}`);
  assert.ok(Number.isFinite(actual), `${label}: expected finite number, got ${actual}`);
  const diff = Math.abs(actual - expected);
  assert.ok(diff <= tol, `${label}: |${actual} - ${expected}| = ${diff} > ${tol}`);
}

describe("normalCdf accuracy", () => {
  it("matches high-precision reference values across tails and center (< 1e-6)", () => {
    const cases = [
      [-6, 9.86587645e-10],
      [-3, 0.00134989803],
      [-1.959964, 0.025],
      [-1, 0.158655254],
      [0, 0.5],
      [1, 0.841344746],
      [1.6448536, 0.95],
      [1.959964, 0.975],
      [3, 0.998650102],
      [6, 1 - 9.86587645e-10],
    ];
    for (const [x, ref] of cases) {
      assertClose(normalCdf(x), ref, `normalCdf(${x})`, 1e-6);
    }
  });
});

describe("Python <-> JS posterior parity across all 22 fixtures", () => {
  it("loads exactly 22 parity fixtures", () => {
    assert.equal(fixtures.length, 22);
  });

  for (const fx of fixtures) {
    it(`matches fixture ${fx.name} (${fx.school_slug}) within ${TOL}`, () => {
      const meta = schools[fx.school_idx];
      assert.equal(meta.slug, fx.school_slug);

      const jsSummary = evaluateSchool(
        baselineDraws,
        fx.school_idx,
        meta,
        fx.profile,
        constants,
      );
      const exp = fx.expected;

      assert.equal(jsSummary.slug, exp.slug);
      assert.equal(jsSummary.cycle_used, exp.cycle_used);
      assert.equal(jsSummary.is_forecast, exp.is_forecast);
      assert.equal(jsSummary.residency_used, exp.residency_used);
      assert.equal(jsSummary.ea_pooled_unreported, exp.ea_pooled_unreported);
      assert.equal(jsSummary.round_supported, exp.round_supported);
      assert.equal(jsSummary.test_policy, exp.test_policy);
      assert.equal(jsSummary.score_submitted, exp.score_submitted);
      assert.deepEqual(jsSummary.badges, exp.badges);

      for (const k of ["p_q05", "p_q25", "p_q50", "p_q75", "p_q95", "p_reach", "p_target", "p_safety"]) {
        assertClose(jsSummary[k], exp[k], `${fx.name}.${k}`);
      }

      // Check ordered quantiles and no NaN
      assert.ok(jsSummary.p_q05 <= jsSummary.p_q25);
      assert.ok(jsSummary.p_q25 <= jsSummary.p_q50);
      assert.ok(jsSummary.p_q50 <= jsSummary.p_q75);
      assert.ok(jsSummary.p_q75 <= jsSummary.p_q95);

      const jsCf = evaluateCounterfactuals(
        baselineDraws,
        fx.school_idx,
        meta,
        fx.profile,
        constants,
      );

      for (const branch of ["ed_vs_rd", "submit_vs_omit"]) {
        const got = jsCf[branch];
        const want = fx.counterfactuals[branch];
        assert.equal(got.enabled, want.enabled, `${fx.name}.${branch}.enabled`);
        assert.equal(got.reason, want.reason, `${fx.name}.${branch}.reason`);
        if (want.enabled) {
          for (const k of ["diff_q05", "diff_q25", "diff_q50", "diff_q75", "diff_q95", "p_positive"]) {
            assertClose(got[k], want[k], `${fx.name}.${branch}.${k}`);
          }
          assert.ok(got.diff_q05 <= got.diff_q25);
          assert.ok(got.diff_q25 <= got.diff_q50);
          assert.ok(got.diff_q50 <= got.diff_q75);
          assert.ok(got.diff_q75 <= got.diff_q95);
        } else {
          assert.equal(got.diff_q50, null);
          assert.equal(got.p_positive, null);
        }
      }
    });
  }
});

describe("Clamping, policy gating, residency flips, and forecast widening", () => {
  it("clamps extreme GPA, SAT, ACT and converts ACT via shared table", () => {
    assert.equal(clampGpa(0), 2.0);
    assert.equal(clampGpa(4.5), 4.0);
    assert.equal(clampSat(200), 400);
    assert.equal(clampSat(1800), 1600);
    assert.equal(clampAct(8), 12);
    assert.equal(clampAct(40), 36);
    assert.equal(actToSat(33, constants), constants.act_to_sat_table["33"]);
    assert.equal(actToSat(33.5, constants), 1480);
  });

  it("ignores score on test-blind UC Berkeley and flags unsupported ED", () => {
    const idx = schools.findIndex((s) => s.slug === "uc-berkeley");
    const high = evaluateSchool(
      baselineDraws,
      idx,
      schools[idx],
      { gpa: 3.9, sat: 1600, act: null, round: "RD", home_state: "CA", is_international: false, cycle: "latest", sigma_h_multiplier: 1.0 },
      constants,
    );
    const blank = evaluateSchool(
      baselineDraws,
      idx,
      schools[idx],
      { gpa: 3.9, sat: null, act: null, round: "RD", home_state: "CA", is_international: false, cycle: "latest", sigma_h_multiplier: 1.0 },
      constants,
    );
    assertClose(high.p_q50, blank.p_q50, "blind ignores SAT", 1e-12);
    assert.ok(high.badges.includes("score_ignored_test_blind"));
    const cf = evaluateCounterfactuals(
      baselineDraws,
      idx,
      schools[idx],
      { gpa: 3.9, sat: 1600, act: null, round: "ED", home_state: "CA", is_international: false, cycle: "latest", sigma_h_multiplier: 1.0 },
      constants,
    );
    assert.equal(cf.ed_vs_rd.enabled, false);
    assert.equal(cf.submit_vs_omit.enabled, false);
  });

  it("flags test-required missing score and unreported EA", () => {
    const mitIdx = schools.findIndex((s) => s.slug === "mit");
    const mitMissing = evaluateSchool(
      baselineDraws,
      mitIdx,
      schools[mitIdx],
      { gpa: 3.9, sat: null, act: null, round: "EA_or_REA", home_state: "CA", is_international: false, cycle: "latest", sigma_h_multiplier: 1.0 },
      constants,
    );
    assert.ok(mitMissing.badges.includes("test_required_missing_score"));
    assert.equal(mitMissing.ea_pooled_unreported, true);
    assert.ok(mitMissing.badges.includes("ea_pooled_unreported"));
  });

  it("flips residency for public flagships while privates stay neutral_private", () => {
    const baseProf = { gpa: 3.85, sat: 1480, act: null, round: "RD", home_state: "MI", is_international: false, cycle: "latest", sigma_h_multiplier: 1.0 };
    const inState = evaluateAll(baselineDraws, schools, baseProf, constants);
    const oos = evaluateAll(baselineDraws, schools, { ...baseProf, home_state: "TX" }, constants);

    const umichIn = inState.find((r) => r.slug === "umich");
    const umichOut = oos.find((r) => r.slug === "umich");
    assert.equal(umichIn.residency_used, "in_state");
    assert.equal(umichOut.residency_used, "out_of_state");
    assert.ok(umichIn.p_q50 > umichOut.p_q50);

    const colIn = inState.find((r) => r.slug === "columbia");
    const colOut = oos.find((r) => r.slug === "columbia");
    assert.equal(colIn.residency_used, "neutral_private");
    assert.equal(colOut.residency_used, "neutral_private");
    assertClose(colIn.p_q50, colOut.p_q50, "private unchanged by home_state", 1e-12);
  });

  it("widens 90% interval on 2026-27_forecast and updates Stanford policy to required", () => {
    const stIdx = schools.findIndex((s) => s.slug === "stanford");
    const latest = evaluateSchool(
      baselineDraws,
      stIdx,
      schools[stIdx],
      { gpa: 3.9, sat: 1510, act: null, round: "RD", home_state: "CA", is_international: false, cycle: "latest", sigma_h_multiplier: 1.0 },
      constants,
    );
    const forecast = evaluateSchool(
      baselineDraws,
      stIdx,
      schools[stIdx],
      { gpa: 3.9, sat: 1510, act: null, round: "RD", home_state: "CA", is_international: false, cycle: "2026-27_forecast", sigma_h_multiplier: 1.0 },
      constants,
    );
    assert.equal(latest.cycle_used, schools[stIdx].latest_verified_cycle);
    assert.equal(latest.test_policy, "optional");
    assert.equal(forecast.test_policy, "required");
    assert.equal(forecast.is_forecast, true);
    assert.ok((forecast.p_q95 - forecast.p_q05) > (latest.p_q95 - latest.p_q05));
  });
});

describe("data.js lazy loading and caching", () => {
  it("fetches baseline metadata without OAT sweeps, then caches lazy OAT fetches", async () => {
    clearDataCache();
    const calls = [];
    const mockFetch = async (url) => {
      calls.push(url);
      const name = path.basename(String(url));
      return {
        ok: true,
        status: 200,
        json: async () => readJson(name),
      };
    };

    const base = await loadBaselineData("./data", mockFetch);
    assert.equal(base.schools.length, 15);
    assert.equal(calls.length, 4);
    assert.ok(calls.every((u) => !u.includes("draws_oat_")));

    const oat1 = await loadOatDraws("rho_pool_high", base.constants, "./data", mockFetch);
    assert.equal(oat1.alpha.length, 400);
    assert.equal(calls.length, 5);

    const oat2 = await loadOatDraws("rho_pool_high", base.constants, "./data", mockFetch);
    assert.equal(oat1, oat2);
    assert.equal(calls.length, 5, "second OAT fetch should hit memory cache");

    const baseAgain = await loadBaselineData("./data", mockFetch);
    assert.equal(baseAgain.baselineDraws, base.baselineDraws);
    assert.equal(calls.length, 5, "baseline reload should hit memory cache");
  });
});
