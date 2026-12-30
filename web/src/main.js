/**
 * Application entry point: loads baseline JSON payloads, coordinates shared profile state,
 * mounts all 6 editorial sections, and manages global status/error & mobile nav behavior.
 */

import { loadBaselineData } from "./lib/data.js";
import { mountHeroEstimator } from "./sections/heroEstimator.js";
import { mountDataStory } from "./sections/dataStory.js";
import { mountModelCounterfactuals } from "./sections/modelCounterfactuals.js";
import { mountSensitivity } from "./sections/sensitivity.js";
import { mountValidation } from "./sections/validation.js";
import { mountSources } from "./sections/sources.js";

const INITIAL_STATE = {
  scoreMode: "sat",
  lastSat: 1500,
  lastAct: 34,
  selectedSlug: "columbia",
  profile: {
    gpa: 3.88,
    sat: 1500,
    act: null,
    round: "RD",
    home_state: "CA",
    is_international: false,
    cycle: "latest",
    sigma_h_multiplier: 1.0,
  },
};

function setupMobileNav() {
  const toggle = document.getElementById("nav-toggle");
  const nav = document.getElementById("site-nav");
  if (!toggle || !nav) return;

  const close = () => {
    nav.classList.remove("open");
    toggle.setAttribute("aria-expanded", "false");
  };

  toggle.addEventListener("click", () => {
    const isOpen = nav.classList.toggle("open");
    toggle.setAttribute("aria-expanded", String(isOpen));
  });

  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", close);
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
}

function showLoadError(message, onRetry) {
  const banner = document.getElementById("global-status");
  const heroRoot = document.getElementById("hero-estimator-root");
  if (banner) {
    banner.hidden = false;
    banner.innerHTML = "";
    const inner = document.createElement("div");
    inner.className = "status-banner-inner";
    const span = document.createElement("span");
    span.textContent = `Could not load exported model JSON files: ${message}`;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-subtle";
    btn.textContent = "Retry loading";
    btn.addEventListener("click", onRetry);
    inner.appendChild(span);
    inner.appendChild(btn);
    banner.appendChild(inner);
  }
  if (heroRoot) {
    heroRoot.removeAttribute("aria-busy");
    heroRoot.innerHTML = `<div class="error-box">Unable to render interactive estimates without <code>data/constants.json</code>, <code>data/schools.json</code>, <code>data/draws_baseline.json</code>, and <code>data/validation.json</code>.</div>`;
  }
}

async function boot() {
  const banner = document.getElementById("global-status");
  if (banner) {
    banner.hidden = true;
    banner.innerHTML = "";
  }

  let data;
  try {
    data = await loadBaselineData("./data");
  } catch (err) {
    showLoadError(err.message || "Network error", () => boot());
    return;
  }

  let state = {
    ...INITIAL_STATE,
    profile: { ...INITIAL_STATE.profile },
  };
  const subscribers = [];

  const getState = () => state;
  const updateState = (patch) => {
    state = {
      ...state,
      ...patch,
      profile: patch.profile ? { ...patch.profile } : state.profile,
    };
    for (const sub of subscribers) {
      sub.render(state);
    }
  };

  const onInspectSchool = (slug, targetHash) => {
    updateState({ selectedSlug: slug });
    const target = document.querySelector(targetHash);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const hero = mountHeroEstimator({
    root: document.getElementById("hero-estimator-root"),
    data,
    getState,
    updateState,
    onInspectSchool,
  });
  mountDataStory({ root: document.getElementById("data-story-root"), data });
  const model = mountModelCounterfactuals({
    root: document.getElementById("model-root"),
    data,
    getState,
    updateState,
  });
  const sens = mountSensitivity({
    root: document.getElementById("sensitivity-root"),
    data,
    getState,
    updateState,
  });
  mountValidation({ root: document.getElementById("validation-root"), data });
  mountSources({ root: document.getElementById("sources-root"), data });

  subscribers.push(hero, model, sens);
}

setupMobileNav();
boot();
