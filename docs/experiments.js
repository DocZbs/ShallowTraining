(() => {
  const data = JSON.parse(document.querySelector("#study-data").textContent);
  const status = document.querySelector("#study-status");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const narrow = matchMedia("(max-width: 780px)");
  const menu = document.querySelector(".study-menu");
  const contentsButton = menu.querySelector(".contents-toggle");
  const contentsList = menu.querySelector("ol");
  const compactContents = matchMedia("(max-width: 1090px)");
  const chapterLinks = Array.from(contentsList.querySelectorAll("a"));
  const chapters = chapterLinks.map(link => document.getElementById(link.hash.slice(1)));
  let activeChapter = 0;

  function setContentsOpen(open) {
    contentsButton.setAttribute("aria-expanded", String(open));
    contentsList.hidden = compactContents.matches && !open;
  }

  function layoutContents() {
    contentsButton.hidden = !compactContents.matches;
    menu.classList.toggle("compact", compactContents.matches);
    setContentsOpen(false);
  }

  contentsButton.addEventListener("click", () => {
    setContentsOpen(contentsButton.getAttribute("aria-expanded") !== "true");
  });
  menu.addEventListener("click", event => {
    const link = event.target.closest("a");
    if (!link || !compactContents.matches) return;
    setContentsOpen(false);
    document.getElementById(link.hash.slice(1)).focus({ preventScroll: true });
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape" || contentsList.hidden || !compactContents.matches) return;
    setContentsOpen(false);
    contentsButton.focus({ preventScroll: true });
  });
  menu.addEventListener("focusout", event => {
    if (compactContents.matches && !menu.contains(event.relatedTarget)) setContentsOpen(false);
  });
  document.addEventListener("pointerdown", event => {
    if (compactContents.matches && !menu.contains(event.target)) setContentsOpen(false);
  });
  compactContents.addEventListener("change", layoutContents);
  contentsButton.disabled = false;
  layoutContents();

  function updateChapter() {
    const readingLine = window.innerHeight * .35;
    let selected = 0;
    for (let index = 1; index < chapters.length; index++) {
      if (chapters[index].getBoundingClientRect().top <= readingLine) selected = index;
    }
    if (selected === activeChapter) return;
    chapterLinks[activeChapter].removeAttribute("aria-current");
    chapterLinks[selected].setAttribute("aria-current", "location");
    activeChapter = selected;
  }

  function enableChoices(name, onSelect) {
    const group = document.querySelector(`[data-choices="${name}"]`);
    function mark(value) {
      for (const button of group.children) {
        button.setAttribute("aria-pressed", String(button.dataset.value === value));
      }
    }
    for (const button of group.children) {
      button.addEventListener("click", () => {
        mark(button.dataset.value);
        onSelect(button.dataset.value);
      });
      button.disabled = false;
    }
    group.hidden = false;
    return mark;
  }

  // The sprite contains the eight paper samples in two rows and four columns.
  const run = document.querySelector("#depth-run");
  const stage = run.querySelector(".depth-stage");
  const plate = run.querySelector(".depth-plate");
  const cue = run.querySelector(".scroll-cue");
  const observations = [
    "Both images start from the same noise. One pass is Shallow’s training depth.",
    "At two passes, both checkpoints run the shared block twice at each denoising step.",
    "At three passes, Shallow runs two passes beyond its training depth.",
    "At four passes, Full generates five dogs. Shallow generates the requested four."
  ];
  let currentPass = 4;
  let scrollStep = 0;
  let pinned = false;
  let pendingFrame = 0;
  let topInset = 0;
  let normalOffset = 0;
  let travel = 0;
  const tiles = Array.from(plate.querySelectorAll(".depth-tile"));
  const previousTiles = tiles.map(tile => {
    const overlay = document.createElement("span");
    overlay.className = "depth-previous";
    overlay.setAttribute("aria-hidden", "true");
    tile.append(overlay);
    return overlay;
  });

  const markDepth = enableChoices("sample-depth", value => {
    showDepth(Number(value));
    if (pinned) {
      const start = run.getBoundingClientRect().top + normalOffset - topInset;
      // Within the pinned scene the control also positions the scroll playhead.
      if (start <= 2 && start >= -travel - 2) {
        window.scrollTo({ top: window.scrollY + start + (Number(value) - 1) * travel / 3, behavior: "instant" });
      }
    }
    status.textContent = observations[Number(value) - 1];
  });
  run.querySelector(".control-label").hidden = false;

  function showDepth(pass) {
    markDepth(String(pass));
    if (pass === currentPass) return;
    for (const overlay of previousTiles) {
      for (const animation of overlay.getAnimations()) animation.cancel();
      if (!motion.matches && scrollStep) {
        overlay.style.backgroundPositionX = ((currentPass - 1) * 100 / 3) + "%";
        overlay.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 160, easing: "ease-out" });
      }
    }
    currentPass = pass;
    plate.dataset.pass = String(pass);
    plate.setAttribute("aria-label", `Full and Shallow at ${pass} inference passes`);
    ["Full", "Shallow"].forEach((model, index) => {
      tiles[index].setAttribute("aria-label", `${model} generation at inference depth ${pass}`);
    });
    plate.querySelector(".depth-observation").textContent = observations[pass - 1];
  }

  function updateScroll() {
    pendingFrame = 0;
    updateChapter();
    if (!pinned || !travel) return;
    const distance = topInset - normalOffset - run.getBoundingClientRect().top;
    const fraction = Math.max(0, Math.min(1, distance / travel));
    const pass = 1 + Math.round(fraction * 3);
    if (pass !== scrollStep) {
      scrollStep = pass;
      showDepth(pass);
    }
  }

  function scheduleScroll() {
    if (!pendingFrame) pendingFrame = requestAnimationFrame(updateScroll);
  }

  function layoutDepth() {
    updateChapter();
    const sticky = narrow.matches ? plate : stage;
    const inset = (narrow.matches ? 12 : Math.max(12, Math.min(48, window.innerHeight * .05))) + contentsButton.offsetHeight;
    pinned = !motion.matches && sticky.offsetHeight + inset + 12 < window.innerHeight;
    run.classList.toggle("is-pinned", pinned);
    cue.hidden = !pinned;
    if (!pinned) return;
    topInset = parseFloat(getComputedStyle(sticky).top);
    normalOffset = narrow.matches ? run.querySelector(".study-copy").offsetHeight + parseFloat(getComputedStyle(stage).rowGap) : 0;
    travel = run.offsetHeight - normalOffset - sticky.offsetHeight;
    updateScroll();
  }

  window.addEventListener("scroll", scheduleScroll, { passive: true });
  window.addEventListener("resize", layoutDepth);
  new ResizeObserver(layoutDepth).observe(plate);
  document.fonts.ready.then(layoutDepth);
  motion.addEventListener("change", layoutDepth);
  layoutDepth();

  function updateBars(element, values, max, format) {
    const lanes = element.querySelectorAll(".bar-lane");
    values.flat().forEach((value, i) => {
      lanes[i].querySelector("i").style.setProperty("--fraction", String(value / max));
      lanes[i].querySelector("b").textContent = format(value);
    });
  }

  let backbone = "B/16";
  let metric = "PickScore";
  function showGains() {
    const pick = metric === "PickScore";
    const units = `${backbone} · ${pick ? "PickScore points" : "HPSv2.1 × 100"}`;
    updateBars(document.querySelector("#gain-bars"), data.gains[backbone][metric], pick ? 1 : 4, v => "+" + v.toFixed(3));
    document.querySelector("#gain-units").textContent = units;
    status.textContent = `Median gains updated for ${units}.`;
  }
  enableChoices("backbone", value => { backbone = value; showGains(); });
  enableChoices("metric", value => { metric = value; showGains(); });

  const dpg = document.querySelector(".dpg-plate");
  enableChoices("dpg", value => {
    const scene = data.dpg.find(item => item.label === value);
    dpg.querySelector(".dpg-description").textContent = scene.summary;
    dpg.querySelector(".prompt-detail p").textContent = scene.prompt;
    dpg.querySelectorAll("figure").forEach((figure, i) => {
      const image = figure.querySelector("img");
      image.src = scene.urls[i];
      image.alt = `Four ${["Base", "Full", "Shallow"][i]} samples for the ${scene.name.toLowerCase()} prompt`;
      figure.querySelector(".dpg-score").textContent = scene.scores[i];
    });
    status.textContent = scene.summary;
  });

  // Counts printed in Figure 6. Each evaluation depth has 96 responses per task.
  const counts = { "1": [[5, 81], [0, 13]], "2": [[44, 80], [66, 48]] };
  enableChoices("feedback", value => {
    const depth = value === "1" ? "One pass" : "Two passes";
    updateBars(document.querySelector("#feedback-bars"), counts[value], 96, String);
    document.querySelector("#feedback-units").textContent = `${depth} · 3 questions per task, 32 samples each`;
    status.textContent = `Correct-answer counts updated. ${depth}.`;
  });

  // Draw each measured bar once as the result enters the reading area.
  const chartObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      if (!motion.matches) {
        for (const fill of entry.target.querySelectorAll(".bar-track i")) {
          fill.animate([{ scale: "0 1" }, { scale: "1 1" }], { duration: 400, easing: "ease-out" });
        }
      }
      chartObserver.unobserve(entry.target);
    }
  }, { threshold: .22 });
  document.querySelectorAll(".measure").forEach(chart => chartObserver.observe(chart));
})();
