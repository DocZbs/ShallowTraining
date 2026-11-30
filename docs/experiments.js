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

  let backbone = "B/16";
  let metric = "PickScore";
  const gainRows = document.querySelectorAll("#gain-rows tr");
  const densityPlots = document.querySelectorAll("[data-density]");

  function showGains() {
    const units = metric === "PickScore" ? "PickScore points" : "HPSv2.1 × 100";
    const gains = data.gains[backbone][metric];
    const counts = data.positive[backbone][metric];
    gainRows.forEach((row, depth) => {
      for (let model = 0; model < 2; model++) {
        const median = gains[depth][model];
        row.cells[1 + model].textContent = (median > 0 ? "+" : "") + median.toFixed(3);
        row.cells[3 + model].textContent = String(counts[depth][model]);
      }
    });
    document.querySelector("#gain-units").textContent = backbone + " · " + units;
    status.textContent = "Reward gains and prompt counts for " + backbone + " on " + metric + ".";
  }
  enableChoices("backbone", value => {
    backbone = value;
    const model = value.replace("/", "").toLowerCase();
    for (const plot of densityPlots) {
      plot.src = "figures/evidence/" + model + "-" + plot.dataset.density + ".webp";
      const score = plot.dataset.density === "pickscore" ? "PickScore" : "HPSv2.1";
      plot.alt = backbone + " " + score + " gains over Base across 400 prompts at each of four inference depths";
    }
    showGains();
  });
  enableChoices("metric", value => {
    metric = value;
    showGains();
  });

  enableChoices("reuse", value => {
    const body = document.querySelector("#reuse-rows");
    const rows = document.createDocumentFragment();
    for (const condition of data.reuse[value]) {
      const row = document.createElement("tr");
      const heading = document.createElement("th");
      heading.scope = "row";
      const diagram = document.createElement("span");
      diagram.className = "pass-diagram";
      diagram.setAttribute("aria-hidden", "true");
      for (const position of condition.mask) {
        const pass = document.createElement("i");
        if (position === "1") pass.className = "trained";
        diagram.append(pass);
      }
      heading.append(diagram, condition.label);
      row.append(heading);
      for (const score of condition.values) row.insertCell().textContent = score.toFixed(1);
      rows.append(row);
    }
    body.replaceChildren(rows);
    status.textContent = "Weight substitution results updated for " +
      document.querySelector('[data-choices="reuse"] [aria-pressed="true"]').textContent + ".";
  });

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

  function enableSampling(figure) {
    const controls = figure.querySelector(".sampling-controls");
    const toggle = controls.querySelector("button");
    const slider = controls.querySelector("input");
    const output = controls.querySelector("output");
    const cue = figure.querySelector(".reward-cue");
    const groups = Array.from(figure.querySelectorAll(".density-depth"), panel => ({
      explanation: panel.dataset.rewardCue,
      change: panel.querySelector(".density-change strong"),
      maps: Array.from(panel.querySelectorAll(".density-map"), map => ({
        counts: map.dataset.counts.split(" ").map(Number),
        correct: map.querySelector("[data-correct]"),
        total: map.querySelector("[data-total]"),
        sampled: map.querySelector("[data-sampled]")
      }))
    }));
    const batchSize = Number(slider.step);
    const total = Number(slider.max);
    const captions = {
      sampling: "Each gray mesh gathers the answers sampled for three questions. Next, the verifier picks out the answers that earned 1.",
      one: groups[0].explanation,
      two: groups[1].explanation
    };
    let stage = "complete";
    let shown = total;
    let timer = null;
    let due = 0;
    let remaining = 0;
    let requested = false;
    let ready = false;
    let started = false;
    let inView = false;

    function setStage(next) {
      stage = next;
      figure.dataset.rewardStage = next;
      cue.textContent = captions[next] || "";
      cue.hidden = !cue.textContent;
    }

    function updateButton() {
      const label = timer !== null ? "Pause animation" :
        stage === "complete" || (stage === "inspect" && shown === total) ? "Replay animation" : "Play animation";
      toggle.querySelector("b").textContent = label;
      toggle.classList.toggle("is-playing", timer !== null);
    }

    function show(sampleCount) {
      shown = sampleCount;
      const frame = shown / batchSize - 1;
      // Both layers use the same eight-by-four atlas and sample ordering.
      figure.style.setProperty("--sampling-x", (-12.5 * (frame % 8)) + "%");
      figure.style.setProperty("--sampling-y", (-25 * Math.floor(frame / 8)) + "%");
      for (const group of groups) {
        for (const map of group.maps) {
          map.correct.textContent = map.counts[frame];
          map.total.textContent = shown;
          map.sampled.textContent = shown;
        }
        const delta = group.maps[1].counts[frame] - group.maps[0].counts[frame];
        group.change.textContent = (delta > 0 ? "+" : delta < 0 ? "−" : "") + Math.abs(delta);
      }
      slider.value = shown;
      slider.setAttribute("aria-valuetext", shown + " of " + total + " responses per condition");
      output.value = shown + " / " + total;
    }

    function later(delay) {
      due = performance.now() + delay;
      timer = window.setTimeout(advance, delay);
      updateButton();
    }

    function advance() {
      timer = null;
      if (stage === "sampling" && shown < total) {
        show(shown + batchSize);
        later(shown === total ? 1200 : 120);
      } else if (stage === "sampling") {
        setStage("one");
        later(3200);
      } else if (stage === "one") {
        setStage("two");
        later(3400);
      } else {
        setStage("complete");
        updateButton();
      }
    }

    function stop() {
      if (timer !== null) {
        remaining = Math.max(0, due - performance.now());
        window.clearTimeout(timer);
      }
      timer = null;
      updateButton();
    }

    function play() {
      if (stage === "complete" || stage === "inspect") {
        setStage("sampling");
        if (shown === total) show(batchSize);
        remaining = 120;
      }
      later(remaining);
      remaining = 0;
    }

    toggle.addEventListener("click", () => {
      started = true;
      if (timer === null) play();
      else stop();
    });
    slider.addEventListener("input", () => {
      started = true;
      stop();
      setStage("inspect");
      show(Number(slider.value));
      updateButton();
    });

    function autoPlay() {
      if (!ready || !inView || started || document.hidden) return;
      started = true;
      if (!motion.matches) play();
    }

    const viewport = new IntersectionObserver(entries => {
      const entry = entries[entries.length - 1];
      inView = entry.intersectionRatio >= .30;
      if (!entry.isIntersecting) {
        if (timer !== null) stop();
        return;
      }
      if (requested) {
        autoPlay();
        return;
      }
      requested = true;
      const images = Array.from(figure.querySelectorAll(".density-field img"));
      Promise.all(images.map(img => img.decode())).then(() => {
        ready = true;
        controls.hidden = false;
        toggle.disabled = false;
        slider.disabled = false;
        show(total);
        setStage("complete");
        updateButton();
        autoPlay();
      }).catch(() => {
        // Static reward surfaces and final counts remain available.
        requested = false;
      });
    }, { threshold: [0, .30] });
    viewport.observe(figure);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stop();
      else autoPlay();
    });
    motion.addEventListener("change", () => {
      if (motion.matches) {
        stop();
        setStage("complete");
        show(total);
        updateButton();
      }
    });
  }

  document.querySelectorAll(".response-density").forEach(enableSampling);
})();
