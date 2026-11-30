const sampleWall = document.querySelector(".sample-wall");
const motionButton = document.getElementById("sample-motion");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const offsets = [0, 0.46, 0.18, 0.7];
let playing = !reducedMotion.matches;
let visible = false;
let frame = 0;
let previousTime = null;

const rows = Array.from(sampleWall.children, (rail, index) => {
  const track = rail.querySelector(".sample-track");
  // The adjacent copy carries the next card across the seam. Only the original is read aloud.
  const copy = track.cloneNode(true);
  copy.setAttribute("aria-hidden", "true");
  copy.inert = true;
  rail.append(copy);
  return { rail, track, copy, index, period: 0, position: 0, hovered: false };
});

function measureRows() {
  for (const row of rows) {
    const period = row.copy.getBoundingClientRect().left - row.track.getBoundingClientRect().left;
    if (period <= 0) continue;
    const cardWidth = row.track.firstElementChild.getBoundingClientRect().width;
    // Leave a complete group visible even when the preceding card peeks in on phones.
    const offset = Math.min(cardWidth * offsets[row.index], Math.max(0, row.rail.clientWidth - cardWidth));
    row.position = row.period ? (row.rail.scrollLeft % row.period) / row.period * period : (period - offset) % period;
    row.period = period;
    row.rail.scrollLeft = row.position;
  }
}

function advance(time) {
  const elapsed = previousTime === null ? 0 : Math.min(time - previousTime, 64);
  previousTime = time;
  for (const row of rows) {
    if (row.hovered || !row.period) continue;
    const direction = row.index % 2 === 0 ? 1 : -1;
    row.position = (row.position + direction * elapsed * 0.021 + row.period) % row.period;
    row.rail.scrollLeft = row.position;
  }
  frame = requestAnimationFrame(advance);
}

function syncMotion() {
  cancelAnimationFrame(frame);
  previousTime = null;
  for (const row of rows) row.position = row.rail.scrollLeft;
  if (playing && visible && !document.hidden) frame = requestAnimationFrame(advance);
  motionButton.textContent = playing ? "Pause" : "Play";
  motionButton.setAttribute("aria-label", playing ? "Pause all sample rows" : "Play all sample rows");
}

function setPlaying(next) {
  playing = next;
  syncMotion();
}

motionButton.addEventListener("click", () => setPlaying(!playing));
motionButton.disabled = false;
motionButton.hidden = false;

for (const row of rows) {
  row.rail.addEventListener("pointerenter", (event) => { row.hovered = event.pointerType === "mouse"; });
  row.rail.addEventListener("pointerleave", () => { row.hovered = false; });
  row.rail.addEventListener("pointerdown", () => setPlaying(false));
  row.rail.addEventListener("focus", () => setPlaying(false));
  row.rail.addEventListener("wheel", (event) => {
    if (event.deltaX || event.shiftKey) setPlaying(false);
  }, { passive: true });
}

measureRows();
new ResizeObserver(measureRows).observe(sampleWall);
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  syncMotion();
}).observe(sampleWall);
document.addEventListener("visibilitychange", syncMotion);
reducedMotion.addEventListener("change", () => setPlaying(!reducedMotion.matches));
syncMotion();

const film = document.querySelector("#film video");
const filmStart = document.querySelector(".film-start");

// The poster uses one play button. The native player takes over on first play.
function showFilmCover(show) {
  film.parentElement.classList.toggle("is-cover", show);
  film.controls = !show;
  filmStart.hidden = !show;
}

filmStart.addEventListener("click", () => {
  showFilmCover(false);
  film.focus({ preventScroll: true });
  film.play().catch(() => {
    showFilmCover(true);
    filmStart.focus({ preventScroll: true });
  });
});
film.addEventListener("play", () => showFilmCover(false));
filmStart.disabled = false;
showFilmCover(film.paused && film.currentTime === 0);
