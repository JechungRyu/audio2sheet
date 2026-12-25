import * as alphaTab from "./vendor/alphatab/alphaTab.min.mjs";

const $ = (selector) => document.querySelector(selector);
const audio = $("#audio");
const transcribeForm = $("#transcribe-form");
const postForm = $("#post-form");
const TERMINAL = new Set(["succeeded", "failed", "cancelled"]);
const STATUS = { queued: "대기 중", running: "처리 중", cancelling: "취소 중", succeeded: "완료", failed: "실패", cancelled: "취소됨" };
const STAGES = { audio_prep: "오디오 변환", separate: "음원 분리", transcribe: "전사", tempo: "템포 분석", postprocess: "후처리", export: "악보 생성" };
const TRACKS = { bass: "베이스", vocals: "보컬", other: "반주", drums: "드럼" };

let jobId = null;
let job = null;
let api = null;
let timing = null; // manifest timing of the score on screen
let shownRevision = -1;
let visibleTracks = null; // track names, kept across reloads
let pollTimer = null;
let frame = 0;

function showStatus(text, isError = false) {
  $("#status").textContent = text;
  $("#status").classList.toggle("error", isError);
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === "string" ? detail : `HTTP ${response.status} ${JSON.stringify(detail ?? "")}`);
  }
  return response;
}

const artifactUrl = (name) => `/jobs/${jobId}/artifacts/${name}?revision=${shownRevision}`;

/* ---------- audio <-> score time ---------- */

// The score starts at score_origin_seconds (zero or negative) on the audio's time axis.
const audioToScoreMs = (seconds) => (seconds - timing.score_origin_seconds) * 1000;
const scoreMsToAudio = (ms) => Math.max(0, ms / 1000 + timing.score_origin_seconds);
const usingAudio = () => $("input[name=source]:checked").value === "audio";

function pushPosition() {
  if (api && timing && usingAudio()) api.player?.output?.updatePosition?.(audioToScoreMs(audio.currentTime));
}

function follow() {
  pushPosition();
  if (!audio.paused) frame = requestAnimationFrame(follow);
}

audio.addEventListener("play", () => {
  if (usingAudio()) api?.play();
  cancelAnimationFrame(frame);
  follow();
});
audio.addEventListener("pause", () => usingAudio() && api?.pause());
audio.addEventListener("seeked", pushPosition);
audio.addEventListener("timeupdate", pushPosition); // also covers background tabs without animation frames

/* ---------- score ---------- */

function applyTracks() {
  if (!api?.score) return;
  const chosen = api.score.tracks.filter((track) => visibleTracks.has(track.name));
  if (chosen.length) api.renderTracks(chosen);
  if (!usingAudio()) {
    // Only what is on screen is audible, so a single part can be checked by ear.
    api.changeTrackMute(api.score.tracks, true);
    api.changeTrackMute(chosen, false);
  }
}

function buildTrackToggles(score) {
  const names = score.tracks.map((track) => track.name);
  if (!visibleTracks || !names.some((name) => visibleTracks.has(name))) {
    visibleTracks = new Set([names.includes("bass") ? "bass" : names[0]]);
  }
  $("#tracks").replaceChildren(...names.map((name) => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = visibleTracks.has(name);
    box.addEventListener("change", () => {
      box.checked ? visibleTracks.add(name) : visibleTracks.delete(name);
      if (!visibleTracks.size) { box.checked = true; visibleTracks.add(name); }
      applyTracks();
    });
    label.append(box, ` ${TRACKS[name] ?? name}`);
    return label;
  }));
}

async function createScore() {
  audio.pause();
  const data = new Uint8Array(await (await request(artifactUrl("score.musicxml"))).arrayBuffer());
  api?.destroy();
  const external = usingAudio();
  api = new alphaTab.AlphaTabApi($("#score"), {
    core: { fontDirectory: "/vendor/alphatab/font/" },
    player: {
      playerMode: external ? alphaTab.PlayerMode.EnabledExternalMedia : alphaTab.PlayerMode.EnabledSynthesizer,
      soundFont: external ? null : "/vendor/alphatab/soundfont/sonivox.sf2",
      scrollElement: $("#viewport"),
      scrollOffsetY: -30,
    },
  });
  const current = api;
  api.scoreLoaded.on((score) => {
    for (const track of score.tracks) {
      for (const staff of track.staves) {
        if (staff.stringTuning.tunings.length) { staff.showStandardNotation = true; staff.showTablature = true; }
      }
    }
    buildTrackToggles(score);
    queueMicrotask(() => current === api && applyTracks());
  });
  api.error.on((error) => showStatus(`악보를 표시하지 못했습니다: ${error.message ?? error}`, true));
  if (external) {
    api.player.output.handler = {
      get backingTrackDuration() { return Number.isFinite(audio.duration) ? audioToScoreMs(audio.duration) : 0; },
      get playbackRate() { return audio.playbackRate; },
      set playbackRate(value) { audio.playbackRate = value; },
      get masterVolume() { return audio.volume; },
      set masterVolume(value) { audio.volume = value; },
      seekTo(ms) {
        const target = scoreMsToAudio(ms);
        // Position updates echo back here; only real jumps (clicks on the score) move the audio.
        if (Math.abs(audio.currentTime - target) > 0.05) audio.currentTime = target;
      },
      play() { if (audio.paused) audio.play().catch(() => {}); },
      pause() { if (!audio.paused) audio.pause(); },
    };
  } else {
    api.playerReady.on(() => { $("#synth-play").disabled = false; $("#synth-stop").disabled = false; applyTracks(); });
  }
  api.load(data);
  window.viewerApi = api; // for browser-console debugging and the automated check
}

async function showScore() {
  const manifest = await (await request(artifactUrl("manifest.json"))).json();
  timing = manifest.timing;
  const audioUrl = `/jobs/${jobId}/artifacts/audio.wav`;
  // The audio never changes within a job, so keep the element (and position) on reprocess.
  if (!audio.src.endsWith(audioUrl)) audio.src = audioUrl;
  const position = audio.currentTime;
  await createScore();
  audio.currentTime = position;
  $("#source").disabled = false;
  $("#mark-downbeat").disabled = false;
  $("#downloads").hidden = false;
  $("#download-musicxml").href = artifactUrl("score.musicxml");
  $("#download-midi").href = artifactUrl("score.mid");
  const source = { manual: "직접 입력", default: "추정 실패, 기본값" }[timing.source] ?? `${TRACKS[timing.source] ?? "전체 믹스"} 기준 추정`;
  $("#timing").textContent = `템포 ${timing.tempo} BPM (${source}${timing.steady || timing.source === "manual" ? "" : ", 박이 고르지 않음"})`;
}

/* ---------- jobs ---------- */

function updateControls() {
  const busy = Boolean(job) && !TERMINAL.has(job.status);
  $("#submit").disabled = busy;
  $("#reprocess").disabled = busy || !job?.artifacts.includes("manifest.json");
  $("#cancel").hidden = !busy;
}

async function poll() {
  clearTimeout(pollTimer);
  const id = jobId;
  try {
    const latest = await (await request(`/jobs/${id}`)).json();
    if (id !== jobId) return;
    job = latest;
    const running = job.stages.at(-1);
    if (job.status === "failed") showStatus(`실패 (${job.error.stage ?? "?"}, 코드 ${job.error.code})\n${job.error.message}`, true);
    else showStatus(`${STATUS[job.status]}${job.status === "running" && running ? ` · ${STAGES[running.stage] ?? running.stage}` : ""}`);
    updateControls();
    if (job.artifacts.includes("manifest.json") && job.revision !== shownRevision) {
      shownRevision = job.revision;
      await showScore();
    }
    if (!TERMINAL.has(job.status)) pollTimer = setTimeout(poll, 1000);
  } catch (error) {
    showStatus(error.message, true);
    if (error.message === "job not found") { job = null; updateControls(); }
    else pollTimer = setTimeout(poll, 3000);
  }
}

function openJob(id) {
  jobId = id;
  job = null;
  shownRevision = -1;
  location.hash = id;
  poll();
}

const selectedStems = () => [...document.querySelectorAll("#stems input:checked")].map((box) => box.value);

function postParameters() {
  const data = new FormData(postForm);
  for (const [name, value] of [...data]) if (value === "") data.delete(name);
  // An unchecked box is left out of FormData, which the server would read as the default (on).
  data.set("remove_bass_octaves", $("#remove-bass-octaves").checked);
  return data;
}

transcribeForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!$("#file").files.length) return showStatus("오디오 파일을 선택하세요.", true);
  if (!selectedStems().length) return showStatus("스템을 하나 이상 선택하세요.", true);
  const data = new FormData(transcribeForm);
  for (const [name, value] of [...data]) if (value === "") data.delete(name);
  for (const [name, value] of postParameters()) data.append(name, value);
  data.append("stems", selectedStems().join(","));
  $("#submit").disabled = true;
  showStatus("업로드 중");
  try {
    openJob((await (await request("/jobs", { method: "POST", body: data })).json()).id);
  } catch (error) {
    showStatus(error.message, true);
    updateControls();
  }
});

// A different song gets its own tempo and downbeat.
$("#file").addEventListener("change", () => {
  postForm.elements.tempo.value = "";
  postForm.elements.first_downbeat.value = "";
  postForm.elements.tempo_multiplier.value = "1";
});

postForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  $("#reprocess").disabled = true;
  try {
    await request(`/jobs/${jobId}/reprocess`, { method: "POST", body: postParameters() });
    poll();
  } catch (error) {
    showStatus(error.message, true);
    updateControls();
  }
});

$("#cancel").addEventListener("click", async () => {
  try {
    await request(`/jobs/${jobId}/cancel`, { method: "POST" });
    poll();
  } catch (error) {
    showStatus(error.message, true);
  }
});

$("#mark-downbeat").addEventListener("click", () => {
  postForm.elements.first_downbeat.value = audio.currentTime.toFixed(3);
});

$("#source").addEventListener("change", async () => {
  const synth = !usingAudio();
  audio.hidden = synth;
  $("#synth-controls").hidden = !synth;
  $("#synth-play").disabled = $("#synth-stop").disabled = true;
  await createScore();
});
$("#synth-play").addEventListener("click", () => api.playPause());
$("#synth-stop").addEventListener("click", () => api.stop());

window.addEventListener("hashchange", () => {
  const id = location.hash.slice(1);
  if (id && id !== jobId) openJob(id);
});
if (location.hash.length > 1) openJob(location.hash.slice(1));
