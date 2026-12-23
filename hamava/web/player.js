// A player that shows the sound's own shape. The browser's <audio> plays; the canvas shows and seeks.
import { icon } from "./icons.js";

let playing = null, context = null;
const BARS = 90;
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

async function shape(url) {
  context ??= new (window.AudioContext ?? window.webkitAudioContext)();
  const sound = await context.decodeAudioData(await (await fetch(url)).arrayBuffer());
  const samples = sound.getChannelData(0), size = Math.max(1, Math.floor(samples.length / BARS));
  const peaks = Array.from({ length: BARS }, (_, i) => {
    let top = 0;
    for (let k = i * size; k < (i + 1) * size; k += 8) top = Math.max(top, Math.abs(samples[k] ?? 0));
    return top;
  });
  const loudest = Math.max(...peaks, 0.01);
  return { peaks: peaks.map((p) => p / loudest), seconds: sound.duration };
}

export function soundPlayer(url, words, eager = true) {
  const audio = new Audio();
  audio.preload = "none";
  audio.src = url;
  const box = document.createElement("div"), go = document.createElement("button"), canvas = document.createElement("canvas");
  const time = document.createElement("time"), save = document.createElement("a");
  let peaks = Array(BARS).fill(0.12), seconds = 0, grown = 1;
  box.className = "player";
  box.dir = "ltr";
  go.type = "button";
  go.className = "go";
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "slider");
  canvas.setAttribute("aria-label", words.seek);
  save.href = url;
  save.download = "";
  save.title = words.download;
  save.setAttribute("aria-label", words.download);
  save.append(icon("download", 22));

  const face = () => { go.replaceChildren(icon(audio.paused ? "play" : "pause", 24)); go.setAttribute("aria-label", audio.paused ? words.play : words.pause); };
  const draw = () => {
    const width = canvas.clientWidth, height = canvas.clientHeight, ratio = devicePixelRatio || 1;
    if (!width) return;
    if (canvas.width !== Math.round(width * ratio)) { canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); }
    const g = canvas.getContext("2d"), css = getComputedStyle(canvas), step = width / BARS, done = seconds ? audio.currentTime / seconds : 0;
    const ink = resolve("--main", css), rest = resolve("--line", css);
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, width, height);
    g.lineCap = "round";
    g.lineWidth = Math.max(2, step * 0.55);
    peaks.forEach((p, i) => {
      const rise = Math.min(1, Math.max(0, grown * 2 - i / BARS)), h = Math.max(3, p * rise * (height - 8));
      g.strokeStyle = (i + 0.5) / BARS <= done ? ink : rest;
      g.beginPath();
      g.moveTo((i + 0.5) * step, (height - h) / 2);
      g.lineTo((i + 0.5) * step, (height + h) / 2);
      g.stroke();
    });
    time.textContent = seconds ? `${clock(audio.currentTime)} / ${clock(seconds)}` : "";
    canvas.setAttribute("aria-valuemax", Math.round(seconds));
    canvas.setAttribute("aria-valuenow", Math.round(audio.currentTime));
  };
  const resolve = (name) => { canvas.style.color = `var(${name})`; return getComputedStyle(canvas).color; };
  const tick = () => { draw(); if (!audio.paused) requestAnimationFrame(tick); };
  const load = async () => {
    if (seconds) return;
    try { ({ peaks, seconds } = await shape(url)); } catch { return; }  // the flat line stays; playing still works
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { draw(); return; }
    const began = performance.now();
    const grow = (now) => { grown = Math.min(1, (now - began) / 700); draw(); if (grown < 1) requestAnimationFrame(grow); };
    requestAnimationFrame(grow);
  };
  const seek = (event) => {
    if (!seconds) return;
    const frame = canvas.getBoundingClientRect();
    audio.currentTime = Math.min(1, Math.max(0, (event.clientX - frame.left) / frame.width)) * seconds;
    draw();
  };
  go.onclick = async () => {
    if (!audio.paused) { audio.pause(); return; }
    if (playing && playing !== audio) playing.pause();
    playing = audio;
    load();
    await audio.play();
  };
  audio.onplay = () => { face(); tick(); };
  audio.onpause = audio.onended = () => { face(); draw(); };
  audio.ondurationchange = () => { if (!seconds && Number.isFinite(audio.duration)) seconds = audio.duration; };
  canvas.onpointerdown = (event) => { canvas.setPointerCapture(event.pointerId); seek(event); };
  canvas.onpointermove = (event) => { if (event.buttons) seek(event); };
  canvas.onkeydown = (event) => {
    const move = { ArrowRight: 2, ArrowLeft: -2 }[event.key];
    if (move) { audio.currentTime = Math.max(0, audio.currentTime + move); draw(); event.preventDefault(); }
    if (event.key === " ") { go.click(); event.preventDefault(); }
  };
  new ResizeObserver(draw).observe(canvas);
  face();
  box.append(go, canvas, time, save);
  if (eager) load();
  return box;
}
