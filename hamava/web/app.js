import { EXAMPLES, LANGUAGES, QUESTIONS, RICH, STRINGS, TAG_GROUPS, TAGS } from "./strings.js";
import { drawing, icon, vowel } from "./icons.js";
import { soundPlayer } from "./player.js";

let english = localStorage.getItem("language") === "en";
let state = {}, voices = [];
const t = (key) => STRINGS[key][english ? 1 : 0];

// --------------------------------------------------------------------------------------------------------- helpers
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on") || key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function api(path, body, method = body ? "POST" : "GET") {
  let response;
  try {
    response = await fetch(path, { method, headers: { "Content-Type": "application/json" }, body: body && JSON.stringify(body) });
  } catch { throw new Error(t("offline")); }
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = answer.error ?? answer.detail?.[0]?.msg ?? `HTTP ${response.status}`;
    throw new Error(/ZeroGPU|GPU quota/i.test(message) ? await quotaMessage() : message);
  }
  return answer;
}

async function quotaMessage() {
  const { plan, download } = await api("/api/state").catch(() => ({}));
  await readQuota();
  const spent = ["runs", "seconds"].map((k) => quota[k]).find((q) => q && q.left < 1 && q.resets);
  const quotaText = spent ? `${t("quotaSpent")} ${resetTime(spent.resets)}.` : t("quota");
  const waiting = plan?.mode === "local" && download && !download.ready;
  return waiting ? `${quotaText} ${t("quotaLocal")} ${download.done_gb} / ${download.total_gb} GB` : quotaText;
}

const field = (key, input, hint) => el("label", {}, t(key), input, hint ? el("small", {}, hint) : null);
const area = (value = "") => el("textarea", { value, dir: "auto" });
const select = (options, value) => {
  const node = el("select", {}, ...options.map(([v, text]) => el("option", { value: v }, text)));
  if (value !== undefined) node.value = value;
  return node;
};
const number = (min, max, step, placeholder) => el("input", { type: "number", min, max, step, placeholder });
const check = (key) => { const box = el("input", { type: "checkbox" }); return [box, el("label", { className: "check" }, box, t(key))]; };
const levelSelect = () => select(["off", "normalize", "ezafe", "smart", "full"].map((l) => [l, t(l)]), "smart");
const lead = (key) => el("p", { className: "lead" }, t(key));
const listen = (url, eager) => soundPlayer(url, { play: t("play"), pause: t("pause"), seek: t("seek"), download: t("download") }, eager);
const player = (answer) => [listen(answer.url), el("small", { dir: "auto" }, `${t("savedAs")}${answer.file}`)];
const bars = () => el("span", { className: "bars", ariaHidden: "true" }, ...Array.from({ length: 6 }, () => el("i")));
const sheet = (key, sign, ...children) => el("div", { className: "sheet" }, el("h3", {}, icon(sign, 22), t(key)), ...children);

// The same letters with two vowels: [letters, mark, where it stands, reading, meaning, drawing].
const READINGS = [
  [["گل", "o", "گُل", ["گل باغچه", "flower"], "flower"], ["گل", "e", "گِل", ["خاک خیس", "mud"], "mud"]],
  [["مهر", "e", "مِهر", ["خورشید", "sun"], "sun"], ["مهر", "o", "مُهر", ["نقش روی کاغذ", "stamp"], "stamp"]],
  [["پر", "a", "پَر", ["پرِ پرنده", "feather"], "feather"], ["پر", "o", "پُر", ["لبریز", "full"], "full"]],
];
const PLACES = {  // of the mark over or under the first letter, in em from the word's right edge and top
  "گُل": [0.2, 0.02], "گِل": [0.18, 1.06], "مِهر": [0.1, 1.02], "مُهر": [0.06, 0.28], "پَر": [0.04, 0.36], "پُر": [0.02, 0.36],
};
function hero() {
  const glyph = el("div", { className: "glyph", dir: "rtl", ariaHidden: "true" }), art = el("div", { role: "img" });
  const all = READINGS.flat(), buttons = [];
  const show = (one) => {
    const [letters, mark, reading, meaning, picture] = one, sign = vowel(mark), word = el("span", {}, letters);
    [sign.style.right, sign.style.top] = PLACES[reading].map((v) => `${v}em`);
    word.style.position = "relative";
    word.append(sign);
    glyph.replaceChildren(word);
    art.replaceChildren(drawing(picture));
    art.ariaLabel = meaning[english ? 1 : 0];
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(all[i] === one)));
  };
  const pairs = READINGS.map((pair) => el("div", {}, ...pair.map((one) => {
    const button = el("button", { type: "button", title: one[3][english ? 1 : 0], onclick: () => { clearTimeout(turn); show(one); } }, one[2]);
    buttons.push(button);
    return button;
  })));
  show(all[0]);
  const turn = setTimeout(() => show(all[1]), 2400);  // once, to show what a mark does
  return el("div", { className: "hero" }, el("div", { className: "say" }, el("h2", {}, t("heroTitle")), el("p", {}, t("heroText")), el("div", { className: "pairs" }, ...pairs)), glyph, art);
}

// A button that runs `work(output)` with a clock, and shows its error.
function runner(key, output, work) {
  const button = el("button", { type: "button", className: key === "make" ? "big" : "" }, icon(key), t(key));
  button.onclick = async () => {
    const began = Date.now();
    const text = el("span", { role: "status" }), clock = el("div", { className: "working" }, bars(), text);
    const tick = () => {
      const elapsed = Math.round((Date.now() - began) / 1000);
      text.textContent = `${t("working")} ${elapsed} ${t("seconds")}${elapsed > 5 ? ". " + t("coldStart") : ""}`;
    };
    tick();
    const timer = setInterval(tick, 1000);
    button.disabled = true;
    output.replaceChildren(clock);
    output.hidden = false;
    try {
      const shown = await work(output);
      if (shown) output.replaceChildren(...shown);
    } catch (error) {
      output.replaceChildren(el("p", { className: "error", role: "alert", dir: "auto" }, error.message));
    } finally {
      clearInterval(timer);
      clock.remove();
      button.disabled = false;
      if (state.backend === "space" && state.has_hf_token && !["preview", "save", "tokenSave"].includes(key)) readQuota();
    }
  };
  return button;
}
const resultBox = () => el("div", { className: "result", hidden: true });

const toBase64 = (blob) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(",") + 1));
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(blob);
});

// File, microphone or (with `samples`) one of the published voices. `get()` gives base64 or null.
function audioSource(samples = false) {
  let blob = null;
  const audio = el("audio", { controls: true, hidden: true });
  const file = el("input", { type: "file", accept: "audio/*,video/*", "aria-label": t("file") });
  const list = samples && voices.length
    ? select([["", t("none")], ...voices.map((v) => [v.id, `${v.name} (${v.group}, ${v.description})`])]) : null;
  const show = (value) => {
    blob = value;
    audio.hidden = !value;
    if (value) audio.src = URL.createObjectURL(value);
  };
  file.onchange = () => { show(file.files[0] ?? null); if (list) list.value = ""; };
  if (list) list.onchange = () => { file.value = ""; show(null); };
  let recorder = null;
  const face = (sign) => button.replaceChildren(icon(sign), t(sign));
  const button = el("button", { type: "button", className: "quiet" });
  face("record");
  button.onclick = async () => {
    if (recorder) { recorder.stop(); return; }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch { button.textContent = t("micFailed"); return; }
    const pieces = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (event) => pieces.push(event.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      show(new Blob(pieces, { type: recorder.mimeType }));
      recorder = null;
      file.value = "";
      if (list) list.value = "";
      face("record");
      button.classList.remove("recording");
    };
    recorder.start();
    face("stop");
    button.classList.add("recording");
  };
  return {
    node: el("div", { className: "row" }, el("label", {}, t("file"), file), list && field("sample", list), button, audio),
    set: (value) => { file.value = ""; if (list) list.value = ""; show(value); },
    get: async () => blob ? toBase64(blob) : list?.value ? (await api(`/api/voices/${list.value}`)).data : null,
  };
}
const required = async (source) => { const data = await source.get(); if (!data) throw new Error(t("noAudio")); return data; };

// The final text as words to press. `use(text)` receives the whole text after each correction.
function wordEditor({ pieces }, use) {
  const line = el("p", { className: "spoken words", dir: "auto" }), panel = el("div", { className: "fix", hidden: true });
  const note = el("small", { role: "status" }, t("fixHint"));
  const withEzafe = (base, wanted) => !wanted ? base : /ه$/.test(base) ? base + "\u200cی" : base + "\u0650";
  const draw = () => line.replaceChildren(...pieces.map((piece) => piece.bare === undefined ? piece.text : word(piece)));
  function word(piece) {
    const button = el("button", { type: "button", className: piece.changed ? "word changed" : "word", onclick: () => open(piece) }, piece.text);
    button.dataset.bare = piece.text.replace(/[\u064b-\u0652]/g, "");
    return button;
  }

  function open(piece) {
    const input = el("input", { dir: "rtl", value: piece.base }), [ezafe, ezafeLabel] = check("fixEzafe");
    ezafe.checked = piece.ezafe;
    const change = (one, base) => Object.assign(one, { base, text: withEzafe(base, one.ezafe), changed: true });
    const finish = (message) => {
      draw();
      use(pieces.map((p) => p.text).join(""));
      panel.hidden = true;
      note.textContent = t(message);
    };
    const mark = (sign) => el("button", { type: "button", "aria-label": `${t("marks")} ${sign}`, onclick: () => {
      input.setRangeText(sign, input.selectionStart, input.selectionEnd, "end");
      input.focus();
    } }, "ـ" + sign);
    const always = el("button", { type: "button", className: "quiet", onclick: async () => {
      const base = input.value.trim();
      if (!base) return;
      try {
        await api("/api/lexicon", { ...await api("/api/lexicon"), [piece.bare]: base }, "PUT");
      } catch (error) { note.textContent = error.message; return; }
      piece.ezafe = ezafe.checked;
      pieces.filter((p) => p.bare === piece.bare).forEach((p) => change(p, base));
      drawn.delete("lexicon");
      finish("fixedAlways");
    } }, t("fixAlways"));
    panel.replaceChildren(
      el("strong", {}, `${t("fixWord")}: ${piece.bare}`),
      piece.choices.length ? el("div", { className: "chips", "aria-label": t("fixChoices") }, ...piece.choices.map((choice) =>
        el("button", { type: "button", className: "reading", onclick: () => { input.value = choice; } }, choice))) : "",
      field("fixWrite", input),
      el("div", { className: "chips marks", "aria-label": t("marks") }, ...["\u064e", "\u0650", "\u064f", "\u0651", "\u0652"].map(mark)),
      ezafeLabel,
      el("div", { className: "row" }, el("button", { type: "button", onclick: () => {
        if (!input.value.trim()) return;
        piece.ezafe = ezafe.checked;
        change(piece, input.value.trim());
        finish("fixed");
      } }, t("fixHere")), always, el("button", { type: "button", className: "quiet", onclick: () => { panel.hidden = true; } }, t("close"))));
    panel.hidden = false;
    input.focus();
  }
  draw();
  return [line, note, panel];
}

function advanced() {
  const inputs = {
    seed: number(0, 2 ** 31, 1, t("random")), temperature: number(0, 5, 0.05, "0.75"), top_p: number(0.01, 1, 0.01, "0.69"),
    top_k: number(1, 1000, 1, "80"), repetition_penalty: number(1, 10, 0.1, "2.4"),
    reference_cfg: number(1, 5, 0.1, "1"), instruction_cfg: number(1, 5, 0.1, "1"), tag_cfg: number(1, 5, 0.1, "1"),
  };
  const [pauses, pausesLabel] = check("pauses");
  return {
    node: el("details", {}, el("summary", {}, t("advanced")), el("div", {},
      el("div", { className: "row" }, ...Object.entries(inputs).map(([key, input]) => field(key, input))), pausesLabel)),
    pausesOn: () => { pauses.checked = true; },
    set: (values = {}) => {
      pauses.checked = Boolean(values.pauses);
      for (const [key, input] of Object.entries(inputs)) input.value = values[key] ?? "";
    },
    get: () => ({
      pauses: pauses.checked,
      ...Object.fromEntries(Object.entries(inputs).filter(([, i]) => i.value !== "").map(([k, i]) => [k, Number(i.value)])),
    }),
  };
}

function insert(textarea, tag) {
  textarea.setRangeText(tag + " ", textarea.selectionStart, textarea.selectionEnd, "end");
  textarea.focus();
}

// The hardware, the mode that fits it and the model's download, kept up to date while it is on the page.
function machine() {
  const box = el("div", { className: "result" });
  const show = () => {
    const { hardware: h, plan, download: d } = state;
    if (!h) return;
    const gpus = h.gpus.map((g) => `${g.name} (${g.vram_gb} GB)`).join(", ") || t("noGpu");
    const parts = [el("strong", {}, t("hardware")), el("p", { dir: "ltr" }, `${h.cpu} · ${h.ram_gb} GB RAM · ${gpus} · ${h.os}`), el("p", {}, t(plan.reason))];
    if (plan.command) parts.push(el("pre", { dir: "ltr" }, plan.command));
    if (d.ready) parts.push(el("p", {}, t("ready")));
    else if (plan.mode === "local") {
      parts.push(el("label", {}, `${t("downloading")}: ${d.done_gb} / ${d.total_gb} GB`, el("progress", { max: d.total_gb, value: d.done_gb })));
      if (d.message) parts.push(el("small", { dir: "ltr" }, d.message));
    }
    box.replaceChildren(...parts);
  };
  show();
  const timer = setInterval(async () => {
    if (!box.isConnected) { clearInterval(timer); return; }
    try { state = await api("/api/state"); show(); status(); } catch { /* the next one may succeed */ }
  }, 5000);
  return box;
}

// ------------------------------------------------------------------------------------------------------------ tabs
const VOICES = ["narrator", "grandmother", "worried", "wolf"];  // web/voices/*.mp3, all of them synthetic
const STORY = [`راوی: پیرزن داشت برای خودش آواز می‌خوند، که یهو از پشت درخت، یکی پرید بیرون!
گرگ: آهای پیرزن! وایسا ببینم! کجا داری می‌ری؟ من خیلی گشنمه، می‌خوام بخورمت!
مادربزرگ (نگران): وای! آقا گرگه! تو که منو ترسوندی! ببین چقدر لاغرم!
گرگ: راست می‌گی، خیلی لاغری. باشه، برو! ولی زود برگرد!`,
`Narrator: The old woman was singing to herself, when somebody jumped out from behind a tree!
Wolf: Hey, old woman! Where are you going? I am very hungry!
Grandmother (worried): Oh! Mister Wolf! You scared me! Look how thin I am!`];

// Pokka's install button, hidden once it is there.
function pokkaSetup() {
  const setup = resultBox();
  let timer;
  const show = (pokka) => {
    setup.hidden = pokka.ready;
    const install = el("button", { type: "button", onclick: async () => {
      install.disabled = true;
      try { show(await api("/api/pokka/install", {})); } catch (error) { setup.append(el("p", { className: "error", role: "alert" }, error.message)); }
    } }, icon("download"), t("pokkaInstall"));
    setup.replaceChildren(el("p", {}, t(pokka.running ? "pokkaInstalling" : "pokkaMissing")),
      pokka.message ? el("small", { dir: "ltr" }, pokka.message) : "", pokka.running ? bars() : el("div", {}, install));
    clearTimeout(timer);
    if (pokka.running) timer = setTimeout(async () => show(await api("/api/pokka").catch(() => pokka)), 3000);
  };
  api("/api/pokka").then(show).catch(() => {});
  return setup;
}

const TABS = {
  speak() {
    const text = area(EXAMPLES[0][0]), level = levelSelect(), description = el("input", { dir: "auto", placeholder: t("descriptionHint") });
    const source = audioSource(true), transcript = el("input", { dir: "auto" }), more = advanced();
    const takes = select([1, 2, 3, 4, 5].map((n) => [n, n]), 1);
    const preview = resultBox(), output = resultBox();
    const need = () => { if (!text.value.trim()) throw new Error(t("noText")); };
    const addTag = (tag) => { insert(text, tag); if (tag.startsWith("[pause:")) more.pausesOn(); };
    // A corrected text is final: "normalize" adds no ezafe or vowels to it again.
    const correct = (final) => { text.value = final; level.value = "normalize"; };
    return [
      hero(),
      el("div", { className: "chips examples", "aria-label": t("examples") }, ...EXAMPLES.map(([sample, voice, settings, name]) =>
        el("button", { type: "button", dir: "auto", onclick: () => { text.value = sample; level.value = "smart"; description.value = voice; more.set(settings); preview.hidden = true; } }, name ?? sample.slice(0, 32) + "…"))),
      sheet("text", "transcribe", text,
      el("div", { className: "chips", dir: "ltr", "aria-label": t("tags") }, ...TAGS.map((tag) =>
        el("button", { type: "button", onclick: () => addTag(tag) }, tag))),
      el("details", {}, el("summary", {}, t("moreTags")), el("div", {}, el("small", {}, t("tagsHint")),
        ...TAG_GROUPS.map(([title, ...tags]) => el("div", {}, el("strong", {}, title[english ? 1 : 0]),
          el("div", { className: "chips" }, ...tags.map(([tag, meaning]) =>
            el("button", { type: "button", onclick: () => addTag(`[${tag}]`) }, english ? "" : `${meaning} `, el("bdi", {}, `[${tag}]`)))))))),
      el("div", { className: "row" }, field("level", level, t("levelHint"))),
      el("div", {}, (() => {
        const button = runner("preview", preview, async () => {
          need();
          const ready = await api("/api/words", { text: text.value, level: level.value });
          return [...wordEditor(ready, correct),
            el("div", {}, el("button", { type: "button", className: "quiet", onclick: () => { correct(ready.pieces.map((p) => p.text).join("")); preview.hidden = true; text.focus(); } }, t("useIt")))];
        });
        button.className = "quiet";
        return button;
      })()),
      preview),
      sheet("voiceTitle", "record", field("description", description),
        el("small", {}, t("voiceHint")), source.node, field("transcriptOf", transcript)),
      sheet("takeTitle", "settings", field("takes", takes, t("takesHint")), more.node),
      el("div", {}, runner("make", output, async (box) => {
        need();
        const data = await source.get(), options = more.get(), count = Number(takes.value), made = [], written = text.value;
        const first = options.seed ?? Math.floor(Math.random() * 1e6);
        const card = (take) => el("div", { className: "result" }, ...player(take),
          take.heard ? el("p", { dir: "auto" }, el("strong", {}, `${Math.round(take.heard.similarity * 100)}% `), take.heard.text) : null,
          el("small", { dir: "ltr" }, `seed ${take.seed}`),
          el("div", {}, el("button", { type: "button", className: "quiet", onclick: async (event) => {
            const pressed = event.currentTarget;
            source.set(await (await fetch(take.url)).blob());
            transcript.value = take.text.replace(/\[[^\]]*\]/g, " ").replace(/\s+/g, " ").trim();
            pressed.replaceChildren(icon("keepVoice"), t("kept2"));
          } }, icon("keepVoice"), t("keepVoice"))));
        for (let i = 0; i < count; i++) {
          let take;
          try {
            take = await api("/api/speech", {
              text: written, level: level.value, description: description.value,
              clips: data ? [{ data, text: transcript.value }] : [], ...options, seed: first + i,
            });
            take.seed = first + i;
            made.push(take);
            box.append(card(take));
            if (count > 1) take.heard = await api("/api/transcribe", { audio: await toBase64(await (await fetch(take.url)).blob()), expected: written });
          } catch (error) {
            if (!made.length) throw error;
            box.append(el("p", { className: "error", dir: "auto" }, error.message));  // keep the takes that worked
            break;
          }
        }
        made.sort((a, b) => (b.heard?.similarity ?? 0) - (a.heard?.similarity ?? 0));
        const problem = box.querySelector(":scope > .error");
        const sent = await api("/api/words", { text: made[0].text, level: "off" });
        return [...made.map(card), problem, el("small", {}, t("sent")), ...wordEditor(sent, correct)].filter(Boolean);
      })),
      output,
    ];
  },

  dialogue() {
    const cast = [1, 2].map((k) => ({
      k, source: audioSource(true),
      description: el("input", { dir: "auto", value: k === 1 ? "A cheerful young woman." : "A calm older man with a deep voice." }),
    }));
    const turns = el("div", { className: "result" }), level = levelSelect(), more = advanced(), output = resultBox();
    const add = (speaker, value) => {
      const row = el("div", { className: "row" }, select(cast.map((c) => [c.k, `${t("speaker")} ${c.k}`]), speaker),
        el("input", { dir: "auto", value, "aria-label": t("text") }),
        el("button", { type: "button", className: "quiet", onclick: () => row.remove() }, t("remove")));
      row.firstChild.style.width = "auto";
      row.children[1].style.flex = "1 1 280px";
      turns.append(row);
    };
    if (english) { add(1, "Did you hear the news?"); add(2, "No, what happened?"); add(1, "[laughs] We won the first prize!"); }
    else { add(1, "خبر را شنیدی؟"); add(2, "نه، چه شده؟"); add(1, "[laughs] جایزهٔ اول را بردیم!"); }
    return [
      lead("dialogueLead"),
      ...cast.map((c) => el("fieldset", {}, el("legend", {}, `${t("speaker")} ${c.k}`), field("description", c.description), c.source.node)),
      el("h3", {}, t("turns")), turns,
      el("div", {}, el("button", { type: "button", className: "quiet", onclick: () => add(1 + turns.children.length % 2, "") }, t("addTurn"))),
      sheet("takeTitle", "settings", field("level", level), more.node),
      el("div", {}, runner("make", output, async () => {
        const lines = [...turns.children].map((r) => [r.children[0].value, r.children[1].value.trim()]).filter(([, line]) => line);
        if (!lines.length) throw new Error(t("noText"));
        const clips = [];
        for (const c of cast) { const data = await c.source.get(); if (data) clips.push({ data, speaker: c.k }); }
        const described = cast.filter((c) => c.description.value.trim() && !clips.some((x) => x.speaker === c.k));
        const answer = await api("/api/speech", {
          text: lines.map(([k, line]) => `[speaker:${k}] ${line}`).join(" "), level: level.value, clips,
          description: described.map((c) => `[speaker:${c.k}] ${c.description.value.trim()}`).join(" "), ...more.get(),
        });
        return [...player(answer), el("p", { className: "spoken", dir: "auto" }, answer.text)];
      })),
      output,
    ];
  },

  lab() {
    const text = area(EXAMPLES[2][0]), source = audioSource(true), output = resultBox();
    const levels = ["off", "ezafe", "smart", "full"].map((l) => { const [box, label] = check(l); box.checked = l !== "smart"; return { l, box, label }; });
    return [
      lead("labLead"), sheet("text", "transcribe", text),
      el("fieldset", {}, el("legend", {}, t("level")), el("div", { className: "row" }, ...levels.map((x) => x.label))),
      el("fieldset", {}, el("legend", {}, t("voice")), source.node),
      el("div", {}, runner("compare", output, async (box) => {
        if (!text.value.trim()) throw new Error(t("noText"));
        const data = await source.get(), body = el("tbody");
        box.append(el("table", {}, el("thead", {}, el("tr", {}, ...["level", "audio", "match"].map((k) => el("th", {}, t(k))))), body));
        for (const { l } of levels.filter((x) => x.box.checked)) {
          const speech = await api("/api/speech", { text: text.value, level: l, seed: 7, clips: data ? [{ data }] : [] });
          const cell = el("td", {}, "…");
          body.append(el("tr", {}, el("td", {}, t(l)), el("td", {}, listen(speech.url), el("p", { dir: "auto" }, speech.text)), cell));
          const audio = await toBase64(await (await fetch(speech.url)).blob());
          const heard = await api("/api/transcribe", { audio, expected: text.value });
          cell.replaceChildren(el("strong", {}, `${Math.round(heard.similarity * 100)}%`), el("p", { dir: "auto" }, heard.text));
        }
      })),
      output,
    ];
  },

  versus() {
    const text = area(EXAMPLES[2][0]), level = levelSelect(), description = el("input", { dir: "auto", placeholder: t("descriptionHint") });
    const source = audioSource(true), output = resultBox(), setup = pokkaSetup();
    const temperature = el("input", { type: "number", min: 0, max: 1, step: 0.05, value: 0.2 });
    const pause = el("input", { type: "number", min: 0, max: 2, step: 0.01, value: 0.11 });
    const seed = el("input", { type: "number", min: 0, max: 2 ** 31, value: 1 });
    return [
      lead("versusLead"), setup, sheet("text", "transcribe", text, field("level", level, t("levelHint"))),
      sheet("voiceTitle", "record", source.node, field("description", description, t("versusDescription"))),
      sheet("pokkaSettings", "settings", el("div", { className: "row" }, field("temperature", temperature), field("pokkaPause", pause), field("seed", seed)), el("small", {}, t("pokkaHint"))),
      el("div", {}, runner("compare", output, async (box) => {
        if (!text.value.trim()) throw new Error(t("noText"));
        const data = await source.get(), body = { text: text.value, level: level.value, seed: Number(seed.value) };
        const models = {
          "ZONOS3-Small": () => api("/api/speech", { ...body, description: description.value, clips: data ? [{ data }] : [] }),
          "Pokka 1.0": () => api("/api/pokka/speech", { ...body, clip: data ?? "", temperature: Number(temperature.value), pause: Number(pause.value) }),
        };
        // Side by side, and one failing does not take the other with it.
        await Promise.all(Object.entries(models).map(async ([name, make]) => {
          const card = el("div", { className: "result" }, el("strong", { dir: "ltr" }, name), bars()), began = Date.now();
          box.append(card);
          try {
            const answer = await make(), spent = answer.elapsed ?? Math.round((Date.now() - began) / 100) / 10;
            card.replaceChildren(el("strong", { dir: "ltr" }, name), ...player(answer), el("small", {}, `${t("madeIn")} ${spent} ${t("seconds")}`), el("p", { className: "spoken", dir: "auto" }, answer.text));
          } catch (error) {
            card.replaceChildren(el("strong", { dir: "ltr" }, name), el("p", { className: "error", role: "alert", dir: "auto" }, error.message));
          }
        }));
      })),
      output,
    ];
  },

  story() {
    const text = area(STORY[english ? 1 : 0]), level = levelSelect(), output = resultBox(), setup = pokkaSetup();
    text.rows = 9;
    level.value = "normalize";  // by ear, the marks that help ZONOS3 spoil words that Pokka knows without them
    const rows = el("div", { className: "result" });
    const add = (name, voice) => {
      const own = audioSource(), names = el("input", { dir: "auto", value: name });
      const pick = select([...VOICES.map((v) => [v, t(v)]), ["", t("ownVoice")]], voice);
      const box = el("div", { className: "row" }, field("characterName", names), field("voiceTitle", pick), own.node,
        el("button", { type: "button", className: "quiet", onclick: () => box.remove() }, t("remove")));
      own.node.hidden = Boolean(voice);
      pick.onchange = () => { own.node.hidden = Boolean(pick.value); };
      box.character = {
        name: () => names.value.trim(),
        clip: async () => pick.value ? toBase64(await (await fetch(`voices/${pick.value}.mp3`)).blob()) : required(own),
      };
      rows.append(box);
    };
    VOICES.forEach((v) => add(t(v), v));
    return [
      lead("storyLead"), setup, sheet("storyText", "transcribe", text, el("small", {}, t("storyTextHint")), field("level", level, t("storyLevel"))),
      sheet("storyCast", "record", rows, el("small", {}, t("storyCastHint")), el("div", {}, el("button", { type: "button", className: "quiet", onclick: () => add("", "") }, t("addCharacter")))),
      el("div", {}, runner("storyMake", output, async () => {
        const cast = [...rows.children].map((row) => row.character), used = new Set();
        const lines = text.value.split("\n").map((line) => line.trim()).filter(Boolean).map((line) => {
          const colon = line.indexOf(":"), name = line.slice(0, Math.max(colon, 0)).trim();
          // "Wolf (angry)" without a voice of its own is read by "Wolf".
          const find = (wanted) => wanted ? cast.findIndex((c) => c.name() === wanted) : -1, own = find(name);
          const who = own >= 0 ? own : find(name.replace(/\s*\([^)]*\)$/, ""));
          used.add(Math.max(who, 0));
          return `[speaker:${Math.max(who, 0) + 1}] ${who < 0 ? line : line.slice(colon + 1).trim()}`;
        });
        if (!lines.length || !cast.length) throw new Error(t("noText"));
        const clips = await Promise.all([...used].map(async (k) => ({ data: await cast[k].clip(), speaker: k + 1 })));
        const answer = await api("/api/pokka/speech", { text: lines.join("\n"), level: level.value, clips, temperature: 0.3 });
        return [...player(answer), el("small", {}, `${t("madeIn")} ${answer.elapsed} ${t("seconds")}`),
          ...answer.text.split("\n").map((line) => el("p", { className: "spoken", dir: "auto" }, line.replace(/^\[speaker:(\d+)\]\s*/, (_, k) => `${cast[k - 1].name()}: `)))];
      })),
      output,
    ];
  },

  transcribe() {
    const source = audioSource(), style = select(["plain", "speakers", "withPauses", "rich"].map((s) => [s, t(s)])), custom = el("input", { dir: "auto" }), output = resultBox();
    return [
      el("fieldset", {}, el("legend", {}, t("audio")), source.node, field("style", style), field("instructions", custom)),
      el("div", {}, runner("doTranscribe", output, async () => {
        const answer = await api("/api/transcribe", {
          audio: await required(source), speaker_labels: style.value === "speakers", pauses: style.value === "withPauses",
          instructions: custom.value || (style.value === "rich" ? RICH : ""),
        });
        return [el("p", { className: "spoken", dir: "auto" }, answer.text)];
      })),
      output,
    ];
  },

  translate() {
    const source = audioSource(), language = el("input", { value: english ? "English" : "Persian", dir: "ltr" }), output = resultBox();
    language.setAttribute("list", "languages");
    return [
      el("fieldset", {}, el("legend", {}, t("audio")), source.node, field("target", language)),
      el("datalist", { id: "languages" }, ...LANGUAGES.map((l) => el("option", { value: l }))),
      el("div", {}, runner("doTranslate", output, async () => {
        const { text } = await api("/api/translate", { audio: await required(source), language: language.value });
        return [el("p", { className: "spoken", dir: "auto" }, text)];
      })),
      output,
    ];
  },

  chat() {
    let messages = [];
    const source = audioSource(), question = area(), log = el("section"), output = resultBox();
    question.style.minHeight = "80px";
    return [
      lead("chatLead"), log, el("fieldset", {}, el("legend", {}, t("audio")), source.node),
      el("div", { className: "chips" }, ...QUESTIONS.map((q) => el("button", { type: "button", onclick: () => { question.value = q[english ? 1 : 0]; } }, q[english ? 1 : 0]))),
      sheet("question", "chat", question),
      el("div", { className: "row" }, runner("ask", output, async () => {
        const asked = question.value.trim(), data = messages.length ? null : await source.get();
        if (!asked && !data) throw new Error(t("noText"));
        const content = [];
        if (data) content.push({ type: "input_audio", input_audio: { data, format: "wav" } });
        if (asked) content.push({ type: "text", text: asked });
        const next = [...messages, { role: "user", content }];
        const { text } = await api("/api/chat", { messages: next });
        messages = [...next, { role: "assistant", content: text }];
        log.append(el("div", { className: "result mine" }, el("p", { dir: "auto" }, asked || t("audio"))), el("div", { className: "result" }, el("p", { dir: "auto" }, text)));
        question.value = "";
        output.hidden = true;
      }), el("button", { type: "button", className: "quiet", onclick: () => { messages = []; log.replaceChildren(); } }, t("reset"))),
      output,
    ];
  },

  sound() {
    if (!state.features?.includes("sound")) return [el("p", { className: "off" }, t("serverOnly"))];
    const prompt = area("Rain falling on a tin roof."), seconds = el("input", { type: "number", min: 1, max: 60, value: 8 });
    const source = audioSource(), output = resultBox(), more = resultBox();
    prompt.style.minHeight = "80px";
    return [
      lead("soundLead"), sheet("text", "transcribe", prompt, field("duration", seconds)),
      el("div", {}, runner("make", output, async () => player(await api("/api/sound", { prompt: prompt.value, seconds: Number(seconds.value) })))), output,
      el("fieldset", {}, el("legend", {}, t("keepGoing")), source.node,
        el("div", {}, runner("keepGoing", more, async () => player(await api("/api/continue", { audio: await required(source), seconds: Number(seconds.value) })))), more),
    ];
  },

  lexicon() {
    const text = area(), output = resultBox();
    text.ariaLabel = t("lexicon");
    text.placeholder = "هوش‌واره = هوشواره\nZyphra = زایفرا";
    api("/api/lexicon").then((words) => { text.value = Object.entries(words).map((w) => w.join(" = ")).join("\n"); });
    return [lead("lexiconLead"), sheet("lexicon", "lexicon", text), el("div", {}, runner("save", output, async () => {
      const words = Object.fromEntries(text.value.split("\n").map((line) => line.split("=")).filter((p) => p.length === 2).map((p) => p.map((s) => s.trim())));
      await api("/api/lexicon", words, "PUT");
      return [el("p", {}, t("saved"))];
    })), output];
  },

  settings() {
    const backend = select(["auto", "local", "space", "server"].map((b) => [b, t(b)]), state.chosen);
    const [auto, autoLabel] = check("autoDownload"), bench = resultBox();
    auto.checked = state.auto_download === "on";
    const secret = (saved) => el("input", { type: "password", autocomplete: "off", dir: "ltr", placeholder: saved ? t("kept") : "" });
    const key = secret(state.has_server_key), url = el("input", { value: state.server_url, dir: "ltr" });
    const output = resultBox(), recent = el("section");
    api("/api/outputs").then(({ files }) => recent.append(...files.slice(0, 10).map((f) => el("div", { className: "result" }, el("small", { dir: "ltr" }, f.file), listen(f.url, false)))));
    return [
      tokenSheet(), machine(), sheet("whereTitle", "settings", field("backend", backend), autoLabel,
      el("div", { className: "row" }, field("serverUrl", url), field("serverKey", key)),
      el("div", {}, runner("save", output, async () => {
        const body = { backend: backend.value, server_url: url.value, auto_download: auto.checked ? "on" : "off" };
        if (key.value) body.server_key = key.value.trim();
        state = await api("/api/settings", body);
        key.value = "";
        status();
        drawn.delete("sound");
        return [el("p", {}, t("saved"))];
      })), output),
      el("div", {}, runner("benchmark", bench, async () => {
        const { report, repo, url } = await api("/api/benchmark", {});
        const rows = Object.entries(report.results).map(([k, r]) => el("tr", {}, el("td", {}, k), el("td", {}, String(r.rtf)), el("td", {}, `${Math.round(r.match * 100)}%`)));
        const head = el("tr", {}, el("th", {}, ""), el("th", {}, t("rtf")), el("th", {}, t("match")));
        const share = el("button", { type: "button", onclick: () => window.open(url, "_blank", "noopener") }, icon("share"), t("share"));
        return [el("table", {}, head, ...rows), el("pre", { dir: "ltr" }, JSON.stringify(report, null, 1)),
          url ? el("div", {}, share) : null, el("small", {}, t(url ? "shareHint" : repo ? "shareLocal" : "shareRepo"))].filter(Boolean);
      })), bench,
      el("h3", {}, t("recent")), el("small", { dir: "ltr" }, state.outputs ?? ""), recent,
    ];
  },
};

// What is left of today's quota on Hugging Face, in the side rail and in the settings.
let quota = null;
const quotaBox = el("div", { className: "quota" });
const figure = (n) => Math.floor(n).toLocaleString(english ? "en" : "fa");
const resetTime = (when) => new Date(when).toLocaleString(english ? "en" : "fa", { weekday: "long", hour: "2-digit", minute: "2-digit" });

function meter(key, { left, total, resets }, short) {
  const amount = `${figure(left)} ${t("of")} ${figure(total)}`;
  return el("label", { className: left < 1 ? "spent" : "" }, `${t(key)}: ${amount}`, el("progress", { max: total || 1, value: left }),
    resets && (!short || left < 1) ? el("small", {}, `${t("quotaBack")} ${resetTime(resets)}`) : null);
}

function showQuota() {
  const rail = document.getElementById("quota"), limits = ["runs", "seconds"].filter((k) => quota?.[k]);
  const scarce = limits.find((k) => quota[k].left < 1) ?? limits[0];  // the rail has room for one
  rail.hidden = !scarce || state.backend !== "space";
  rail.replaceChildren(...(scarce ? [meter(`quota_${scarce}`, quota[scarce], true)] : []));
  const again = el("button", { type: "button", className: "quiet", onclick: async () => { again.disabled = true; await readQuota(); } }, t("quotaRead"));
  quotaBox.hidden = !quota || quota.reason === "noToken";
  if (quotaBox.hidden) return;
  quotaBox.replaceChildren(el("strong", {}, t("quotaTitle")),
    ...(quota?.reason ? [el("p", {}, t(`quota_${quota.reason}`))] : limits.map((k) => meter(`quota_${k}`, quota[k]))), el("div", {}, again));
}

async function readQuota() {
  quota = await api("/api/quota").catch(() => ({ reason: "unknown" }));
  showQuota();
}

// The Hugging Face token: checked with Hugging Face, then kept on this computer.
function tokenSheet() {
  const input = el("input", { type: "password", autocomplete: "off", dir: "ltr", placeholder: "hf_…" }), output = resultBox();
  const now = el("p", { className: "token" }), forget = el("button", { type: "button", className: "quiet" }, t("tokenForget"));
  const show = () => {
    now.textContent = t(state.has_hf_token ? "tokenSet" : "needToken");
    now.classList.toggle("set", state.has_hf_token);
    forget.hidden = !state.has_hf_token;
  };
  const send = async (token) => {
    const answer = await api("/api/token", { token });
    if (answer.check === "refused") throw new Error(t("tokenRefused"));
    state = answer.state;
    input.value = "";
    show();
    status();
    readQuota();
    const kept = answer.check === "removed" && state.has_hf_token;  // another one is in .env
    return [el("p", { dir: "auto" }, kept ? t("tokenElsewhere") : `${t(`token_${answer.check}`)}${answer.account ? ` ${answer.account}` : ""}`)];
  };
  const save = runner("tokenSave", output, () => {
    if (!input.value.trim()) throw new Error(t("tokenEmpty"));
    return send(input.value.trim());
  });
  input.onkeydown = (event) => { if (event.key === "Enter") save.click(); };
  forget.onclick = async () => {
    output.hidden = false;
    try { output.replaceChildren(...await send("")); } catch (error) { output.replaceChildren(el("p", { className: "error", role: "alert" }, error.message)); }
  };
  show();
  return sheet("hfToken", "key", now, field("tokenField", input, t("hfHint")), el("div", { className: "actions" }, save,
    el("a", { className: "link", href: "https://huggingface.co/settings/tokens/new?tokenType=read", target: "_blank", rel: "noopener" }, t("tokenMake")), forget), output, quotaBox);
}

// ------------------------------------------------------------------------------------------------------------ page
const drawn = new Map();  // tab name -> its section, kept so that switching tabs loses nothing
const main = document.getElementById("main"), tabs = document.getElementById("tabs");

function open(name) {
  if (!TABS[name]) name = "speak";
  if (!drawn.has(name) || name === "settings") drawn.set(name, el("section", { role: "tabpanel" },
    name === "speak" ? null : el("header", { className: "head" }, icon(name, 28), el("h2", {}, t(name))), ...TABS[name]()));
  main.replaceChildren(drawn.get(name));
  for (const tab of tabs.children) tab.setAttribute("aria-selected", String(tab.dataset.name === name));
  history.replaceState(null, "", `#${name}`);
}

function status() {
  const missing = state.backend === "space" && !state.has_hf_token;
  document.getElementById("status").replaceChildren(t(state.backend ?? "space"),
    ...(missing ? [el("button", { type: "button", onclick: () => open("settings") }, t("tokenAdd"))] : []));
}

function draw() {
  document.documentElement.lang = english ? "en" : "fa";
  document.documentElement.dir = english ? "ltr" : "rtl";
  document.querySelector("h1 span").textContent = t("title");
  const toggle = document.getElementById("language");
  toggle.textContent = english ? "فارسی" : "English";
  toggle.onclick = () => { english = !english; localStorage.setItem("language", english ? "en" : "fa"); draw(); };
  tabs.replaceChildren(...Object.keys(TABS).map((name) => {
    const tab = el("button", { type: "button", role: "tab", onclick: () => open(name) }, icon(name, 22), t(name));
    tab.dataset.name = name;
    return tab;
  }));
  drawn.clear();
  status();
  showQuota();
  open(location.hash.slice(1));
}

try { state = await api("/api/state"); } catch { /* the status line and the requests show it */ }
draw();
readQuota();
api("/api/voices").then((answer) => {
  voices = answer.voices;
  // Tabs with a list of voices are drawn again only if nothing was typed yet.
  if (!document.activeElement || document.activeElement === document.body) { drawn.clear(); open(location.hash.slice(1)); }
}).catch(() => {});
