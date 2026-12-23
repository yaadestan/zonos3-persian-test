import { EXAMPLES, LANGUAGES, QUESTIONS, RICH, STRINGS, TAGS } from "./strings.js";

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
  const waiting = plan?.mode === "local" && download && !download.ready;
  return waiting ? `${t("quota")} ${t("quotaLocal")} ${download.done_gb} / ${download.total_gb} GB` : t("quota");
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
const player = (answer) => [el("audio", { controls: true, src: answer.url }), el("small", { dir: "auto" }, `${t("savedAs")}${answer.file}`)];

// A button that runs `work(output)` with a clock, and shows its error.
function runner(key, output, work) {
  const button = el("button", { type: "button" }, t(key));
  button.onclick = async () => {
    const began = Date.now();
    const clock = el("p", { className: "hint", role: "status" });
    const tick = () => {
      const elapsed = Math.round((Date.now() - began) / 1000);
      clock.textContent = `${t("working")} ${elapsed} ${t("seconds")}${elapsed > 5 ? ". " + t("coldStart") : ""}`;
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
  const button = el("button", { type: "button", className: "quiet" }, t("record"));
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
      button.textContent = t("record");
    };
    recorder.start();
    button.textContent = t("stop");
  };
  return {
    node: el("div", { className: "row" }, el("label", {}, t("file"), file), list && field("sample", list), button, audio),
    set: (value) => { file.value = ""; if (list) list.value = ""; show(value); },
    get: async () => blob ? toBase64(blob) : list?.value ? (await api(`/api/voices/${list.value}`)).data : null,
  };
}
const required = async (source) => { const data = await source.get(); if (!data) throw new Error(t("noAudio")); return data; };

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
const TABS = {
  speak() {
    const text = area(EXAMPLES[0][0]), level = levelSelect(), description = el("input", { dir: "auto", placeholder: t("descriptionHint") });
    const source = audioSource(true), transcript = el("input", { dir: "auto" }), more = advanced();
    const takes = select([1, 2, 3, 4, 5].map((n) => [n, n]), 1);
    const preview = resultBox(), output = resultBox();
    const need = () => { if (!text.value.trim()) throw new Error(t("noText")); };
    return [
      el("div", { className: "chips", "aria-label": t("examples") }, ...EXAMPLES.map(([sample, voice, settings, name]) =>
        el("button", { type: "button", dir: "auto", onclick: () => { text.value = sample; description.value = voice; more.set(settings); } }, name ?? sample.slice(0, 32) + "…"))),
      field("text", text),
      el("div", { className: "chips", dir: "ltr", "aria-label": t("tags") }, ...TAGS.map((tag) =>
        el("button", { type: "button", onclick: () => insert(text, tag) }, tag))),
      el("div", { className: "row" }, field("level", level, t("levelHint"))),
      el("div", {}, (() => {
        const button = runner("preview", preview, async () => {
          need();
          const { text: ready } = await api("/api/prepare", { text: text.value, level: level.value });
          return [el("p", { className: "spoken", dir: "auto" }, ready),
            el("div", {}, el("button", { type: "button", className: "quiet", onclick: () => { text.value = ready; level.value = "off"; preview.hidden = true; text.focus(); } }, t("useIt")))];
        });
        button.className = "quiet";
        return button;
      })()),
      preview,
      field("description", description),
      el("fieldset", {}, el("legend", {}, t("voice")), el("small", {}, t("voiceHint")), source.node, field("transcriptOf", transcript)),
      field("takes", takes, t("takesHint")), more.node,
      el("div", {}, runner("make", output, async (box) => {
        need();
        const data = await source.get(), options = more.get(), count = Number(takes.value), made = [], written = text.value;
        const first = options.seed ?? Math.floor(Math.random() * 1e6);
        const card = (take) => el("div", { className: "result" }, ...player(take),
          take.heard ? el("p", { dir: "auto" }, el("strong", {}, `${Math.round(take.heard.similarity * 100)}% `), take.heard.text) : null,
          el("small", { dir: "ltr" }, `seed ${take.seed}`),
          el("div", {}, el("button", { type: "button", className: "quiet", onclick: async (event) => {
            source.set(await (await fetch(take.url)).blob());
            transcript.value = take.text.replace(/\[[^\]]*\]/g, " ").replace(/\s+/g, " ").trim();
            event.target.textContent = t("kept2");
          } }, t("keepVoice"))));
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
        return [...made.map(card), problem, el("small", {}, t("sent")), el("p", { className: "spoken", dir: "auto" }, made[0].text)].filter(Boolean);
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
      el("h2", {}, t("turns")), turns,
      el("div", {}, el("button", { type: "button", className: "quiet", onclick: () => add(1 + turns.children.length % 2, "") }, t("addTurn"))),
      field("level", level), more.node,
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
      lead("labLead"), field("text", text),
      el("fieldset", {}, el("legend", {}, t("level")), el("div", { className: "row" }, ...levels.map((x) => x.label))),
      el("fieldset", {}, el("legend", {}, t("voice")), source.node),
      el("div", {}, runner("compare", output, async (box) => {
        if (!text.value.trim()) throw new Error(t("noText"));
        const data = await source.get(), body = el("tbody");
        box.append(el("table", {}, el("thead", {}, el("tr", {}, ...["level", "audio", "match"].map((k) => el("th", {}, t(k))))), body));
        for (const { l } of levels.filter((x) => x.box.checked)) {
          const speech = await api("/api/speech", { text: text.value, level: l, seed: 7, clips: data ? [{ data }] : [] });
          const cell = el("td", {}, "…");
          body.append(el("tr", {}, el("td", {}, t(l)), el("td", {}, el("audio", { controls: true, src: speech.url }), el("p", { dir: "auto" }, speech.text)), cell));
          const audio = await toBase64(await (await fetch(speech.url)).blob());
          const heard = await api("/api/transcribe", { audio, expected: text.value });
          cell.replaceChildren(el("strong", {}, `${Math.round(heard.similarity * 100)}%`), el("p", { dir: "auto" }, heard.text));
        }
      })),
      output,
    ];
  },

  transcribe() {
    const source = audioSource(), style = select(["plain", "speakers", "withPauses", "rich"].map((s) => [s, t(s)])), custom = el("input", { dir: "auto" }), output = resultBox();
    return [
      el("fieldset", {}, el("legend", {}, t("audio")), source.node), field("style", style), field("instructions", custom),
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
      el("fieldset", {}, el("legend", {}, t("audio")), source.node), field("target", language),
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
      field("question", question),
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
      lead("soundLead"), field("text", prompt), field("duration", seconds),
      el("div", {}, runner("make", output, async () => player(await api("/api/sound", { prompt: prompt.value, seconds: Number(seconds.value) })))), output,
      el("fieldset", {}, el("legend", {}, t("keepGoing")), source.node,
        el("div", {}, runner("keepGoing", more, async () => player(await api("/api/continue", { audio: await required(source), seconds: Number(seconds.value) })))), more),
    ];
  },

  lexicon() {
    const text = area(), output = resultBox();
    text.placeholder = "هوش‌واره = هوشواره\nZyphra = زایفرا";
    api("/api/lexicon").then((words) => { text.value = Object.entries(words).map((w) => w.join(" = ")).join("\n"); });
    return [lead("lexiconLead"), field("lexicon", text), el("div", {}, runner("save", output, async () => {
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
    const token = secret(state.has_hf_token), key = secret(state.has_server_key), url = el("input", { value: state.server_url, dir: "ltr" });
    const output = resultBox(), recent = el("section");
    api("/api/outputs").then(({ files }) => recent.append(...files.slice(0, 10).map((f) => el("div", { className: "result" }, el("small", { dir: "ltr" }, f.file), el("audio", { controls: true, src: f.url, preload: "none" })))));
    return [
      machine(), autoLabel, field("backend", backend), field("hfToken", token, t("hfHint")),
      field("serverUrl", url), field("serverKey", key),
      el("div", {}, runner("save", output, async () => {
        const body = { backend: backend.value, server_url: url.value, auto_download: auto.checked ? "on" : "off" };
        if (token.value) body.hf_token = token.value.trim();
        if (key.value) body.server_key = key.value.trim();
        state = await api("/api/settings", body);
        token.value = key.value = "";
        status();
        drawn.delete("sound");
        return [el("p", {}, t("saved"))];
      })), output,
      el("div", {}, runner("benchmark", bench, async () => {
        const { report, repo, url } = await api("/api/benchmark", {});
        const rows = Object.entries(report.results).map(([k, r]) => el("tr", {}, el("td", {}, k), el("td", {}, String(r.rtf)), el("td", {}, `${Math.round(r.match * 100)}%`)));
        const head = el("tr", {}, el("th", {}, ""), el("th", {}, t("rtf")), el("th", {}, t("match")));
        const share = el("button", { type: "button", onclick: () => window.open(url, "_blank", "noopener") }, t("share"));
        return [el("table", {}, head, ...rows), el("pre", { dir: "ltr" }, JSON.stringify(report, null, 1)),
          url ? el("div", {}, share) : null, el("small", {}, t(url ? "shareHint" : repo ? "shareLocal" : "shareRepo"))].filter(Boolean);
      })), bench,
      el("h2", {}, t("recent")), el("small", { dir: "ltr" }, state.outputs ?? ""), recent,
    ];
  },
};

// ------------------------------------------------------------------------------------------------------------ page
const drawn = new Map();  // tab name -> its section, kept so that switching tabs loses nothing
const main = document.getElementById("main"), tabs = document.getElementById("tabs");

function open(name) {
  if (!TABS[name]) name = "speak";
  if (!drawn.has(name) || name === "settings") drawn.set(name, el("section", { role: "tabpanel" }, ...TABS[name]()));
  main.replaceChildren(drawn.get(name));
  for (const tab of tabs.children) tab.setAttribute("aria-selected", String(tab.dataset.name === name));
  history.replaceState(null, "", `#${name}`);
}

function status() {
  document.getElementById("status").textContent =
    t(state.backend ?? "space") + (state.backend === "space" && !state.has_hf_token ? ` (${t("needToken")})` : "");
}

function draw() {
  document.documentElement.lang = english ? "en" : "fa";
  document.documentElement.dir = english ? "ltr" : "rtl";
  document.querySelector("h1").textContent = t("title");
  const toggle = document.getElementById("language");
  toggle.textContent = english ? "فارسی" : "English";
  toggle.onclick = () => { english = !english; localStorage.setItem("language", english ? "en" : "fa"); draw(); };
  tabs.replaceChildren(...Object.keys(TABS).map((name) => {
    const tab = el("button", { type: "button", role: "tab", onclick: () => open(name) }, t(name));
    tab.dataset.name = name;
    return tab;
  }));
  drawn.clear();
  status();
  open(location.hash.slice(1));
}

try { state = await api("/api/state"); } catch { /* the status line and the requests show it */ }
draw();
api("/api/voices").then((answer) => {
  voices = answer.voices;
  // Tabs with a list of voices are drawn again only if nothing was typed yet.
  if (!document.activeElement || document.activeElement === document.body) { drawn.clear(); open(location.hash.slice(1)); }
}).catch(() => {});
