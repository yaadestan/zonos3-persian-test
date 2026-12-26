// Line icons (24 px grid) and the drawings of the opening scene.
const ICONS = {
  speak: "M4 10v4M8 7v10M12 4v16M16 8v8M20 10.5v3",
  dialogue: "M4 5h10a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2H9l-4 3v-3H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM18.500 9H20a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1v3l-4-3h-4a1 1 0 0 1-1-1",
  lab: "M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3M7.500 15h9",
  transcribe: "M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h4",
  translate: "M3 6h10M8 4v2M11 6c-1 4-4 7-7 8M5.500 9c1 2 3 4 6 5M12 20l4.500-10L21 20M13.500 17h6",
  chat: "M12 4a8 7.500 0 1 1-4 14l-4 2 1-4.500A7.500 7.500 0 0 1 12 4zM10 10a2 2 0 1 1 2.500 2c-.4.2-.5.500-.5 1M12 15.500v.1",
  sound: "M9 18V6l10-2v12M9 18a2.500 2.500 0 1 1-5 0 2.500 2.500 0 0 1 5 0zM19 16a2.500 2.500 0 1 1-5 0 2.500 2.500 0 0 1 5 0z",
  lexicon: "M5 4h12a2 2 0 0 1 2 2v14H7a2 2 0 0 1-2-2zM5 18a2 2 0 0 1 2-2h12M10 7l3-1M9.500 12h5",
  settings: "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4",
  key: "M12 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0zM12 12h9M17.500 12v4M21 12v3",
  play: "M8 5l11 7-11 7z", pause: "M8 5v14M16 5v14", download: "M12 4v11M7.500 11l4.500 4.500 4.500-4.500M5 20h14",
  record: "M12 3a3 3 0 0 1 3 3v5a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3zM6 11a6 6 0 0 0 12 0M12 17v4", stop: "M7 7h10v10H7z",
  preview: "M4 20l1-4L16 5l3 3L8 19zM14 7l3 3", share: "M12 15V4M8 8l4-4 4 4M5 13v6h14v-6", keepVoice: "M7 4h10v16l-5-4-5 4z",
};
const alias = { versus: "lab", story: "dialogue", storyMake: "speak", tokenSave: "key", make: "speak", compare: "lab", doTranscribe: "transcribe", doTranslate: "translate", ask: "chat", benchmark: "settings", keepGoing: "sound" };

export function icon(name, size = 20) {
  const path = ICONS[name] ?? ICONS[alias[name]];
  if (!path) return null;
  const box = document.createElement("span");
  box.className = "icon";
  box.innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;
  return box;
}

// Six drawings on a 200 x 200 grid, coloured by the page's variables.
const DRAWINGS = {
  flower: `<path d="M100 190V104" stroke="var(--leaf)" stroke-width="9"/><path d="M100 160c-34 4-48-14-52-32 28-2 48 8 52 32zM100 142c30 2 44-12 50-30-26-2-46 6-50 30z" fill="var(--leaf)"/>
    <path d="M100 112c-38 0-52-26-46-58 14 2 22 8 26 16 2-18 10-32 20-42 10 10 18 24 20 42 4-8 12-14 26-16 6 32-8 58-46 58z" fill="var(--rose)"/><path d="M100 112c-16-12-18-32 0-52 18 20 16 40 0 52z" fill="var(--rose-deep)"/>`,
  mud: `<path d="M22 172c6-22 26-26 36-24 6-22 28-32 48-26 14-14 44-10 50 14 18 0 26 18 24 36z" fill="var(--clay)"/><path d="M22 172c30-14 124-16 158 0z" fill="var(--clay-deep)"/>
    <path d="M72 66c0 12-9 18-9 27a9 9 0 0 0 18 0c0-9-9-15-9-27zM122 40c0 14-11 21-11 32a11 11 0 0 0 22 0c0-11-11-18-11-32z" fill="var(--sky)"/><path d="M66 142c10-8 22-8 30-2M112 136c10-6 22-4 28 4" stroke="var(--clay-deep)" stroke-width="6"/>`,
  sun: `<g stroke="var(--saffron)" stroke-width="10"><path d="M100 18v22M100 160v22M18 100h22M160 100h22M42 42l16 16M142 142l16 16M42 158l16-16M142 58l16-16"/></g><circle cx="100" cy="100" r="44" fill="var(--saffron)"/>
    <path d="M84 96v4M116 96v4M82 112c8 12 28 12 36 0" stroke="var(--night)" stroke-width="6"/>`,
  stamp: `<path d="M82 32a18 18 0 0 1 36 0c0 20-8 30-8 52h-20c0-22-8-32-8-52z" fill="var(--rose)"/><path d="M54 84h92a10 10 0 0 1 10 10v26H44V94a10 10 0 0 1 10-10z" fill="var(--rose-deep)"/>
    <path d="M44 128h112" stroke="var(--rose)" stroke-width="10"/><path d="M52 166c8-8 16 8 24 0s16 8 24 0 16 8 24 0 16 8 24 0" stroke="var(--saffron)" stroke-width="7"/>`,
  feather: `<path d="M48 172C52 92 96 36 164 26c4 62-32 116-98 124z" fill="var(--sky)"/><path d="M40 186C62 130 98 84 146 46" stroke="var(--night)" stroke-width="6"/><path d="M84 118l-14-26M106 94l-10-30M80 124l34 2M102 98l36-2" stroke="var(--night)" stroke-width="5"/>`,
  full: `<path d="M52 40h96l-10 136H62z" fill="var(--glass)"/><path d="M55 56c12-10 22 8 34 0s22 8 34 0 14 2 21 0l-9 113H64z" fill="var(--rose)"/><path d="M52 40h96l-10 136H62z" stroke="var(--on-night)" stroke-width="6"/>
    <path d="M44 62c-8 14-8 20-2 24 8-2 8-12 2-24z" fill="var(--rose)"/><circle cx="86" cy="96" r="6" fill="var(--on-night)"/><circle cx="112" cy="128" r="5" fill="var(--on-night)"/>`,
};
export function drawing(name) {
  const box = document.createElement("div");
  box.className = "drawing";
  box.innerHTML = `<svg viewBox="0 0 200 200" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${DRAWINGS[name]}</svg>`;
  return box;
}

// The vowel marks, drawn so that they can fall into place.
const MARKS = { a: "M4 18L36 6", e: "M4 18L36 6", o: "M30 12a7 7 0 1 0-9 7c8 1 10-3 9-7zM30 12c3 12-8 22-24 22" };
export function vowel(name) {
  const box = document.createElement("span");
  box.className = `vowel vowel-${name}`;
  box.innerHTML = `<svg viewBox="0 0 40 40" fill="none" stroke="currentColor" stroke-width="6.500" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${MARKS[name]}"/></svg>`;
  return box;
}
