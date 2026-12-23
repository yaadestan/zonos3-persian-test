// Every text of the page: [Persian, English].
export const STRINGS = {
  title: ["هم‌آوا", "HamAva"],
  speak: ["متن به گفتار", "Speech"], dialogue: ["گفتگو", "Dialogue"], lab: ["مقایسهٔ اعراب", "Vowel test"],
  transcribe: ["گفتار به متن", "Transcribe"], translate: ["ترجمه", "Translate"], chat: ["پرسش از صدا", "Ask"],
  sound: ["ساخت صدا", "Sounds"], lexicon: ["تلفظ‌ها", "Pronunciations"], settings: ["تنظیمات", "Settings"],

  text: ["متن", "Text"], examples: ["نمونه‌ها", "Examples"], tags: ["افزودن حالت و صدا به متن", "Add a tag to the text"],
  level: ["آماده‌سازی متن فارسی", "Persian text preparation"],
  off: ["بدون تغییر", "As typed"], normalize: ["فقط اعداد و نویسه‌ها", "Numbers and characters"],
  ezafe: ["+ کسرهٔ اضافه", "+ ezafe"], smart: ["+ اعراب کلمات چندخوانشی", "+ vowels of ambiguous words"],
  full: ["اعراب کامل", "All short vowels"],
  levelHint: ["روی متن انگلیسی اثری ندارد. اعرابی که خودتان بگذارید حفظ می‌شود.", "English is not touched. Vowel marks you type are kept."],
  preview: ["پیش‌نمایش متن نهایی", "Preview the final text"], useIt: ["ویرایش همین متن", "Edit this text"],
  description: ["توصیف صدا یا لحن (اختیاری، انگلیسی بهتر است)", "Voice or delivery description (optional)"],
  descriptionHint: ["A calm, low-pitched male narrator in a recording studio", "A calm, low-pitched male narrator in a recording studio"],
  voice: ["صدای مرجع برای تقلید (اختیاری)", "Reference voice to clone (optional)"],
  voiceHint: ["برای فارسی، ۱۰ تا ۳۰ ثانیه صدای تمیز از یک گویندهٔ فارسی‌زبان بهترین نتیجه را می‌دهد. فقط صدایی را بدهید که اجازهٔ استفاده از آن را دارید.", "For Persian, 10 to 30 clean seconds of a Persian speaker work best. Only use voices you have the right to use."],
  transcriptOf: ["متن گفته‌شده در صدای مرجع (اختیاری)", "What the reference says (optional)"],
  advanced: ["تنظیمات پیشرفته", "Advanced"], seed: ["Seed", "Seed"], random: ["تصادفی", "random"],
  temperature: ["Temperature", "Temperature"], top_p: ["Top-p", "Top-p"], top_k: ["Top-k", "Top-k"],
  repetition_penalty: ["جریمهٔ تکرار", "Repetition penalty"],
  reference_cfg: ["شباهت به صدای مرجع", "Reference guidance"], instruction_cfg: ["پیروی از توصیف", "Description guidance"],
  tag_cfg: ["شدت برچسب‌ها", "Tag guidance"], pauses: ["مکث‌های زمان‌دار [pause:x]", "Timed [pause:x] gaps"],
  quota: ["سهمیهٔ رایگان Space رسمی Hugging Face برای امروز تمام شده است. این سهمیه معمولاً ۲۴ ساعت پس از اولین استفاده برمی‌گردد.", "Today's free quota on Hugging Face's public Space is used up. It usually comes back 24 hours after the first use."],
  quotaLocal: ["مدل روی همین کامپیوتر هم اجرا می‌شود و سهمیه نمی‌خواهد، اما دانلودش هنوز تمام نشده است:", "The model also runs on this computer without a quota, but its download is not finished yet:"],
  takes: ["تعداد برداشت", "Takes"],
  takesHint: ["چند نسخه می‌سازد، هرکدام را دوباره به متن تبدیل می‌کند و دقیق‌ترین را اول نشان می‌دهد. برای بیش از یک برداشت، هر برداشت دو درخواست مصرف می‌کند.", "Makes several versions, transcribes each and shows the most accurate first. With more than one, each take uses two requests."],
  keepVoice: ["همین صدا را برای متن‌های بعدی نگه دار", "Keep this voice for the next texts"], kept2: ["این صدا اکنون صدای مرجع است", "This is now the reference voice"],
  make: ["ساخت صدا", "Generate"], working: ["در حال انجام…", "Working…"], seconds: ["ثانیه", "s"],
  coldStart: ["درخواست اول ممکن است تا یک دقیقه طول بکشد.", "The first request can take up to a minute."],
  savedAs: ["ذخیره شد در outputs/", "Saved in outputs/"], sent: ["متن فرستاده‌شده به مدل", "Text sent to the model"],

  dialogueLead: ["برای هر گوینده یک صدا یا توصیف بدهید و نوبت‌ها را به ترتیب بنویسید.", "Give each speaker a voice or a description, then write the turns in order."],
  speaker: ["گویندهٔ", "Speaker"], addTurn: ["نوبت جدید", "Add a turn"], remove: ["حذف", "Remove"], turns: ["نوبت‌ها", "Turns"],

  labLead: ["یک متن با چند سطح آماده‌سازی و seed یکسان خوانده می‌شود، سپس مدل هر صدا را دوباره به متن برمی‌گرداند. درصد، شباهت آن متن به متن اصلی است و کسرهٔ اضافه یا اعراب را نمی‌سنجد؛ برای آن‌ها گوش خودتان معیار است. هر سطح دو درخواست مصرف می‌کند.", "One text is read at several preparation levels with the same seed, then the model transcribes each result. The percentage compares that transcript with the text. It does not measure ezafe or short vowels: judge those by ear. Each level takes two requests."],
  compare: ["مقایسه", "Compare"], heard: ["متن شنیده‌شده", "Heard"], match: ["شباهت", "Match"],

  audio: ["صدا", "Audio"], file: ["انتخاب فایل", "File"], record: ["ضبط با میکروفون", "Record"], stop: ["پایان ضبط", "Stop"],
  sample: ["صداهای نمونه", "Sample voices"], none: ["هیچ‌کدام", "None"],
  style: ["نوع خروجی", "Output"], plain: ["متن ساده", "Plain text"], speakers: ["با تفکیک گوینده", "Speaker labels"],
  withPauses: ["با علامت مکث", "Pause marks"], rich: ["با توصیف لحن و صداها", "With delivery and sounds described"],
  instructions: ["دستور دلخواه (اختیاری)", "Your own instruction (optional)"], doTranscribe: ["تبدیل به متن", "Transcribe"],
  target: ["زبان مقصد", "Target language"], doTranslate: ["ترجمه کن", "Translate"],
  question: ["پرسش", "Question"], ask: ["بپرس", "Ask"], reset: ["گفتگوی تازه", "New chat"],
  chatLead: ["دربارهٔ یک فایل صوتی یا یک متن بپرسید.", "Ask about a recording, or just chat."],
  soundLead: ["صدایی را که می‌خواهید توصیف کنید (انگلیسی بهتر است).", "Describe the sound you want."],
  duration: ["حداکثر مدت (ثانیه)", "Longest duration (s)"], keepGoing: ["ادامهٔ یک صدا", "Continue a recording"],
  serverOnly: ["این بخش فقط با سرور اختصاصی کار می‌کند و Space عمومی آن را ندارد.", "This needs your own zonos3-serve server; the public Space does not offer it."],

  lexiconLead: ["هر خط یک کلمه، با تلفظ درست آن. پیش از ساخت صدا جایگزین می‌شود.", "One word per line with how to say it. Applied before speech is made."],
  save: ["ذخیره", "Save"], saved: ["ذخیره شد", "Saved"],
  auto: ["خودکار: این کامپیوتر اگر مدلش آماده باشد، وگرنه Space", "Automatic: this computer once its model is ready, the Space until then"],
  local: ["این کامپیوتر (کند، بدون اینترنت و سهمیه)", "This computer (slow, no network or quota)"],
  hardware: ["سخت‌افزار شما", "Your hardware"], noGpu: ["بدون کارت NVIDIA", "no NVIDIA GPU"],
  planLocal: ["این سیستم می‌تواند مدل را با خواندن از SSD اجرا کند. حجم دانلود حدود ۴۰ گیگابایت است.", "This computer can run the model by reading it from the SSD. The download is about 40 GB."],
  planServer: ["این کارت موتور رسمی را اجرا می‌کند. این دستور را اجرا و «سرور اختصاصی» را انتخاب کنید:", "This GPU runs the official engine. Run this command, then choose your own server:"],
  planRam: ["برای اجرای محلی دست‌کم ۱۶ گیگابایت RAM لازم است؛ از Space استفاده می‌شود.", "Running it here needs 16 GB of RAM; the Space is used."],
  planDisk: ["برای اجرای محلی حدود ۴۵ گیگابایت فضای خالی لازم است؛ از Space استفاده می‌شود.", "Running it here needs about 45 GB of free disk; the Space is used."],
  planPython: ["برای اجرای محلی Python 3.12 یا تازه‌تر لازم است؛ از Space استفاده می‌شود.", "Running it here needs Python 3.12 or newer; the Space is used."],
  autoDownload: ["دانلود خودکار مدل در پس‌زمینه (با هر اجرا ادامه پیدا می‌کند)", "Download the model in the background (goes on at every start)"],
  downloading: ["دانلود مدل", "Model download"], ready: ["مدل محلی آماده است", "The local model is ready"],
  benchmark: ["آزمون سرعت سخت‌افزار", "Benchmark this hardware"], share: ["ثبت نتیجه در GitHub", "Share the result on GitHub"],
  shareHint: ["یک issue آماده باز می‌شود که فقط همین اطلاعات را دارد؛ Submit را بزنید تا به جدول README اضافه شود.", "Opens a filled-in issue with exactly this data; press Submit to add it to the README's table."],
  shareLocal: ["فقط نتیجهٔ اجرای محلی قابل ثبت است.", "Only results of the local mode can be shared."],
  shareRepo: ["این نسخه به مخزن GitHub وصل نیست؛ HAMAVA_REPO=owner/name را در .env بنویسید.", "This copy has no GitHub origin; set HAMAVA_REPO=owner/name in .env."],
  rtf: ["ثانیهٔ پردازش برای هر ثانیه صدا", "Seconds of work per second of speech"],
  backend: ["مدل کجا اجرا شود؟", "Where should the model run?"],
  space: ["Space رسمی Zyphra در Hugging Face (رایگان، با سهمیه)", "Zyphra's public Hugging Face Space (free, with a quota)"],
  server: ["سرور اختصاصی zonos3-serve", "Your own zonos3-serve server"],
  hfToken: ["توکن Hugging Face", "Hugging Face token"], hfHint: ["با دسترسی Read از huggingface.co/settings/tokens بسازید. بدون آن سهمیهٔ Space بسیار کم است.", "Create one with Read access at huggingface.co/settings/tokens. Without it the Space's quota is very small."],
  serverUrl: ["نشانی سرور", "Server address"], serverKey: ["کلید سرور (اختیاری)", "Server key (optional)"],
  kept: ["ذخیره شده است؛ برای تغییر، مقدار تازه بنویسید", "Saved; type a new value to change it"],
  needToken: ["توکن Hugging Face تنظیم نشده است", "no Hugging Face token set"], recent: ["آخرین خروجی‌ها", "Recent outputs"],
  noAudio: ["اول یک صدا انتخاب یا ضبط کنید", "Choose or record audio first"], noText: ["اول متن را بنویسید", "Write the text first"],
  micFailed: ["دسترسی به میکروفون ممکن نشد", "The microphone could not be opened"], offline: ["برنامه پاسخ نمی‌دهد؛ آیا هنوز در حال اجراست؟", "The studio does not answer; is it still running?"],
};

// [text, voice description, advanced settings, name on the button]
const STORY = "[warm] بیا عزیزم، بیا بشین پیش خودم. [pause:0.5] یه چیزی برات تعریف کنم، مالِ وقتیه که خودم هم‌سن تو بودم. [pause:0.7] یه شب زمستون بود، برف تا زانو نشسته بود. [pause:0.4] همهْ خواب بودن، که یهو... [gasps] یکی محکم زد به در! [pause:0.6] [quietly, worried] مادرم یواش گفت: این وقت شب، کی می‌تونه باشه؟ [pause:0.6] [surprised] در رو که باز کردیم، دیدیم یه بچه‌گربه‌ی کوچولو، خیسِ خیس، داره می‌لرزه! [pause:0.5] [laughs warmly] الهی بمیرم! آوردیمش کنار بخاری، یه کاسهْ شیر هم گذاشتیم جلوش. [pause:0.5] [tender] از اون شب به بعد، دیگه مالِ خودمون بود.";
const GRANDMOTHER = "A seventy-eight-year-old Iranian woman speaking casual, modern, everyday Tehrani Persian. Low-pitched, husky, slightly hoarse voice that has clearly aged. Unhurried and intimate, as if chatting with family in her living room.";

export const EXAMPLES = [
  ["سلام! به هم‌آوا خوش آمدید. امروز هوا خیلی خوب است.", ""],
  ["کتاب‌های قدیمی کتابخانه ملی ایران در ۲۵ سالن نگهداری می‌شوند و ۴۸٪ آن‌ها بازسازی شده‌اند.", ""],
  ["کرم خاکی در گل باغچه زندگی می‌کند، اما گل سرخ در گلدان است.", ""],
  ["[laughs] باورم نمی‌شود! [sighs] بالاخره تمام شد.", "A cheerful young woman, close to the microphone"],
  ["بنی‌آدم اعضای یک پیکرند، که در آفرینش ز یک گوهرند.", "A warm, slow, deep-voiced elderly male storyteller"],
  [STORY, GRANDMOTHER, { pauses: true, instruction_cfg: 1.8, tag_cfg: 1.3 }, "👵 خاطرهٔ مادربزرگ"],
  ["Hello! This is ZONOS3-Small, and this studio speaks both English and Persian.", ""],
  ["[whispering] The map ends here. [pause:0.8] Beyond that ridge, we find our own way.", "Whispering, close to the mic"],
];
export const TAGS = ["[laughs]", "[sighs]", "[gasps]", "[breath]", "[clears throat]", "[whispering]", "[excited]", "[sad, almost crying]", "[pause:0.8]"];
export const LANGUAGES = ["Persian", "English", "Arabic", "Turkish", "Kurdish", "Azerbaijani", "French", "German", "Spanish", "Russian", "Chinese", "Hindi", "Urdu"];
export const RICH = "Transcribe every word in the original language and wrap descriptions of who is speaking, delivery, emotion, breaths, and background sounds in [square brackets]";
export const QUESTIONS = [
  ["این صدا را با جزئیات توصیف کن.", "Give me a detailed explanation of everything that happens in this clip."],
  ["گوینده چه حسی دارد؟", "What is the speaker saying, and how do they sound?"],
  ["محیط ضبط چگونه است؟", "Describe all aspects of the recording environment in this clip."],
];
