![HamAva: one spelling, two sounds](docs/images/banner.png)

# HamAva (هم‌آوا)

A Persian and English studio for [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small), Zyphra's open audio-language model: speech, voice cloning, transcription, translation and questions about audio. For Persian it writes the missing ezafe and short vowels before the text reaches the model.

[فارسی](README.md) · [Full guide (Persian)](docs/guide.fa.md) · [Research: building a light Persian and English TTS (Persian)](docs/tts-research.fa.md)

## Samples

Made by ZONOS3-Small, with the level evened out by HamAva. Match is scored by machine, not by a person: the model writes down its own speech, and that is compared with the text.

<!-- samples -->

| Sample | What it shows | Text sent to the model | Match (automatic) |
|---|---|---|---|
| [▶ A grandmother's memory](https://yaadestan.github.io/zonos3-persian-test/#story) | Changing emotions, a laugh, a gasp and timed pauses | [warm] بیا عزیزم، بیا بشین پیشِ خودم. [pause:0.5] یه چیزی برات تعریف کنم، مالِ وقتیه که خودمم قدِ تو بودم. [pause:0.7] یه شبِ زمستون بود، برف اومده بود تا زانو. [pause:0.4] همهْ خواب بودن، که یهو... [gasps] یکی محکم زد به در! [pause:0.6] مامانم یواش گفت: [whispering, worried, asking] این وقتِ شب کیه آخه؟ [pause:0.6] [surprised] در رو که باز کردیم، دیدیم یه بچه‌گربه‌ی کوچولو، خیسِ خیس، داره می‌لرزه! [pause:0.5] [tender, with pity] الهی بمیرم! آوردیمش بغلِ بخاری، یه کاسهْ شیر هم گذاشتیم جلوش. [pause:0.5] [warm, smiling] از اون شب به بَعد، دیگه مالِ خودمون بود. | – |
| [▶ One sentence, four moods](https://yaadestan.github.io/zonos3-persian-test/#emotions) | The same words happy, tearful, angry and whispered | [overjoyed, laughing] وای، بالاخره اومدی! [pause:0.9] [crying, voice breaking] وای... بالاخره اومدی... [pause:0.9] [furious, shouting] وای! بالاخره اومدی؟! [pause:0.9] [whispering secretly] وای، بالاخره اومدی. | 100% |
| [▶ Sounds between the words](https://yaadestan.github.io/zonos3-persian-test/#reactions) | A yawn, a sigh, a gasp and a laugh | [yawns] وای، دیشب اصلاً نخوابیدم. [sighs] همسایه‌مون تا صبح مهمونی داشت! [gasps] وای، ساعت هشت شد؟! [laughs] بدو که دیرم شد! | 100% |
| [▶ Two people talking](https://yaadestan.github.io/zonos3-persian-test/#dialogue) | Two speakers made in one go | [speaker:1] الو، سلام! کجایی تو؟ نیم ساعته این‌جا وایسادم! [speaker:2] [laughs nervously] ببخشید، تو ترافیک گیر کردم. پنج دقیقه دیگه می‌رسم. [speaker:1] [annoyed] نیم ساعت پیش هم همینو گفتی! [speaker:2] خب این دفعه دیگه راست می‌گم، به جونِ خودم! | 98% |
| [▶ A football commentator](https://yaadestan.github.io/zonos3-persian-test/#commentator) | A voice made from a description only, with rising excitement | [fast, excited] توپ رو می‌گیره، از یکی رد می‌شه، از دومی هم رد می‌شه! [building up] حالا خودشه و دروازه‌بان... شوت می‌زنه... [screaming with joy] تویِ دروازه! گُل! گُل! چه گُلی زد! | 100% |
| [▶ Casual chat](https://yaadestan.github.io/zonos3-persian-test/#chat) | Everyday spoken Persian | [cheerful, greeting a close friend] سلام! چطوری؟ [teasing] کجایی تو، پیدات نیست؟ [laughs] [casual, inviting] هوا امروز خیلی خوبه، پاشو بیا بِریم [بِریم pronounced berim] بیرون یه قهوه بزنیم. [playful] مهمونِ من! | 100% |
| [▶ The same voice, in English](https://yaadestan.github.io/zonos3-persian-test/#clone) | The voice of “Casual chat” cloned into another language | Hey, it's me again! Same voice, but now I'm speaking English. [laughs] Pretty cool, right? | 100% |
| [▶ Persian and English mixed](https://yaadestan.github.io/zonos3-persian-test/#mixed) | English words inside a Persian sentence | [casual, a bit rushed] ببین، اون file رو برات email کردم. یه نگاه بهش بنداز، تا شب بهم feedback بده که فردا deadline داریم! | 68% |
| [▶ Time, money and percent](https://yaadestan.github.io/zonos3-persian-test/#numbers) | Numbers written out as speech before the model sees them | [casual, excited about a bargain] بلیتش دویست و پنجاه هزار تومنه، وَلی با بیست درصد تخفیف می‌شه دویست هزار تومن. [reminding a friend] شنبه ساعتِ هفت و نیم دَمِ [دَم pronounced dam] در باش! | 100% |
| [▶ A tongue twister](https://yaadestan.github.io/zonos3-persian-test/#twister) | Alternating s and sh, first slowly and then fast | [slowly, carefully] شیش سیخ جیگر، سیخی شیش هزار! [pause:0.6] [very fast] شیش سیخ جیگر، سیخی شیش هزار! شیش سیخ جیگر، سیخی شیش هزار! [laughs] وای، زبونم گِره خورد! | 96% |
| [▶ Does the model read vowel marks?](https://yaadestan.github.io/zonos3-persian-test/#vowels) | Words with one spelling and two pronunciations | این گُله [گُله pronounced gole]، اون گِله [گِله pronounced gele]. این کِرمه [کِرمه pronounced kerme]، اون کَرَمه [کَرَمه pronounced karame]. اون مَرده [مَرده pronounced marde]، دیشب مُرد [مُرد pronounced mord]. این شِکَره [شِکَره pronounced shekare]، اون شُکره [شُکره pronounced shokre]. | – |
| [▶ No marks](https://yaadestan.github.io/zonos3-persian-test/#marks-off) | The model guesses the vowels | [amazed, telling a friend] یه کرم خاکی تو باغچه دیدم، انقد گنده بود! [cheerful, casual] گل سرخ خونه‌مونم گذاشتم تو گلدون. | 96% |
| [▶ Smart marks (default)](https://yaadestan.github.io/zonos3-persian-test/#marks-smart) | The same sentence with ezafe and homographs marked | [amazed, telling a friend] یه کِرمِ [کِرم pronounced kerm] خاکی تو باغچه دیدم، انقد گنده بود! [cheerful, casual] گُلِ [گُل pronounced gol] سرخِ خونه‌مونم گذاشتم تو گلدون. | 96% |
| [▶ Rain on a tin roof](https://yaadestan.github.io/zonos3-persian-test/#sound) | A sound made from a description (official server only) | Heavy rain falling on a tin roof with distant rolling thunder | – |

<!-- /samples -->

Click a name to play it on the [samples page](https://yaadestan.github.io/zonos3-persian-test/?lang=en). Match checks the words only: the tone or the vowels can be wrong even at 100%. `python tools/make_samples.py` makes the samples and this table again.

![The speech tab and the pronunciation editor](docs/images/studio.png)

## Compare the models

<!-- models -->

4 other models also read every sample above except the rain. On the [samples page](https://yaadestan.github.io/zonos3-persian-test/) each sample has the audio of all the models, one under another.

| Model | Where the voice comes from | Emotion tags | Licence of the weights | Match (automatic) |
|---|---|---|---|---|
| [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) | A written description | Free text, in English | Apache-2.0 | 93% |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | Cloned from the narrator clip | Only laughter, sighs and a few other sounds | CC BY-NC, non-commercial | 94% |
| [Chatterbox Persian](https://huggingface.co/ramin-mahmoodi/Chatterbox-Persian-Expressive) | Cloned from the narrator clip | None, only a strength setting | MIT, as stated by its author | 84% |
| [Aava 3B](https://huggingface.co/KEYHAN-A/aava-tts-persian-3b) | Its own single voice | None | Apache-2.0 | – |
| [Pokka](https://huggingface.co/bgub/pokka) | Cloned from the narrator clip | None | Apache-2.0 | – |

- Except for Aava, the other models all copied one synthetic narrator clip (another synthetic clip for the second speaker of the dialogue), so compare pronunciation and tone with ZONOS3, not the voice itself.
- ZONOS3 shows the best of several takes, the others their first take (Aava reads long texts a few sentences at a time). Aava only speaks Persian, so it has no English sample. Emotion tags were rewritten in each model's own form, or removed where a model has none.
- Whisper large-v3 computed the match for all of them, averaged over the samples. It checks words only, not tone or short vowels.

<!-- /models -->

## Start

You need [Python](https://www.python.org/downloads/) 3.12 or newer. No graphics card is needed.

**Windows, without a terminal:** download and extract the [ZIP file](https://github.com/yaadestan/zonos3-persian-test/archive/refs/heads/main.zip), then double-click `start.bat`. If Windows shows a warning, choose More info, then Run anyway.

**Windows, with git:**

```bat
git clone https://github.com/yaadestan/zonos3-persian-test.git
cd zonos3-persian-test
.\start.bat
```

**Linux and macOS:**

```bash
git clone https://github.com/yaadestan/zonos3-persian-test.git
cd zonos3-persian-test
./start.sh
```

The first run installs a few light packages and the Persian pronunciation model (33 MB), which usually takes a few minutes, then opens `http://localhost:7860`. Keep the terminal window open: closing it stops the studio. Run the same file the next time.

The default port is 7860. For another one: `.\start.bat --port 8080` or `./start.sh --port 8080`.

### Your first recording

1. In the Settings tab, paste a free [Hugging Face token](https://huggingface.co/settings/tokens) with Read access and press "Check and save".
2. In the Text to speech tab, pick an example and make the speech. It usually takes from a few seconds to two minutes.
3. The files are kept in `outputs`.

Until the local model is ready, speech is made on Zyphra's public Space. **Its free quota is enough for only a few recordings a day**, and far fewer without a token.

## Where the model runs

The studio detects your hardware and picks a mode:

| Hardware | Mode | What happens by itself |
|---|---|---|
| 16 GB of RAM or more, 45 GB of free SSD | This computer | The 4-bit model (40 GB) downloads in the background; the Space is used until it is ready |
| Linux with an NVIDIA H100 | The official `zonos3-serve` | The right command for your card is shown |
| Anything smaller | The public Hugging Face Space | Nothing is downloaded |

**The 40 GB download starts by itself.** Turn it off in Settings, or put `HAMAVA_AUTO_DOWNLOAD=off` in `.env` before the first run. An interrupted download goes on at the next start.

ZONOS3-Small has 61 billion parameters and its official engine needs an H100. It is a mixture of experts that uses 3.9 billion per token, so the local mode reads the experts it needs from the SSD each time. That works on an ordinary computer, but far slower than real time.

## Persian

Persian script leaves out short vowels and the ezafe, so the model has to guess them. HamAva spells out numbers, dates, times, money and units, finds the pronunciation with [persian-g2p-tiny](https://huggingface.co/mehdi-hf/persian-g2p-tiny), and puts the ezafe and vowels back on the text. Words with one usual reading come from a dictionary built from the open [HomoRich](https://huggingface.co/datasets/MahtaFetrat/HomoRich-G2P-Persian) data. `python -m hamava.download ezafe` (0.5 GB, optional) adds two models that place the ezafe better: [persian-ezafe-albert](https://huggingface.co/abreza/persian-ezafe-albert) and [Persian-Ezafe-ParsBERT](https://huggingface.co/Nimruz/Persian-Ezafe-ParsBERT). Mistakes remain: open "Check and fix pronunciations", press the wrong word and choose the right reading, for this text or for good.

### Stories with several characters

In the Story tab, start each line with a character's name, such as “Wolf: I am very hungry!”. Pokka makes it on this computer's processor, and each character keeps one voice throughout. Three synthetic voices are included, and you can give 5 seconds of clean speech for your own. A sentence that drags on or is cut short is made again automatically.

### Compare with Pokka

The Pokka tab also speaks the same text with [Pokka](https://huggingface.co/bgub/pokka), a small model (about 0.5 GB) that runs on the processor. It has no emotion tags or voice descriptions, and its tone is plainer. The tab installs it.

## Tested hardware

This table fills with the results users send. RTF is seconds of work per second of speech: lower is better. Match is scored by machine: it compares the text with what the model hears in its own speech.

**Add yours:** in Settings press "Benchmark this hardware", then "Share the result on GitHub". A filled-in issue opens; submitting it adds the result to this table.

<!-- benchmarks -->

_No results yet. / هنوز نتیجه‌ای ثبت نشده است._

<!-- /benchmarks -->

## Development

```bash
pip install -r requirements.txt pytest
python -m hamava.download g2p
python -m pytest
```

## License

Apache-2.0. `hamava/local/space` comes from [Zyphra's Space](https://huggingface.co/spaces/Zyphra/ZONOS3-Small) under the same license. ZONOS3-Small and Pokka are Apache-2.0, persian-g2p-tiny is MIT, HomoRich is CC0 and the [Vazirmatn](https://github.com/rastikerdar/vazirmatn) and [Lalezar](https://github.com/BornaIz/Lalezar) fonts are OFL.

Clone only voices you have permission to use, and tell listeners that the speech is generated.
