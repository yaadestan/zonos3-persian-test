# HamAva (هم‌آوا)

A Persian and English studio for [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small), Zyphra's open audio-language model: speech, voice cloning, transcription, translation and questions about audio. For Persian it writes the missing ezafe and short vowels before the text reaches the model.

[فارسی](README.md) · [Full guide (Persian)](docs/guide.fa.md)

## Samples

Made by ZONOS3-Small, with the level evened out by HamAva. Match compares the text with what the model hears in its own speech.

| Sample | What it shows | Match |
|---|---|---|
| [▶ A grandmother's story, 38 s](samples/grandmother-story.mp3?raw=true) | A described voice, timed pauses and tags such as `[whispering, mysterious]`, `[gasps]` and `[laughs warmly]` | 97% |
| [▶ Persian, text unchanged](samples/persian-off.mp3?raw=true) | The model guesses the vowels | 98% |
| [▶ Persian, ezafe and homographs (default)](samples/persian-smart.mp3?raw=true) | The same sentence after the Persian front end | 100% |
| [▶ Persian, all vowels](samples/persian-full.mp3?raw=true) | The same sentence with every vowel written | not measured |

## Start

You need [Python](https://www.python.org/downloads/) 3.12 or newer.

```bash
git clone <repository-url>
cd <folder>
.\start.bat      # Windows
./start.sh       # Linux, macOS
```

The first run installs a few light packages and the Persian pronunciation model (33 MB), then opens `http://localhost:7860`. Generated audio is kept in `outputs`.

Then enter a [Hugging Face token](https://huggingface.co/settings/tokens) with Read access in the Settings tab. Until the local model is ready, speech is made on Zyphra's public Space, whose quota without a token is very small.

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

Persian script leaves out short vowels and the ezafe, so the model has to guess them. HamAva spells out numbers, dates, times, money and units, finds the pronunciation with [persian-g2p-tiny](https://huggingface.co/mehdi-hf/persian-g2p-tiny), and puts the ezafe and vowels back on the text. The pronunciation model makes mistakes: preview the text and edit it. Marks you type yourself are never changed.

## Tested hardware

These results were sent by users. RTF is seconds of work per second of speech: lower is better. Match compares the text with what the model hears in its own speech.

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

Apache-2.0. `hamava/local/space` comes from [Zyphra's Space](https://huggingface.co/spaces/Zyphra/ZONOS3-Small) under the same license. ZONOS3-Small is Apache-2.0, persian-g2p-tiny is MIT and the [Vazirmatn](https://github.com/rastikerdar/vazirmatn) font is OFL.

Clone only voices you have permission to use, and tell listeners that the speech is generated.
