from functools import lru_cache

import pytest

from hamava.download import G2P_PATH
from hamava.fa import pronounce, prepare, similarity, split_words
from hamava.fa.diacritics import align, match_words, vocalize
from hamava.fa.g2p import G2P
from hamava.fa.normalize import normalize
from hamava.fa.numbers import cardinal, decimal, ordinal


@pytest.mark.parametrize(
    ("value", "spoken"),
    [(0, "صفر"), (21, "بیست و یک"), (1000, "هزار"), (1405, "هزار و چهارصد و پنج"), (2_500_000, "دو میلیون و پانصد هزار")],
)
def test_cardinal(value, spoken):
    assert cardinal(value) == spoken


def test_ordinal_and_decimal():
    assert ordinal(3) == "سوم"
    assert ordinal(23) == "بیست و سوم"
    assert decimal("3", "14") == "سه و چهارده صدم"
    assert decimal("0", "5") == "پنج دهم"


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("كتاب علي", "کتاب علی"),
        ("می روم", "می‌روم"),
        ("کتاب ها", "کتاب‌ها"),
        ("۲۵٪ تخفیف", "بیست و پنج درصد تخفیف"),
        ("ساعت ۱۴:۳۰", "ساعت چهارده و نیم"),
        ("ساعت ۷:۱۵", "ساعت هفت و ربع"),
        ("ساعت ۷:۲۰", "ساعت هفت و بیست دقیقه"),
        ("۱۴۰۵/۱۰/۰۲", "دومِ دیِ هزار و چهارصد و پنج"),
        ("۲,۵۰۰ تومان", "دو هزار و پانصد تومان"),
        ("$20", "بیست دلار"),
        ("۵ کتاب", "پنج کتاب"),
        ("۵م", "پنجم"),
        ("۱۰-۱۲ نفر", "ده تا دوازده نفر"),
        ("دما -۵ است", "دما منفی پنج است"),
        ("کارت H100 و MP3", "کارت اِچ صد و اِم‌پی سه"),
        ("سلام [pause:0.8] ۲", "سلام [pause:0.8] دو"),
        ("خوبی?", "خوبی؟"),
    ],
)
def test_normalize(written, spoken):
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("مساحت a² و محیط 4a است", "مساحت اِی به توانِ دو و محیط چهار اِی است"),
        ("اگر x² - 5x + 6 = 0 باشد", "اگر ایکس به توانِ دو منهای پنج ایکس به‌علاوه‌ی شش مساوی صفر باشد"),
        (r"جواب $\frac{-b}{2a}$ است", "جواب منفی بی، تقسیم بر دو اِی است"),
        ("2+3=5", "دو به‌علاوه‌ی سه مساوی پنج"),
        ("log₂8 = 3", "لگاریتمِ هشت در پایه‌ی دو مساوی سه"),
        ("آب H₂O", "آب اِچ دو اُ"),
        ("۳/۴ راه", "سه چهارم راه"),
        ("معدل ۱۸/۵", "معدل هجده و پنج دهم"),
        ("کتاب (x) و روش A/B", "کتاب (ایکس) و روش A/B"),
        ("دو < سه", "دو < سه"),
        ("sin 30 و x", "سینوسِ سی و ایکس"),
        ("معدل ۱۸/۷۵", "معدل هجده و هفتاد و پنج صدم"),
    ],
)
def test_formula(written, spoken):
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("لینک meeting توی Google Calendar", "لینک میتینگ توی گوگل کَلِندِر"),
        ("فایل PDF", "فایل پی‌دی‌اِف"),
        ("این appها", "این اَپ‌ها"),
        ("گفت: I will call you tomorrow، و رفت", "گفت: I will call you tomorrow، و رفت"),
        ("ایمیل a@b.com و سایت www.google.com", "ایمیل a@b.com و سایت www.google.com"),
        ("برند Zyphra", "برند Zyphra"),
    ],
)
def test_english(written, spoken):
    assert normalize(written) == spoken


def test_alignment():
    assert vocalize("کتاب", "ketAb-e", True) == "کِتابِ"
    assert vocalize("کتاب", "ketAb-e", False) == "کتابِ"
    assert vocalize("خانه", "xAne-ye", False) == "خانه‌ی"
    assert vocalize("گِل", "gol", True) == "گِل"  # the writer's marks win
    assert align("کتاب", "miz") is None
    assert match_words(["نیم", "روز"], ["nim", "xx", "ruz"]) == ["nim", "ruz"]


@pytest.mark.parametrize(
    ("word", "phonemes", "following", "full"),
    [
        ("باغچه", "bAqCe", "", "باغچِه"),
        ("بچه‌ها", "baCCehA", "", "بَچِّه‌ها"),
        ("به", "be", "", "بِه"),
        ("خوش", "xoS", "", "خُوش"),
        ("لطفاً", "lotfan", "", "لُطفاً"),
        ("شعر", "Se?re", "حافظ", "شِعرِ"),
        ("خانه", "xAne-ye", "ما", "خانِه‌ی"),
        ("باد", "bAd-e", "می‌آمد", "باد"),
        ("کبود", "kabud-e", "یه", "کَبود"),
        ("نبود", "nabud-e", "زیر", "نَبود"),
    ],
)
def test_full_vowels(word, phonemes, following, full):
    assert vocalize(word, phonemes, True, following) == full


def test_english_and_off_are_untouched():
    text = "It costs $5, at 10:30."
    assert prepare(text, "full") == text
    assert prepare("۵ کتاب", "off") == "۵ کتاب"


def test_lexicon():
    assert prepare("مدل Zyphra و هوش", "normalize", {"Zyphra": "زایفرا", "هو": "x"}) == "مدل زایفرا و هوش"


def test_similarity():
    assert similarity("کتابِ من", "كتاب من.") == 1
    assert similarity("سلام", "") == 0
    assert similarity("abcd", "abxd") == 0.75


@lru_cache
def model():
    if not G2P_PATH.exists():
        pytest.skip("python -m hamava.download g2p")
    return G2P(G2P_PATH)


# The reference outputs of transformers' T5ForConditionalGeneration with 4 beams.
@pytest.mark.parametrize(
    ("text", "phonemes"),
    [
        ("کتاب من روی میز است", "ketAb-e man ru-ye miz ?ast"),
        ("نشست سران سیاسی کشورها به خوبی پیش رفت", "neSast-e sarAn-e siyAsi-ye keSvarhA be xubi piS raft"),
        ("کرم خاکی در گل باغچه زندگی می‌کند", "kerm-e xAki dar gol-e bAqCe zendegi mikonad"),
        ("او از بزرگواری و کرم خداوند سخن گفت", "?u ?az bozorgvAri va karam-e xodAvand soxan goft"),
    ],
)
def test_g2p_matches_the_reference(text, phonemes):
    assert model()(text) == phonemes


def test_levels():
    text = "[laughs] کرم خاکی در خانه ما بود."
    assert prepare(text, "ezafe", {}, model()) == "[laughs] کرمِ خاکی در خانه‌ی ما بود."
    assert prepare(text, "smart", {}, model()) == "[laughs] کِرمِ خاکی در خانه‌ی ما بود."
    assert "خاکی دَر" in prepare(text, "full", {}, model())


def test_the_ezafe_models_decide_over_the_vowel_model():
    assert prepare("کرم خاکی", "ezafe", {}, model(), lambda text: {0: False}) == "کرم خاکی"
    assert prepare("پیرمرد عصا به دست", "ezafe", {}, model(), lambda text: {0: True}).startswith("پیرمردِ عصا")


def test_a_whole_english_sentence_stays_english():
    assert normalize("سلام. Hello!") == "سلام. Hello!"


def test_the_users_own_reading_still_gets_its_ezafe():
    text = prepare("کرم خاکی و کرم خدا", "smart", {"کرم": "کَرَم"}, model())
    assert text.startswith("کَرَمِ خاکی")
    assert prepare("خونه‌ی نقلی", "ezafe", {"نقلی": "نُقلی"}, model()).endswith("نُقلی")


def test_split_words():
    text = "[laughs] خانه‌ی کِرمِ خاکی، OK."
    pieces = split_words(text)
    assert "".join(p["text"] for p in pieces) == text
    words = [(p["base"], p["bare"], p["ezafe"]) for p in pieces if "bare" in p]
    assert words == [("خانه", "خانه", True), ("کِرم", "کرم", True), ("خاکی", "خاکی", False)]
    assert {"کِرم", "کَرَم"} <= set(split_words("کرم")[0]["choices"])


@pytest.mark.parametrize(
    "text, tagged",
    [
        ("گُلِ سرخ", "گُلِ [گُل pronounced gol] سرخ"),
        ("اون کَرَمه.", "اون کَرَمه [کَرَمه pronounced karame]."),
        ("گُل [گُل pronounced gol] خوب", "گُل [گُل pronounced gol] خوب"),
        ("گل بَعد کتابِ من", "گل بَعد کتابِ من"),
    ],
)
def test_homographs_get_a_pronunciation_tag(text, tagged):
    assert pronounce(text) == tagged


def test_a_door_is_not_the_preposition():
    from hamava.fa.ezafe import Ezafe

    asked, ezafe = [], Ezafe([])
    ezafe.taggers = [lambda words: asked.append(words) or [0.0] * len(words)]
    ezafe("جلوی در موسسه")
    ezafe("او در خانه بود")
    assert asked == [["جلوی", "درب", "موسسه"], ["او", "در", "خانه", "بود"]]
