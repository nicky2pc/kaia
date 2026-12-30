"""
How a word sounds, roughly, and how the recognizer may write it: in other letters, in another grammatical form, in the other script.
"""
import re
import unicodedata
from functools import lru_cache
from itertools import product
from num2words import num2words


def only_words(text: str) -> str:
    """The words of the text without the punctuation, as the recognizer gives them"""
    text = re.sub(r'(?<=[^\W\d])\.', '', text).replace('’', "'")  # `J.K.` is one word
    return ' '.join(re.findall(r"\d+(?:[.,:]\d+)+|\w[\w'-]*", text))  # and so are `2.5` and `7:30`


def is_cyrillic(text: str) -> bool:
    return any('а' <= c <= 'я' for c in text.lower())


# The Georgian and the Armenian letters. A foreign name may be written in the Latin or Cyrillic ones in any language, but not in these
_OWN_LETTERS = dict(ka='[ა-ჰ]', hy='[ա-և]')


def has_foreign_letters(text: str, languages: list[str]) -> bool:
    """Whether some of its letters are only of a language that is not one of these"""
    foreign = [letters for language, letters in _OWN_LETTERS.items() if not {language, 'auto'} & set(languages)]
    return any(re.search(letters, text.lower()) for letters in foreign)


# One sound spelling for the Latin and the Cyrillic scripts
_SOUNDS = dict(zip('абвгдежзиклмнопрстуфхцчшщъыьэюя', [
    'a', 'b', 'v', 'g', 'd', 'e', 'sh', 's', 'i', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's', 't', 'u', 'f', 'h', 'ts', 'kh', 'sh', 'sh',
    '', 'i', '', 'e', 'iu', 'ia',
])) | dict(c='k', q='k', w='v', x='ks', y='i', j='i', z='s', ß='s')
_SIMILAR = dict(b='P', p='P', d='T', t='T', g='K', k='K', v='F', f='F', m='N', n='N')


@lru_cache(10_000)  # the same words are expected in each recording
def sound_spelling(text: str) -> str:
    """
    A consonant is written as two letters, its group and itself, and a vowel or `h` as one. So in a distance by letters
    a wrong or a lost vowel, or `b` instead of `p`, costs half of a wrong consonant.
    """
    text = text.lower().replace('ё', 'йо').replace('kh', 'h')
    text = re.sub('[ьъ](?=[ео])', 'й', text)  # "Бьорк" is "Björk", "Вьетнам" is "Vietnam"
    letters = ''.join(_SOUNDS.get(c, c) for c in _without_accents(text) if c.isalnum())
    letters = [c for i, c in enumerate(letters) if c.isdigit() or c != letters[i - 1:i]]
    return ''.join(c if c in 'aeiouh' else _SIMILAR.get(c, c.upper()) + c for c in letters)


# How the numbers are read. The recognizer writes "21 pilots" for "Twenty One Pilots", and sometimes "maroon five" for "Maroon 5"
_NUMBERS = [{str(i): num2words(i, lang=language).replace('-', ' ') for i in range(101)} for language in ('en', 'de', 'ru')]
_DIGITS = {word: number for words in _NUMBERS for number, word in words.items()}
_NUMBER = re.compile(rf"\b(?:{'|'.join(sorted(_DIGITS, key=len, reverse=True)).replace(' ', '[ -]')})\b", re.IGNORECASE)
_TWO_DIGITS = re.compile(r'(?<!\d)100(?!\d)|\d\d?(?=(\d\d)*(?!\d))')


def in_words(text: str) -> list[str]:
    """The text with its numbers read in each of the languages, by two digits: "Blink-182" is "Blink one eighty two\""""
    return [_TWO_DIGITS.sub(lambda number: words.get(number.group(), number.group()), text) for words in _NUMBERS]


def with_digits(text: str) -> str:
    """Only the cardinals up to 100: in `Five Hundred Miles` it is another number than in `500 miles`"""
    return _NUMBER.sub(lambda number: _DIGITS[number.group().lower().replace('-', ' ')], text)


@lru_cache(10_000)
def digits(text: str) -> list[str]:
    """Of all its numbers, those in words too"""
    return re.findall(r'\d', with_digits(text))


# The endings of the grammatical forms in Russian, German and English: the listed one is taken off, and the heard one is put on.
# Enough letters must stay before them: otherwise "Ei" is found in every "ein", and "cake" (каке) in every "какая"
_CASES = r"(?<=\w\w)(?:[аяыи]ми|[оеи]го|[оеи]му|[аяыи][мх]|[оеё][вмй]|[ыи]е|[ую]ю|[ая]я|ью|[аяыиеую]|(?<=\w\w\w)(?:e[nms]?|[ns]))$"
_ENDINGS = [(re.compile(listed), re.compile(heard)) for listed, heard in (
    (r'(?:(?<=\w\w)(?:[ыио]й|[аяо]я|[ое]е|[аяьй])|(?<=\w\w\w\w)[ео]|(?<=\w\w\w)e|(?<![аеёиоуыэюя]))$', _CASES),
    (r'[оеё](?=[кцл]$)', _CASES),  # "Павел": "Павлу"
    (r'(?:(?<=\w\w)ые|(?<=\w[гкхжшщ])ие|(?<=\w\w\w\w)[ыи])$', r'(?:[аяыи](?:х|ми?)|[оеё]в|ей)$'),  # "Набережные Челны": "Набережных Челнах"
    (r'(?<=\w\w\w)к[аи]$', r'[оеё]к$'),  # "гренки": "гренок"
    (r'$', r"'s$"),
)]


def forms(word: str, heard: str) -> list[str]:
    """
    How the word may be said where `heard` is written. The ending is taken from there: "Людмила" and "Лумиле" give "Людмиле",
    so nobody has to list the grammatical forms. A word of the other script is written in the letters of `heard`.
    """
    word = ' '.join(word.split())
    result = [word]
    for spelling in [word] if is_cyrillic(word) == is_cyrillic(heard) else to_other_script(word):
        result.append(spelling)
        if spelling.count(' ') == heard.count(' '):
            parts = zip(spelling.split(' '), heard.split(' '))
            result += map(' '.join, product(*(_with_ending_of(part, heard_part) for part, heard_part in parts)))
    return list(dict.fromkeys(result))


def _with_ending_of(word: str, heard: str) -> list[str]:
    """One word of a name as it is, and in the forms that the ending of `heard` may stand for"""
    if word.lower() == heard.lower():
        return [word]
    words, heard = [word], heard.lower()
    if 'ё' in heard:  # in the lists, `е` often stands for it
        words += [f'{word[:i]}ё{word[i + 1:]}' for i, letter in enumerate(word) if letter in 'Ее']
    result = list(words)
    for listed_ending, heard_ending in _ENDINGS:
        # All of them: "Вадиму" may be "Вад" with "иму", or "Вадим" with "у"
        for ending in [heard[i:] for i in range(len(heard)) if heard_ending.match(heard, i)]:
            result += [listed_ending.sub('', word) + ending for word in words if listed_ending.search(word)]
    return result


def spellings(word: str) -> list[str]:
    """The recognizer knows neither the case nor the foreign letters for sure, and writes the numbers in its own way"""
    plain = only_words(word)
    result = [word, plain, with_digits(plain), plain.replace('-', ' '), plain.replace('ß', 'ss'), plain.replace('ё', 'е').replace('Ё', 'Е')]
    if not is_cyrillic(word):
        result.append(_without_accents(plain))
    return list(dict.fromkeys(s for spelling in result for s in (spelling, spelling.lower(), spelling[:1].upper() + spelling[1:])))


_CYRILLIC = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
_ENGLISH = dict(zip(_CYRILLIC, 'a b v g d e yo zh z i y k l m n o p r s t u f kh ts ch sh shch  y  e yu ya'.split(' ')))
_ENGLISH |= {'ий': 'y', 'ый': 'y'}
_GERMAN = _ENGLISH | dict(zip('вёжзйхцчшщюя', 'w jo sch s j ch z tsch sch schtsch ju ja'.split(' '))) | {'ий': 'i'}
# The longest match goes first. The Russian names are written in English in the first way, and most of the other names are read
# in the second one, the English ones only roughly
_FROM_ENGLISH = {latin: cyrillic for cyrillic, latin in reversed(_ENGLISH.items()) if latin != ''} | {
    'ye': 'е', 'ee': 'и', 'oo': 'у', 'c': 'к', 'ck': 'к', 'q': 'к', 'qu': 'кв', 'ph': 'ф', 'th': 'т', 'h': 'х', 'j': 'дж', 'w': 'в',
    'x': 'кс',
}
_FROM_GERMAN = {
    'straß': 'штрасс', 'tsch': 'ч', 'sch': 'ш', 'ch': 'х', 'sh': 'ш', 'ck': 'к', 'ph': 'ф', 'th': 'т', 'tz': 'ц', 'qu': 'кв', 'ß': 'сс',
    'ei': 'ай', 'ai': 'ай', 'ay': 'ай', 'ey': 'ей', 'eu': 'ой', 'äu': 'ой', 'ie': 'и', 'ee': 'и', 'oo': 'у',
    'ja': 'я', 'ya': 'я', 'ju': 'ю', 'yu': 'ю', 'jo': 'йо', 'yo': 'йо', 'j': 'й', 'y': 'и', 'x': 'кс', 'z': 'ц', 'w': 'в', 'v': 'в',
    'ä': 'е', 'ö': 'ё', 'ü': 'ю', 'c': 'к', 'q': 'к', **dict(zip('abdefghiklmnoprstu', 'абдефгхиклмнопрсту')),
}


def to_other_script(word: str) -> list[str]:
    """As it is usually written: "Зинаида" is "Zinaida" in English and "Sinaida" in German, "Kantstraße" is "Кантштрассе" in Russian"""
    if is_cyrillic(word):
        return list(dict.fromkeys(_replace(word, letters) for letters in (_ENGLISH, _GERMAN)))
    return list(dict.fromkeys(_replace(word, letters) for letters in (_FROM_ENGLISH, _FROM_GERMAN)))


def _replace(word: str, letters: dict[str, str]) -> str:
    def replace(match) -> str:
        part = match.group()
        result = letters[part.lower()]
        return result[:1].upper() + result[1:] if part[0].isupper() else result
    word = ''.join(c if c.lower() in letters else _without_accents(c) for c in word)
    return re.sub('|'.join(sorted(letters, key=len, reverse=True)), replace, word, flags=re.IGNORECASE)


_NOT_ACCENTS = str.maketrans(dict(ı='i', ł='l', Ł='L', đ='d', Đ='D', ø='o', Ø='O', æ='ae', Æ='Ae', œ='oe', Œ='Oe'))  # letters of their own


def _without_accents(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKD', text) if not unicodedata.combining(c)).translate(_NOT_ACCENTS)
