"""
How a word sounds, roughly, and how the recognizer may write it: in other letters, in another grammatical form, in the other script.
"""
import re
import unicodedata
from itertools import product


def only_words(text: str) -> str:
    """The words of the text without the punctuation, as the recognizer gives them"""
    text = re.sub(r'(?<=[^\W\d])\.', '', text)  # `J.K.` is one word
    return ' '.join(re.findall(r"\d+(?:[.,:]\d+)+|\w[\w'’-]*", text))  # and so are `2.5` and `7:30`


def is_cyrillic(text: str) -> bool:
    return any('а' <= c <= 'я' for c in text.lower())


# One sound spelling for the Latin and the Cyrillic scripts
_SOUNDS = dict(zip('абвгдежзиклмнопрстуфхцчшщъыьэюя', [
    'a', 'b', 'v', 'g', 'd', 'e', 'sh', 's', 'i', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's', 't', 'u', 'f', 'h', 'ts', 'kh', 'sh', 'sh',
    '', 'i', '', 'e', 'iu', 'ia',
])) | dict(c='k', q='k', w='v', x='ks', y='i', j='i', z='s', ß='s')
_SIMILAR = dict(b='P', p='P', d='T', t='T', g='K', k='K', v='F', f='F', m='N', n='N')


def sound_spelling(text: str) -> str:
    """
    A consonant is written as two letters, its group and itself, and a vowel or `h` as one. So in a distance by letters
    a wrong or a lost vowel, or `b` instead of `p`, costs half of a wrong consonant.
    """
    letters = ''.join(_SOUNDS.get(c, c) for c in _without_accents(text.lower()) if c.isalnum())
    letters = [c for i, c in enumerate(letters) if c.isdigit() or c != letters[i - 1:i]]
    return ''.join(c if c in 'aeiouh' else _SIMILAR.get(c, c.upper()) + c for c in letters)


# The endings of the grammatical forms in Russian, German and English: the listed one is taken off, and the heard one is put on.
# Enough letters must stay before them: otherwise "Ei" is found in every "ein", and "cake" (каке) in every "какая"
_CASES = r"(?<=\w\w)(?:[аяыи]ми|[оеи]го|[оеи]му|[аяыи][мх]|[оеё][вмй]|[ыи]е|[ую]ю|[ая]я|ью|[аяыиеую]|(?<=\w\w\w)(?:ern|e[nms]?|n|'?s))$"
_ENDINGS = [(re.compile(listed), re.compile(heard)) for listed, heard in (
    (r'(?:(?<=\w\w)(?:[ыио]й|[аяо]я|[ое]е|[аяьй])|(?<=\w\w\w\w)[ео]|(?<=\w\w\w)e|(?<![аеёиоуыэюя]))$', _CASES),
    (r'[оеё](?=[кцл]$)', _CASES),  # "Павел": "Павлу"
    (r'(?:(?<=\w\w)ые|(?<=\w[гкхжшщ])ие|(?<=\w\w\w\w)[ыи])$', r'(?:[аяыи](?:х|ми?)|[оеё]в|ей)$'),  # "Набережные Челны": "Набережных Челнах"
    (r'(?<=\w\w\w)к[аи]$', r'[оеё]к$'),  # "гренки": "гренок"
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
    result, heard = [word], heard.lower()
    if word.lower() != heard:
        for listed_ending, heard_ending in _ENDINGS:
            ending = heard_ending.search(heard)
            if ending is not None and listed_ending.search(word):
                result.append(listed_ending.sub('', word) + ending.group())
    return result


def spellings(word: str) -> list[str]:
    """The recognizer knows neither the case nor the foreign letters for sure"""
    plain = only_words(word)
    result = [word, plain, plain.replace('-', ' '), plain.replace('ß', 'ss'), plain.replace('ё', 'е').replace('Ё', 'Е')]
    if not is_cyrillic(word):
        result.append(_without_accents(plain))
    return list(dict.fromkeys(s for spelling in result for s in (spelling, spelling.lower(), spelling[:1].upper() + spelling[1:])))


_CYRILLIC = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
_ENGLISH = dict(zip(_CYRILLIC, 'a b v g d e yo zh z i y k l m n o p r s t u f kh ts ch sh shch  y  e yu ya'.split(' '))) | {'ий': 'y', 'ый': 'y'}
_GERMAN = _ENGLISH | dict(zip('вёжзйхцчшщюя', 'w jo sch s j ch z tsch sch schtsch ju ja'.split(' '))) | {'ий': 'i'}
# The longest match goes first. Most of the foreign names are read in this way, the English ones only roughly
_RUSSIAN = {
    'straß': 'штрасс', 'tsch': 'ч', 'sch': 'ш', 'ch': 'х', 'sh': 'ш', 'ck': 'к', 'ph': 'ф', 'th': 'т', 'tz': 'ц', 'qu': 'кв', 'ß': 'сс',
    'ei': 'ай', 'ai': 'ай', 'ay': 'ай', 'ey': 'ей', 'eu': 'ой', 'äu': 'ой', 'ie': 'и', 'ee': 'и', 'oo': 'у',
    'ja': 'я', 'ya': 'я', 'ju': 'ю', 'yu': 'ю', 'jo': 'йо', 'yo': 'йо', 'j': 'й', 'y': 'и', 'x': 'кс', 'z': 'ц', 'w': 'в', 'v': 'в',
    'ä': 'е', 'ö': 'ё', 'ü': 'ю', 'c': 'к', 'q': 'к', **dict(zip('abdefghiklmnoprstu', 'абдефгхиклмнопрсту')),
}


def to_other_script(word: str) -> list[str]:
    """As it is usually written: "Зинаида" is "Zinaida" in English and "Sinaida" in German, "Kantstraße" is "Кантштрассе" in Russian"""
    if is_cyrillic(word):
        return list(dict.fromkeys(_replace(word, letters) for letters in (_ENGLISH, _GERMAN)))
    return [_replace(word, _RUSSIAN)]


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
