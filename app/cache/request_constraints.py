"""Conservative lexical constraints for semantic response reuse."""

import hashlib
import json
import re

from app.api.schemas import ChatCompletionRequest
from app.cache.polarity_guard import NEGATION_TOKENS

NUMBER = r"[+\-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:/\d+)?(?:[eE][+-]?\d+)?"
TOKENS = re.compile(rf"{NUMBER}|[^\W\d_]+(?:'[^\W\d_]+)?|[%°$/]", re.UNICODE)
NUMBER_WORDS = set("""
zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen
fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy
eighty ninety hundred thousand million billion half quarter
""".split())

# Word forms are recognized with or without an adjacent number.
UNIT_FORMS = (
    ("s", "second", "seconds", "sec", "secs"),
    ("ms", "millisecond", "milliseconds", "msec"),
    ("min", "minute", "minutes", "mins"),
    ("h", "hour", "hours", "hr", "hrs"),
    ("day", "day", "days"),
    ("week", "week", "weeks"),
    ("month", "month", "months"),
    ("year", "year", "years"),
    ("mg", "milligram", "milligrams"),
    ("g", "gram", "grams"),
    ("kg", "kilogram", "kilograms", "kgs"),
    ("lb", "pound", "pounds", "lbs"),
    ("oz", "ounce", "ounces"),
    ("ml", "milliliter", "milliliters", "millilitre", "millilitres"),
    ("l", "liter", "liters", "litre", "litres"),
    ("mm", "millimeter", "millimeters", "millimetre", "millimetres"),
    ("cm", "centimeter", "centimeters", "centimetre", "centimetres"),
    ("m", "meter", "meters", "metre", "metres"),
    ("km", "kilometer", "kilometers", "kilometre", "kilometres"),
    ("mi", "mile", "miles"),
    ("ft", "foot", "feet"),
    ("in", "inch", "inches"),
    ("%", "percent", "percentage"),
    ("°", "degree", "degrees"),
    ("c", "celsius"),
    ("f", "fahrenheit"),
    ("usd", "dollar", "dollars"),
    ("eur", "euro", "euros"),
    ("v", "volt", "volts"),
    ("a", "amp", "amps", "ampere", "amperes"),
    ("w", "watt", "watts"),
    ("kw", "kilowatt", "kilowatts"),
    ("j", "joule", "joules"),
    ("pa", "pascal", "pascals"),
    ("bar", "bars"),
    ("psi",),
    ("byte", "byte", "bytes"),
    ("bit", "bit", "bits"),
)
UNIT_WORDS = {form: unit for unit, *forms in UNIT_FORMS for form in forms}
UNIT_SYMBOLS = {unit for unit, *_ in UNIT_FORMS}
DATA_UNITS = {"kb", "mb", "gb", "tb", "kib", "mib", "gib"}
UNIT_SYMBOLS.update(DATA_UNITS | {"hz", "khz", "mhz", "ghz", "$"})
ALL_UNITS = UNIT_WORDS.keys() | UNIT_SYMBOLS
NUMBER_TOKEN = re.compile(NUMBER)


def _constraints(text: str) -> list[tuple[str, str]]:
    tokens = TOKENS.findall(text.translate(str.maketrans({"’": "'", "−": "-"})))
    constraints = []
    for index, token in enumerate(tokens):
        word = token.casefold()
        previous = tokens[index - 1].casefold() if index else ""
        unit_position = previous in NUMBER_WORDS or NUMBER_TOKEN.fullmatch(previous) is not None
        if word in NUMBER_WORDS or NUMBER_TOKEN.fullmatch(word):
            constraints.append(("number", word))
        elif word in NEGATION_TOKENS or word.endswith("n't"):
            normalized = "not" if word.endswith("n't") or word == "cannot" else word
            constraints.append(("negation", normalized))
        elif word in UNIT_WORDS:
            constraints.append(("unit", UNIT_WORDS[word]))
        elif word in {"%", "°", "$"}:
            constraints.append(("unit", "usd" if word == "$" else word))
        elif word in DATA_UNITS and token != word:
            constraints.append(("unit", token))
        elif word in UNIT_SYMBOLS and (unit_position or previous in {"/", "per", "°"}):
            # Byte and bit abbreviations differ by case.
            constraints.append(("unit", word))
        elif word in {"/", "per"} and index + 1 < len(tokens) and constraints:
            next_word = tokens[index + 1].casefold()
            if constraints[-1][0] == "unit" and next_word in ALL_UNITS:
                constraints.append(("rate", "/"))
    return constraints


def request_constraint_signature(request: ChatCompletionRequest) -> str:
    """Hash ordered numbers, units and negators per message before canonicalization."""
    messages = [(message.role, _constraints(message.content)) for message in request.messages]
    encoded = json.dumps(messages, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
