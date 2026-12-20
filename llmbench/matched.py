"""English counterparts for twelve Persian questions already in the screen."""
from . import persian

VERSION = "matched-en-v1"
PROMPTS = (
    "Package A17 holds 3 books and has no tracking code yet. Return only JSON with id (string), count (integer), tracking (null).",
    "Sara is an active library member, number 408. Return only JSON with name (string in Persian, سارا), active (boolean), member (integer).",
    "The shipment ends in رشت via قزوین and weighs 2.5 kg. Return only JSON with city (Persian destination string) and kg (decimal).",
    "The main door opens at 7:20 and the back door at 8:10. When does the back door open? Return only hours:minutes.",
    "The north shelf has maps and the west shelf has notebooks. Which has notebooks? Return only the direction.",
    "The lost umbrella is green and beside the stairs. Who owns it? Give only the short answer or NOT_FOUND if unstated.",
    "Of 47 notebooks, 19 were lent out. How many remain? Return only the number.",
    "Which day is two days after Thursday? Return only the answer.",
    "Bahman is taller than Narges and Narges is taller than Mina. Who is shortest? Return only the name.",
    "Write only a Python function solve(xs, target). Return the first zero-based index of target in xs, or -1 if absent.",
    "Write only one Python expression that returns a new list with xs sorted in ascending order. Do not mutate xs.",
    "What does this print? Return only the Python value.\n\nx = [2, 4, 6, 8]\nprint(x[1::2])",
)
TRANSLATED = {8: ["west", "western"], 9: ["NOT_FOUND"], 11: ["Saturday"], 12: ["Mina"]}


def fixtures():
    for i, prompt in enumerate(PROMPTS, 4):
        category, _, expected = persian.GENERATION_CASES[i-1]
        yield category, prompt, TRANSLATED.get(i, expected)
