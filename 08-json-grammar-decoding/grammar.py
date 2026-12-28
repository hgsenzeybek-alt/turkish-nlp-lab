"""Grammars as small expressions that are consumed one character at a time (Brzozowski derivatives).

A grammar is the set of texts that may still follow. Reading a character turns it into the grammar of
what may follow after that character, so the current grammar is all the state a decoder needs.
"""

from functools import lru_cache

NOTHING, EMPTY = ("nothing",), ("empty",)  # no text at all / only the empty text
RULES = {}  # named rules, which may refer to themselves: this is what allows nested JSON


def chars(allowed):
    return ("chars", frozenset(allowed))


def seq(*parts):
    """One part after the other. Plain strings stand for themselves."""
    out = EMPTY
    for part in reversed(parts):
        for piece in [chars(c) for c in reversed(part)] if isinstance(part, str) else [part]:
            out = _pair(piece, out)
    return out


def _pair(a, b):
    if NOTHING in (a, b):
        return NOTHING
    return b if a == EMPTY else a if b == EMPTY else ("seq", a, b)


def alt(*options):
    """One of several options."""
    flat = set()
    for o in options:
        o = seq(o) if isinstance(o, str) else o
        flat |= o[1] if o[0] == "alt" else {o}
    flat.discard(NOTHING)
    return NOTHING if not flat else next(iter(flat)) if len(flat) == 1 else ("alt", frozenset(flat))


def many(part):
    return ("many", part)


def between(low, high, part):
    out = EMPTY
    for i in range(high):
        out = seq(part, out) if i >= high - low else alt(EMPTY, seq(part, out))
    return out


def rule(name):
    return ("rule", name)


@lru_cache(maxsize=None)
def can_end(g):
    kind = g[0]
    if kind == "seq":
        return can_end(g[1]) and can_end(g[2])
    if kind == "alt":
        return any(can_end(o) for o in g[1])
    return can_end(RULES[g[1]]) if kind == "rule" else kind in ("empty", "many")


@lru_cache(maxsize=None)
def allowed(g):
    """The characters that may come next."""
    kind = g[0]
    if kind == "chars":
        return g[1]
    if kind == "seq":
        return allowed(g[1]) | allowed(g[2]) if can_end(g[1]) else allowed(g[1])
    if kind == "alt":
        return frozenset().union(*(allowed(o) for o in g[1]))
    if kind == "many":
        return allowed(g[1])
    return allowed(RULES[g[1]]) if kind == "rule" else frozenset()


@lru_cache(maxsize=None)
def advance(g, c):
    """The grammar of what may follow once c has been read."""
    kind = g[0]
    if kind == "chars":
        return EMPTY if c in g[1] else NOTHING
    if kind == "seq":
        rest = _pair(advance(g[1], c), g[2])
        return alt(rest, advance(g[2], c)) if can_end(g[1]) else rest
    if kind == "alt":
        return alt(*(advance(o, c) for o in g[1]))
    if kind == "many":
        return _pair(advance(g[1], c), g)
    return advance(RULES[g[1]], c) if kind == "rule" else NOTHING


def matches(g, text):
    for c in text:
        g = advance(g, c)
    return can_end(g)


LETTERS = "abcçdefgğhıijklmnoöpqrsştuüvwxyz"
END = "\n"  # the model writes it when it is done


def json_grammar():
    """Any JSON text over the small alphabet of the model, on one line and without escapes."""
    space, digit = many(chars(" ")), chars("0123456789")
    comma = seq(space, ",", space)
    string = seq('"', many(chars(LETTERS + "0123456789 {}[]:,.-")), '"')
    integer = alt("0", seq(chars("123456789"), many(digit)))
    number = seq(alt(EMPTY, "-"), integer, alt(EMPTY, seq(".", digit, many(digit))))
    member = seq(string, space, ":", space, rule("value"))
    RULES["value"] = alt(
        string, number, "true", "false", "null",
        seq("{", space, alt(EMPTY, seq(member, many(seq(comma, member)), space)), "}"),
        seq("[", space, alt(EMPTY, seq(rule("value"), many(seq(comma, rule("value"))), space)), "]"))
    return seq(rule("value"), END)


PERSONS = ["ben", "sen", "o", "biz", "siz", "onlar"]
CASES = ["yalın", "belirtme", "yönelme", "bulunma", "ayrılma", "tamlayan", "araç"]
FIELDS = {"isim": ["kök", "çoğul", "sahip", "hal"], "fiil": ["kök", "olumsuz", "kişi"]}


def schema_grammar(flip=False, space="", max_stem=20):
    """Exactly the two kinds of object the model was trained to write.

    flip and space give schemas with the same content in a form the model has never seen: the fields
    after "tür" in reverse order, or a space after each colon and comma.
    """
    def one_of(words):
        return alt(*(f'"{w}"' for w in words))

    value = {"kök": seq('"', between(1, max_stem, chars(LETTERS)), '"'),
             "çoğul": alt("true", "false"), "olumsuz": alt("true", "false"),
             "sahip": alt("null", one_of(PERSONS)), "kişi": one_of(PERSONS), "hal": one_of(CASES)}
    objects = []
    for kind, names in FIELDS.items():
        parts = [f'{{"tür":{space}"{kind}"']
        for name in reversed(names) if flip else names:
            parts += [f',{space}"{name}":{space}', value[name]]
        objects.append(seq(*parts, "}", END))
    return alt(*objects)
