"""Translate a small function grammar to the same JSON tree accepted from a model."""

from lark import Lark, Transformer, UnexpectedInput
from lark.exceptions import VisitError

_GRAMMAR = Lark(
    r"""
?start: expr
?expr: expr "+" term -> plus
     | expr "-" term -> minus
     | term
?term: term "*" atom -> times
     | term "/" atom -> divide
     | atom
?atom: NAME "(" expr ("," expr)* ")" -> call
     | NAME -> field
     | NUMBER -> constant
     | "-" atom -> negative
     | "(" expr ")"
NAME: /[a-z][a-z0-9_]*(@[1-9][0-9]*)?/
%import common.NUMBER
%import common.WS
%ignore WS
""",
    parser="lalr",
)


class _Tree(Transformer):
    def field(self, a):
        return {"field": str(a[0])}

    def call(self, a):
        name, _, version = str(a[0]).partition("@")
        item = {"op": name, "args": a[1:]}
        if version:
            item["version"] = int(version)
        return item

    def constant(self, a):
        return float(a[0])

    def negative(self, a):
        return -a[0] if isinstance(a[0], float) else self.call(["neg", *a])

    def plus(self, a):
        return self.call(["add", *a])

    def minus(self, a):
        return self.call(["sub", *a])

    def times(self, a):
        return self.call(["mul", *a])

    def divide(self, a):
        return self.call(["safe_div", *a])


def parse(text):
    if len(text) > 4096:
        raise ValueError("Formula too long")
    try:
        return _Tree().transform(_GRAMMAR.parse(text))
    except (UnexpectedInput, VisitError, RecursionError) as exc:
        raise ValueError("Invalid formula syntax") from exc
