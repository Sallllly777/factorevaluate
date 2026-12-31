"""Translate a small explicit Fast Expression subset to version-pinned local trees."""

from lark import Lark, Transformer, UnexpectedInput
from lark.exceptions import VisitError

from ..compiler import compile_formula
from ..operators import DEFAULT
from ..registry import UNITS

LEGACY_VERSION = "brain_import@1"
VERSION = "brain_import@2"
ALIASES = {
    "rank": "cs_rank",
    "ts_delta": "delta",
    "ts_delay": "delay",
    "ts_std_dev": "ts_std",
    "ts_mean": "ts_mean",
    "ts_sum": "ts_sum",
    "ts_rank": "ts_rank",
    "if_else": "where",
    "abs": "abs",
    "sign": "sign",
    "log": "log",
    "max": "maximum",
    "min": "minimum",
    "is_nan": "is_nan",
    "ts_min": "ts_min",
    "ts_max": "ts_max",
    "ts_corr": "ts_corr",
    "ts_covariance": "ts_covariance",
    "ts_decay_linear": "ts_decay_linear",
    "ts_zscore": "ts_zscore",
    "zscore": "cs_zscore",
    "winsorize": "cs_winsorize",
}
NOTES = {
    "rank": "average ties, percentile on eligible names",
    "ts_rank": "average tied percentile at the last observation",
    "ts_std_dev": "sample standard deviation",
    "ts_decay_linear": "strict finite window with weights 1 through d",
    "ts_corr": "strict paired Pearson, constant inputs missing",
    "ts_covariance": "strict paired sample covariance",
    "ts_zscore": "sample standard deviation",
    "zscore": "eligible population standard deviation",
    "winsorize": "explicit k, population standard deviation",
    "is_nan": "active observations only",
    "returns": "local close-to-close adjusted return",
    "vwap": "daily amount / volume proxy, quarantine outside daily band by over one cent",
}
# Every additional alias is a local convention requiring explicit review. Stateful
# EMA and absolute change caps have no platform alias in this dialect.
EXTENSIONS = {
    "trade_when": (
        "trade_when",
        "terminal score only, exit before update, -1 disables exit, lost eligibility resets state",
    ),
    "ts_decay_exp_window": (
        "ts_decay_exp",
        "full window, normalized factor**lag, today's weight before normalization is 1",
    ),
    "signed_power": ("signed_power", "dimensionless base, preserve sign, positive scalar power"),
    "power": ("power", "dimensionless real power, invalid or nonfinite results become missing"),
    "ts_arg_max": ("ts_arg_max", "days since latest maximum, today is zero"),
    "ts_arg_min": ("ts_arg_min", "days since latest minimum, today is zero"),
    "ts_percentage": ("ts_quantile", "explicit probability, linear interpolation on a full window"),
    "ts_product": ("ts_product", "full dimensionless window, nonfinite result becomes missing"),
    "ts_step": ("ts_step", "global session counter broadcast on close, only () and (1) accepted"),
    "scale": ("cs_scale", "divide by eligible absolute sum, zero denominator becomes missing"),
    "or": ("or3", "three-valued OR, true takes priority over unknown"),
}
# These are the explicit BETA and RESI forms from worldquant-brain/factors.py.
REGRESSION = {
    0: ("ts_ols_resid", "lag 0, OLS with intercept, last observation residual"),
    2: ("ts_ols_slope", "lag 0, OLS with intercept, slope of y on x"),
}
EXTENDED_OPS = {name for name, _ in (*EXTENSIONS.values(), *REGRESSION.values())}


def dialect_version(registry):
    return VERSION if EXTENDED_OPS.intersection(registry.active) else LEGACY_VERSION


def grammar(arguments):
    return Lark(
        rf"""
start: binding* expr ";"?
binding: NAME "=" expr ";"
?expr: comparison | comparison "?" expr ":" expr -> ternary
?comparison: sum | sum CMP sum -> compare
?sum: product | sum "+" product -> add | sum "-" product -> sub
?product: atom | product "*" atom -> mul | product "/" atom -> div
?atom: NAME "(" {arguments} ")" -> call
    | NAME -> identifier
    | NUMBER -> constant
    | "-" atom -> neg
    | "(" expr ")"
?arg: NAME "=" expr -> keyword | expr
CMP: ">"|"<"|">="|"<="|"=="|"!="
NAME: /[A-Za-z][A-Za-z0-9_]*/
%import common.NUMBER
%import common.WS
%ignore WS
""",
        parser="lalr",
    )


_GRAMMARS = {
    LEGACY_VERSION: grammar('arg ("," arg)*'),
    VERSION: grammar('(arg ("," arg)*)?'),
}


def op(name, *args):
    return {"op": name, "args": list(args)}


class Translate(Transformer):
    def __init__(self, fields, registry):
        super().__init__()
        self.fields = fields
        self.registry = registry
        self.bound = {}
        self.missing = set()
        self.unsupported = set()
        self.notes = {}
        self.read = set()
        self.referenced = set()
        self.extended = dialect_version(registry) == VERSION
        self.states = []

    def numeric(self, x):
        if isinstance(x, dict) and x.get("op") in ("gt", "is_nan", "or3"):
            self.notes["predicate"] = "numeric true=1, false=0, unknown remains missing"
            return op("where", x, 1, 0)
        return x

    def start(self, items):
        if self.states and (len(self.states) != 1 or self.states[0] is not items[-1]):
            self.unsupported.add("trade_when:terminal_only")
        return self.numeric(items[-1])

    def binding(self, items):
        key = str(items[0])
        if (
            key in self.bound
            or key in self.fields
            or key in ALIASES
            or (self.extended and (key in EXTENSIONS or key == "ts_regression"))
            or key in self.referenced
            or key in {"vwap", "NaN"}
        ):
            raise ValueError(f"Shadowing or forward reference: {key}")
        self.bound[key] = items[1]

    def identifier(self, items):
        name = str(items[0])
        if name in self.bound:
            return self.bound[name]
        self.referenced.add(name)
        if name == "NaN":
            self.unsupported.add("NaN literal")
        if name in NOTES:
            self.notes[name] = NOTES[name]
        local = "daily_vwap_proxy" if name == "vwap" else name
        if local not in self.fields and name != "NaN":
            self.missing.add(name)
        self.read.add(local)
        return {"field": local}

    def constant(self, items):
        return float(items[0])

    def neg(self, items):
        x = items[0]
        return -x if isinstance(x, float) else op("neg", self.numeric(x))

    def add(self, items):
        x, y = items
        return (
            x + y
            if isinstance(x, float) and isinstance(y, float)
            else op("add", self.numeric(x), self.numeric(y))
        )

    def sub(self, items):
        x, y = items
        return (
            x - y
            if isinstance(x, float) and isinstance(y, float)
            else op("sub", self.numeric(x), self.numeric(y))
        )

    def mul(self, items):
        x, y = items
        return (
            x * y
            if isinstance(x, float) and isinstance(y, float)
            else op("mul", self.numeric(x), self.numeric(y))
        )

    def div(self, items):
        self.notes["/"] = "zero denominator becomes missing"
        x, y = items
        if isinstance(x, float) and isinstance(y, float):
            if not y:
                raise ValueError("Constant division by zero")
            return x / y
        # Only audited denominator stabilizers may inherit an explicit unit.
        if (
            isinstance(y, dict)
            and y.get("op") == "add"
            and y["args"][1] in (1e-12, 0.001)
            and not self.missing
            and not self.unsupported
        ):
            denom, eps = y["args"]
            unit = compile_formula(denom, self.fields, self.registry).root.dimension
            for name in ("price", "money", "shares"):
                if UNITS[name] == unit:
                    self.notes[f"epsilon_{name}"] = f"denominator epsilon expressed in {name}"
                    y = op("add", denom, {"literal": eps, "unit": name})
        return op("safe_div", self.numeric(x), self.numeric(y))

    def ternary(self, items):
        return op("where", *items)

    def compare(self, items):
        x, cmp, y = items
        if cmp in (">", "<"):
            return op("gt", x, y) if cmp == ">" else op("gt", y, x)
        if cmp in (">=", "<="):
            opposite = op("gt", y, x) if cmp == ">=" else op("gt", x, y)
            return op("gt", op("where", opposite, 0, 1), 0)
        # gt and where both preserve unknown predicates.
        yes, no = (1, 0) if cmp == "!=" else (0, 1)
        return op("gt", op("where", op("gt", x, y), yes, op("where", op("gt", y, x), yes, no)), 0)

    def keyword(self, items):
        return str(items[0]), items[1]

    def extended_call(self, name, args):
        """Only accept audited parameter lists. Never supply a platform default."""
        target = note = None
        if name == "ts_regression":
            if (
                len(args) == 5
                and all(isinstance(a, tuple) for a in args[3:])
                and {a[0] for a in args[3:]} == {"lag", "rettype"}
            ):
                params = dict(args[3:])
                mode = params["rettype"]
                if params["lag"] == 0 and isinstance(mode, float) and mode in REGRESSION:
                    target, note = REGRESSION[mode]
                    args = args[:3]
        else:
            target, note = EXTENSIONS[name]
            if name == "ts_step":
                if args not in ([], [1]):
                    target = None
                else:
                    self.read.add("close")
                    if "close" not in self.fields:
                        self.missing.add("close")
                    args = [{"field": "close"}]
            elif name in ("ts_percentage", "ts_decay_exp_window"):
                keyword = "percentage" if name == "ts_percentage" else "factor"
                if len(args) != 3:
                    target = None
                elif isinstance(args[2], tuple) and args[2][0] == keyword:
                    args = [*args[:2], args[2][1]]
        if not target or any(isinstance(a, tuple) for a in args):
            self.unsupported.add(name + ":parameters")
        elif target not in self.registry.active:
            self.unsupported.add(name)
        else:
            self.notes[name] = note
            if name in ("trade_when", "or"):
                # Preserve three-valued predicates and the exit-only -1 sentinel.
                value = op(target, *args)
                if name == "trade_when":
                    self.states.append(value)
                return value
            return op(target, *(self.numeric(a) for a in args))
        return op(name, *args)

    def call(self, items):
        name = str(items[0])
        args = items[1:]
        if self.extended and (name in EXTENSIONS or name == "ts_regression"):
            return self.extended_call(name, args)
        if name not in ALIASES or not args:
            self.unsupported.add(name)
            return op(name, *args)
        if name in NOTES:
            self.notes[name] = NOTES[name]
        if any(isinstance(a, tuple) for a in args):
            if (
                name == "winsorize"
                and len(args) == 2
                and not isinstance(args[0], tuple)
                and isinstance(args[1], tuple)
                and args[1][0] == "std"
            ):
                args = [args[0], args[1][1]]
            else:
                self.unsupported.add(name + ":keyword")
        if name == "if_else":
            h, l, c = ({"field": k} for k in ("high", "low", "close"))
            if args == [op("gt", h, l), op("safe_div", op("sub", c, l), op("sub", h, l)), 0.5]:
                self.notes["close_location"] = "reject invalid OHLC, flat bar=0.5, anchor invariant"
                return op("close_location", h, l, c)
        if name == "log" and self.fields.get("volume") == "shares":
            volume = {"field": "volume"}
            if args == [volume] or args == [op("add", volume, 1.0)]:
                self.notes["log_volume"] = "normalize volume by one share before taking logarithms"
                scaled = op("safe_div", volume, {"literal": 1, "unit": "shares"})
                args = [scaled if args == [volume] else op("add", scaled, 1)]
        return op(
            ALIASES[name],
            *(a if name == "if_else" and i == 0 else self.numeric(a) for i, a in enumerate(args)),
        )


def translate(text, fields, registry=DEFAULT):
    """Return a reviewable translation. A blocked expression has no executable tree."""
    version = dialect_version(registry)
    result = {"source": text, "dialect": version, "status": "invalid", "notes": {}}
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        return {**result, "error": "Expected 1..4096 characters"}
    translator = Translate(fields, registry)
    try:
        raw = translator.transform(_GRAMMARS[version].parse(text))
        result.update(
            missing=sorted(translator.missing),
            unsupported=sorted(translator.unsupported),
            fields=sorted(translator.read),
            notes=translator.notes,
        )
        if translator.missing or translator.unsupported:
            result["status"] = "missing_data" if translator.missing else "unsupported"
            return result
        plan = compile_formula(raw, fields, registry)
        result.update(
            tree=plan.root.tree(),
            formula_id=plan.root.digest,
            history=plan.root.history,
            status="local_semantics" if translator.notes else "mapped",
        )
    except UnexpectedInput as exc:
        result.update(status="unsupported", error=f"Syntax not supported at {exc.line}:{exc.column}")
    except (VisitError, ValueError, RecursionError) as exc:
        result["error"] = str(getattr(exc, "orig_exc", exc))[:200]
    return result


def convert_batch(formulas, fields, *, accept_local=False, registry=DEFAULT):
    """Separate review from execution. No partial conversion on the run path."""
    if not isinstance(formulas, dict) or not 1 <= len(formulas) <= 64:
        raise ValueError("Expected 1-64 named expressions")
    results = {k: translate(v, fields, registry) for k, v in formulas.items()}
    allowed = {"mapped", "local_semantics"} if accept_local else {"mapped"}
    blocked = {k: item["status"] for k, item in results.items() if item["status"] not in allowed}
    if blocked:
        raise ValueError(f"Review BRAIN translation before running: {blocked}")
    return {k: item["tree"] for k, item in results.items()}, results
