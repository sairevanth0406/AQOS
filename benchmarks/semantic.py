"""Conservative final-value checks for C12.7f. No model calls or code execution."""
from decimal import Decimal
import re

VERSION = "aqos-final-value-1"
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
INTEGER = r"-?[0-9]+"
TIME = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
TAG = r"[0-9]{5}"
SHAPES = {"math": NUMBER, "code": INTEGER, "reasoning": TIME, "context": TAG}
LABEL = r"(?i:(?:the )?(?:final answer|answer|result)(?: is |: *))"


def _question(case):
    return " ".join([m["content"] for m in case.get("history", []) if m["role"] == "user"]
                    + [case["prompt"]])


def _code_prefixes(question):
    yield r"(?i:(?:the )?output(?: is |: *)|(?:it|this) prints )"
    yield r"(?i:the integer (?:that this (?:code |expression )?evaluates to is )?)"
    match = re.fullmatch(r"Python 3(?: statement)?: (.+?) What .+", question)
    if not match:
        return
    snippet = match[1]
    forms = [snippet]
    if snippet.startswith("print(") and snippet.endswith(")"):
        forms.append(snippet[6:-1])
    for form in forms:
        # Permit whitespace around arithmetic operators, never inside quoted strings.
        literal = re.escape(form)
        if re.fullmatch(r"[0-9]+(?:[+*/%-][0-9]+)+", form):
            literal = " *".join(map(re.escape, re.split(r"([+*/%-])", form)))
        yield (rf"(?i:the expression )(?:{literal}|\x60{literal}\x60)"
               r"(?i: (?:evaluates to|will evaluate to|prints) )")


def _prefixes(task, question):
    yield LABEL
    if task == "code":
        yield from _code_prefixes(question)
    elif task == "reasoning" and "when does it end" in question.lower():
        yield r"(?i:the meeting ends at )"
    elif task == "context":
        yield r"(?i:(?:the )?tag(?: is |: *| ))"
        target = re.search(r"\btag for ([A-Za-z0-9_-]+)\b", question)
        if target:
            identifier = re.escape(target[1])
            yield rf"(?i:the tag for ){identifier}(?i: is )"
            yield rf"{identifier}(?i: has the tag )"


def _extract(task, question, text):
    """Extract exactly one assertion without seeing a key, model ID or review."""
    shape = SHAPES[task]
    if re.fullmatch(shape, text):
        return text, "bare"
    # Preserve leading zeroes. A clearly stated short tag can still be wrong.
    value = r"[0-9]+" if task == "context" else shape
    for prefix in ["", *_prefixes(task, question)]:
        match = re.fullmatch(prefix + rf"({value}|\x60{value}\x60)[.!]?", text)
        if match:
            return match[1].strip("\x60"), "single_assertion"
    return None, "unparsed"


def assess(case, answer, finish_reason):
    """Return a separate value verdict and an independent bare-format flag."""
    task, refs = case["task"], case["references"]
    if (task not in SHAPES or len(refs) != 1
            or not re.fullmatch(SHAPES[task], refs[0])):
        return dict(verdict="abstain", reason="unsupported", value=None, bare_format=None)
    text = answer.strip()
    if task == "math":
        text = text.replace("−", "-")
    bare = bool(re.fullmatch(SHAPES[task], text))
    if finish_reason != "stop":
        return dict(verdict="abstain", reason="incomplete", value=None, bare_format=bare)
    value, reason = _extract(task, _question(case), text)
    if value is None:
        return dict(verdict="abstain", reason=reason, value=None, bare_format=bare)
    matches = Decimal(value) == Decimal(refs[0]) if task == "math" else value == refs[0]
    return dict(verdict="correct" if matches else "wrong", reason=reason,
                value=value, bare_format=bare)
