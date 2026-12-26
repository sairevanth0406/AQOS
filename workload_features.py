"""Pre-decision numeric signals plus independent post-load tokenizer measurements."""
import re

SIGNALS = ("word_count", "question_count", "reasoning_cues", "code_cues",
           "math_cues", "has_context", "ambiguous_reference", "history_turns",
           "history_bytes", "requested_tokens", "short_answer")


def describe(prompt, context, history, limit):
    words = re.findall(r"\w+", prompt.casefold())
    def count(pattern):
        return len(re.findall(pattern, prompt, flags=re.I))
    requested = re.search(r"\b(\d{1,5})\s+tokens?\b", prompt, re.I)
    return dict(word_count=len(words), question_count=prompt.count("?"),
                reasoning_cues=count(r"\b(why|compare|prove|justify|reason|deduce|if|then|explain|infer)\b"),
                code_cues=count(r"\b(python|sql|function|class|code|def|return|algorithm|debug)\b|\x60{3}"),
                math_cues=count(r"\b(solve|calculate|equation|sum|product|percent)\b|\d\s*[-+*/%]"),
                has_context=int(bool(context)),
                ambiguous_reference=int(not context and not history and len(words)<9
                                        and bool(count(r"\b(it|that|this|above|same)\b"))),
                history_turns=len(history),
                history_bytes=sum(len(m["content"].encode()) for m in history),
                requested_tokens=min(limit,int(requested[1])) if requested else limit,
                short_answer=int(bool(count(r"\b(briefly|concise|only|one word|one number)\b"))))


def measure(model, messages):
    """Count message contents separately, without BOS or chat formatting."""
    counts = [len(model.tokenize(m["content"].encode(), add_bos=False)) for m in messages]
    return dict(content_tokens=sum(counts), history_tokens=sum(counts[:-1]),
                current_tokens=counts[-1])
