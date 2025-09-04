#rewriter
from transformers import pipeline
from typing import Optional

# Lazily loaded pipelines (so we don't blow RAM at import time)
_text_gen: Optional[pipeline] = None
_summarizer: Optional[pipeline] = None

def _get_text_gen():
    global _text_gen
    if _text_gen is None:
        # Smaller than gpt2 → easier on Spaces
        _text_gen = pipeline(
            "text-generation",
            model="distilgpt2",
            device=-1,
        )
        # Some GPT-2 family tokenizers lack a pad token
        tok = _get_text_gen().tokenizer
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token_id = tok.eos_token_id
    return _text_gen

def _get_summarizer():
    global _summarizer
    if _summarizer is None:
        # Much lighter than facebook/bart-large-cnn
        _summarizer = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-12-6",
            device=-1,
        )
    return _summarizer

def rewrite_text(text: str, tone: str) -> str:
    if not text.strip():
        return ""
    prompt = f"Rewrite the following text in a {tone} tone while keeping the meaning:\n\n{text}"
    gen = _get_text_gen()
    out = gen(
        prompt,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.7,
        pad_token_id=gen.tokenizer.pad_token_id,
    )
    return out[0]["generated_text"]

def summarize_text(text: str) -> str:
    if not text or len(text.split()) < 8:
        return text  # too short to summarize—just return as-is
    try:
        summ = _get_summarizer()(
            text, max_length=80, min_length=25, do_sample=False
        )
        return summ[0]["summary_text"]
    except Exception:
        # Never crash the UI
        return ""
        