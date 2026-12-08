import math
import re
import zlib
from collections import Counter
import numpy as np
import pandas as pd

_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_ALPHA_RE = re.compile(r"[A-Za-z]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+(?:['’](?:t|s|re|ve|ll|d|m))\b", re.IGNORECASE)
_HYPHEN_WORD_RE = re.compile(r"[A-Za-z]-[A-Za-z]")
_EM_SPACED_RE = re.compile(r"\s\u2014\s")
_EM_TIGHT_RE = re.compile(r"\S\u2014\S")

DISCOURSE_MARKERS = [
    "however", "rather", "yet", "indeed", "notably", "crucially",
    "ultimately", "essentially", "moreover", "furthermore", "thus", "therefore",
    "perhaps", "simply", "actually", "specifically", "fundamentally", "particularly",
    "meanwhile", "because", "while", "though", "although", "whereas",
    "despite", "beyond", "within", "across", "often", "merely",
    "precisely", "effectively", "instead", "still", "whether", "neither",
]
_DISCOURSE_PATS = {w: re.compile(rf"\b{w}\b", re.IGNORECASE) for w in DISCOURSE_MARKERS}

PRONOUN_GROUPS = {
    "pron_1pl": re.compile(r"\b(?:we|our|us|ours|ourselves)\b", re.IGNORECASE),
    "pron_1sg": re.compile(r"\b(?:i|me|my|mine|myself)\b", re.IGNORECASE),
    "pron_2": re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.IGNORECASE),
    "pron_it": re.compile(r"\b(?:it|its|itself)\b", re.IGNORECASE),
    "pron_they": re.compile(r"\b(?:they|them|their|theirs|themselves)\b", re.IGNORECASE),
    "pron_one": re.compile(r"\b(?:one|one's|one’s)\b", re.IGNORECASE),
}

CLAUSE_PATS = {
    "oxford_and": re.compile(r",\s+and\b", re.IGNORECASE),
    "comma_but": re.compile(r",\s+but\b", re.IGNORECASE),
    "comma_which": re.compile(r",\s+which\b", re.IGNORECASE),
    "comma_while": re.compile(r",\s+while\b", re.IGNORECASE),
    "comma_or": re.compile(r",\s+or\b", re.IGNORECASE),
    "not_only": re.compile(r"\bnot\s+(?:only|just|merely)\b", re.IGNORECASE),
    "that_is": re.compile(r"\bthat\s+is\b", re.IGNORECASE),
    "in_other_words": re.compile(r"\bin\s+other\s+words\b", re.IGNORECASE),
    "as_a_result": re.compile(r"\bas\s+a\s+result\b", re.IGNORECASE),
    "for_example": re.compile(r"\b(?:for\s+example|for\s+instance)\b", re.IGNORECASE),
    "passive_be": re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+ed\b", re.IGNORECASE),
    "modal_verbs": re.compile(r"\b(?:can|could|may|might|must|shall|should|will|would)\b", re.IGNORECASE),
    "hedge_words": re.compile(r"\b(?:seem|seems|appear|appears|likely|often|tend|tends|generally|typically|largely|roughly|approximately)\b", re.IGNORECASE),
}

SENT_START_WORDS = ["the", "in", "this", "it", "when", "while", "yet", "however", "by", "a", "for", "as"]

SUFFIX_PATS = {
    "suf_tion": re.compile(r"\b[a-z]+(?:tion|sion)\b"),
    "suf_ment": re.compile(r"\b[a-z]+ment\b"),
    "suf_ity": re.compile(r"\b[a-z]+(?:ity|ty)\b"),
    "suf_ness": re.compile(r"\b[a-z]+ness\b"),
    "suf_ly": re.compile(r"\b[a-z]{3,}ly\b"),
    "suf_ing": re.compile(r"\b[a-z]{3,}ing\b"),
    "suf_ed": re.compile(r"\b[a-z]{3,}ed\b"),
    "suf_ive_ous": re.compile(r"\b[a-z]{3,}(?:ive|ous)\b"),
}


def _shannon_entropy(items):
    n = len(items)
    if n == 0:
        return 0.0
    counts = Counter(items)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _mattr(tokens, window=30):
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    vals = [len(set(tokens[i : i + window])) / window for i in range(n - window + 1)]
    return float(np.mean(vals))


def extract_single_text_features(text: str) -> dict:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    t_strip = text.strip()
    n_chars = len(t_strip)
    k_char = max(n_chars, 1) / 1000.0

    raw_words = t_strip.split()
    n_words = len(raw_words)
    k_word = max(n_words, 1) / 1000.0

    alpha_words = _ALPHA_RE.findall(t_strip)
    lower_words = [w.lower() for w in alpha_words]
    n_alpha = max(len(lower_words), 1)
    word_lens = [len(w) for w in alpha_words] if alpha_words else [0]

    # Sentences
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(t_strip) if s.strip()]
    if not sents:
        sents = [t_strip]
    n_sents = len(sents)
    sent_word_lens = [len(s.split()) for s in sents]
    sent_char_lens = [len(s) for s in sents]
    avg_sent_len = float(np.mean(sent_word_lens))
    std_sent_len = float(np.std(sent_word_lens)) if n_sents > 1 else 0.0

    f = {}
    # === Group A: Length & Structural Rhythm ===
    f["n_chars"] = float(n_chars)
    f["n_words"] = float(n_words)
    f["n_sents"] = float(n_sents)
    f["log_n_words"] = math.log1p(n_words)
    f["avg_word_len"] = float(np.mean(word_lens))
    f["std_word_len"] = float(np.std(word_lens))
    f["max_word_len"] = float(max(word_lens))
    f["pct_word_le3"] = sum(1 for l in word_lens if l <= 3) / n_alpha
    f["pct_word_ge7"] = sum(1 for l in word_lens if l >= 7) / n_alpha
    f["pct_word_ge10"] = sum(1 for l in word_lens if l >= 10) / n_alpha
    f["avg_sent_len"] = avg_sent_len
    f["std_sent_len"] = std_sent_len
    f["min_sent_len"] = float(min(sent_word_lens))
    f["max_sent_len"] = float(max(sent_word_lens))
    f["sent_len_cv"] = std_sent_len / max(avg_sent_len, 1e-5)
    f["sent_len_range"] = float(max(sent_word_lens) - min(sent_word_lens))
    f["first_sent_len_ratio"] = sent_word_lens[0] / max(avg_sent_len, 1e-5)
    f["last_sent_len_ratio"] = sent_word_lens[-1] / max(avg_sent_len, 1e-5)
    f["chars_per_word"] = n_chars / max(n_words, 1)

    # === Group B: Unicode & Typographic Invariants ===
    c_em = t_strip.count("\u2014")
    c_em_sp = len(_EM_SPACED_RE.findall(t_strip))
    c_em_ti = len(_EM_TIGHT_RE.findall(t_strip))
    c_en = t_strip.count("\u2013")
    c_dh = t_strip.count("--")
    c_hy = len(_HYPHEN_WORD_RE.findall(t_strip))
    c_cdq = t_strip.count("\u201c") + t_strip.count("\u201d")
    c_sdq = t_strip.count('"')
    c_cap = t_strip.count("\u2018") + t_strip.count("\u2019")
    c_sap = t_strip.count("'")
    c_uell = t_strip.count("\u2026")
    c_aell = t_strip.count("...")
    c_semi = t_strip.count(";")
    c_col = t_strip.count(":")
    c_par = t_strip.count("(")
    c_brk = t_strip.count("[")
    c_exc = t_strip.count("!")
    c_qst = t_strip.count("?")
    c_com = t_strip.count(",")
    c_per = t_strip.count(".")
    c_non_ascii = sum(1 for ch in t_strip if ord(ch) > 127)
    c_digits = sum(1 for ch in t_strip if ch.isdigit())
    c_upper = sum(1 for ch in t_strip if ch.isupper())
    c_nl = t_strip.count("\n")

    f["em_dash_rate"] = c_em / k_char
    f["em_dash_spaced_rate"] = c_em_sp / k_char
    f["em_dash_tight_rate"] = c_em_ti / k_char
    f["em_dash_spaced_share"] = c_em_sp / max(c_em, 1) if c_em > 0 else -1.0
    f["en_dash_rate"] = c_en / k_char
    f["double_hyphen_rate"] = c_dh / k_char
    f["hyphen_word_rate"] = c_hy / k_char
    f["curly_dquote_rate"] = c_cdq / k_char
    f["straight_dquote_rate"] = c_sdq / k_char
    f["curly_dquote_share"] = c_cdq / max(c_cdq + c_sdq, 1) if (c_cdq + c_sdq) > 0 else -1.0
    f["curly_apos_rate"] = c_cap / k_char
    f["straight_apos_rate"] = c_sap / k_char
    f["curly_apos_share"] = c_cap / max(c_cap + c_sap, 1) if (c_cap + c_sap) > 0 else -1.0
    f["has_any_curly"] = float((c_cdq + c_cap) > 0)
    f["has_any_straight_q"] = float((c_sdq + c_sap) > 0)
    f["has_tight_emdash"] = float(c_em_ti > 0)
    f["has_spaced_emdash"] = float(c_em_sp > 0)
    f["ellipsis_unicode_rate"] = c_uell / k_char
    f["ellipsis_ascii_rate"] = c_aell / k_char
    f["semicolon_rate"] = c_semi / k_char
    f["colon_rate"] = c_col / k_char
    f["parens_rate"] = c_par / k_char
    f["bracket_rate"] = c_brk / k_char
    f["exclam_rate"] = c_exc / k_char
    f["question_rate"] = c_qst / k_char
    f["comma_rate"] = c_com / k_char
    f["comma_per_sent"] = c_com / max(n_sents, 1)
    f["punct_total_rate"] = (c_com + c_per + c_semi + c_col + c_em + c_par + c_qst + c_exc) / k_char
    f["non_ascii_rate"] = c_non_ascii / k_char
    f["digit_rate"] = c_digits / k_char
    f["upper_rate"] = c_upper / k_char
    f["newline_count"] = float(c_nl)
    f["allcaps_rate"] = sum(1 for w in alpha_words if len(w) >= 2 and w.isupper()) / n_alpha
    # Mid-sentence capitalized words (proper noun / technical density)
    mid_caps = 0
    for s in sents:
        sw = _ALPHA_RE.findall(s)
        if len(sw) > 1:
            mid_caps += sum(1 for w in sw[1:] if w[0].isupper())
    f["mid_sent_cap_rate"] = mid_caps / n_alpha

    # === Group C: Lexical Richness, Entropy & Compression ===
    wc = Counter(lower_words)
    V = len(wc)
    f["ttr"] = V / n_alpha
    f["root_ttr"] = V / math.sqrt(n_alpha)
    f["log_ttr"] = math.log(max(V, 1)) / max(math.log(max(n_alpha, 2)), 1e-5)
    f["mattr_30"] = _mattr(lower_words, 30)
    hapax = sum(1 for c in wc.values() if c == 1)
    dis = sum(1 for c in wc.values() if c == 2)
    f["hapax_ratio"] = hapax / n_alpha
    f["dis_ratio"] = dis / n_alpha
    # Yule's K
    m2 = sum((freq ** 2) * count for freq, count in Counter(wc.values()).items())
    f["yules_k"] = 1e4 * (m2 - n_alpha) / max(n_alpha ** 2, 1)
    f["char_entropy"] = _shannon_entropy(t_strip)
    f["word_entropy"] = _shannon_entropy(lower_words)
    raw_bytes = t_strip.encode("utf-8")
    f["zlib_ratio"] = len(zlib.compress(raw_bytes, level=6)) / max(len(raw_bytes), 1)
    # Bigram repeat ratio
    bigrams = list(zip(lower_words[:-1], lower_words[1:]))
    f["bigram_unique_ratio"] = len(set(bigrams)) / max(len(bigrams), 1)
    # Readability (Coleman-Liau & ARI)
    L_per_100 = (sum(word_lens) / n_alpha) * 100.0
    S_per_100 = (n_sents / max(n_words, 1)) * 100.0
    f["coleman_liau"] = 0.0588 * L_per_100 - 0.296 * S_per_100 - 15.8
    f["ari"] = 4.71 * (sum(word_lens) / n_alpha) + 0.5 * avg_sent_len - 21.43

    # === Group D: Syntactic, Contraction, Pronoun & Morphological Ratios ===
    f["contraction_rate"] = len(_CONTRACTION_RE.findall(t_strip)) / k_word
    for name, pat in PRONOUN_GROUPS.items():
        f[name] = len(pat.findall(t_strip)) / k_word
    for name, pat in CLAUSE_PATS.items():
        f[name] = len(pat.findall(t_strip)) / k_word
    lower_joined = " ".join(lower_words)
    for name, pat in SUFFIX_PATS.items():
        f[name] = len(pat.findall(lower_joined)) / n_alpha

    # Sentence-start lexical patterns
    starts = [_ALPHA_RE.findall(s)[0].lower() for s in sents if _ALPHA_RE.findall(s)]
    n_st = max(len(starts), 1)
    for sw in SENT_START_WORDS:
        f[f"start_{sw}"] = sum(1 for x in starts if x == sw) / n_st
    f["start_unique_ratio"] = len(set(starts)) / n_st

    # === Group E: Forensic LLM Discourse & Signature Lexicon ===
    for w, pat in _DISCOURSE_PATS.items():
        f[f"kw_{w}"] = len(pat.findall(t_strip)) / k_word

    return f


def extract_stylometry_df(texts) -> pd.DataFrame:
    rows = [extract_single_text_features(t) for t in texts]
    return pd.DataFrame(rows).astype(np.float32)


if __name__ == "__main__":
    df = pd.read_csv(r"D:\kaggle_name_that_llm\data\train.csv")
    feats = extract_stylometry_df(df["text"])
    print(f"Extracted stylometry matrix shape: {feats.shape}")
    print("NaN count:", int(feats.isna().sum().sum()))
