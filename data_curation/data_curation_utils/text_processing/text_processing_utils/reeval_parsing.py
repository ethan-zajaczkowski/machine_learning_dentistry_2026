import re
import pandas as pd

from data_curation.data_curation_utils.text_processing.text_processing_utils.word_parsing import record_string_changes


def normalize_re_eval(df: pd.DataFrame, text_col):
    """
    Normalize all variations of "re-evaluation" in `text_col` to "re-eval".
    Operates in-place on the DataFrame's `text_col` and returns the modified DataFrame.
    """
    df = df.copy()
    s = df[text_col]
    s_original = s.copy()

    patterns = [
        r"\bre\s+elvaluation\b",
        r"\bre\s+evaulation\b",
        r"\bre\s+evlauation\b",
        r"\breev\.?\b",
        r"\breeeeval\b"
    ]

    for pat in patterns:
        s = s.str.replace(pat, "re-eval", regex=True)

    # "reeval perio" → "perio re-eval"
    early_patterns = [
        (r"perio\s*reevaluation", "perio re-eval"),
        (r"reevaluation\s*perio", "perio re-eval"),
        (r"perio\s*reeval", "perio re-eval"),
        (r"reeval\s*perio", "perio re-eval"),
        (r"paro\s*reevaluation", "perio re-eval"),
        (r"reevaluation\s*paro", "perio re-eval"),
        (r"paro\s*reeval", "perio re-eval"),
        (r"reeval\s*paro", "perio re-eval"),
    ]
    for pat, repl in early_patterns:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 1) VERY EARLY: Match substrings anywhere, not just whole words ─────────────
    early_patterns = [
        # 1) any occurrence of "reevaluation"
        (r"reevaluation", "re-eval"),
        # 2) any occurrence of "reevalation"
        (r"reevalation", "re-eval"),
        # 3) any occurrence of "reevaluatin"
        (r"reevaluatin", "re-eval"),
        # 4) any occurrence of "reevaluayion"
        (r"reevaluayion", "re-eval"),
        # 5) any occurrence of "reevalutation"
        (r"reevalutation", "re-eval"),
        # 6) any occurrence of "reevalution"
        (r"reevalution", "re-eval"),
        # 7) any occurrence of "reevaluaiton"
        (r"reevaluaiton", "re-eval"),
        # 8) any occurrence of "reevalutaiton"
        (r"reevalutaiton", "re-eval"),
        # 9) any occurrence of "reeval" followed by letters (catches "reevaluate", etc.)
        (r"reeval[a-z]+", "re-eval"),
        # 10) any occurrence of "reeval" by itself
        (r"reeval", "re-eval"),
        # 11) NEW: Handle "reeeval" (extra 'e')
        (r"reeeval", "re-eval"),
        # 12) NEW: Handle "reealuation" and similar misspellings
        (r"reealuation", "re-eval"),
        (r"reeealuation", "re-eval"),
        (r"reeeluation", "re-eval"),
        # 13) NEW: Handle "reevlaluation" (letters mixed up)
        (r"reevlaluation", "re-eval"),
        # 14) NEW: Handle "reecaluation" (c instead of v)
        (r"reecaluation", "re-eval"),
    ]
    for pat, repl in early_patterns:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 2) EARLY: Handle space/hyphen variations - MOVED TO RUN EARLY ─────────
    # IMPORTANT: These patterns must come BEFORE other patterns that might create conflicts
    # FIXED: Reordered patterns - most specific first!
    space_hyphen = [
        # SPECIFIC PATTERNS FIRST (to avoid being overridden by broad patterns)
        (r"re\s+evaluation", "re-eval"),  # Handle "re evaluation" FIRST
        (r"re\s+evalution", "re-eval"),  # Handle "re evalution" FIRST

        # THEN the more general patterns
        (r"re\s*-\s*eval[u]?", "re-eval"),
        (r"re\s+eval\b", "re-eval"),  # FIXED: Added word boundary to be more specific
        (r"re\s+e\s*val\b", "re-eval"),  # FIXED: Added word boundary to stop over-matching
        (r"re-evval", "re-eval"),
        (r"re-val", "re-eval"),

        # Handle other spacing issues
        (r"re\s+evaulate", "re-eval"),
        (r"re\s+evaluat[ei]", "re-eval"),
        (r"re\s+evalua[lt]", "re-eval"),
    ]
    for pat, repl in space_hyphen:
        s = s.str.replace(pat, repl, regex=True)

    # ─── NEW SECTION: Handle "re-eval*" variations from image ─────────────────────
    # These patterns handle cases like "re-evalation", "re-evaltion", "re-evalluation", etc.
    re_eval_variations = [
        # Handle "re-evalation" → "re-eval"
        (r"re-evalation", "re-eval"),
        # Handle "re-evaluation" → "re-eval"
        (r"re-evaluation", "re-eval"),
        # Handle "re-evaltion" → "re-eval"
        (r"re-evaltion", "re-eval"),
        # Handle "re-evaltaion" → "re-eval"
        (r"re-evaltaion", "re-eval"),
        # Handle "re-evalluation" → "re-eval"
        (r"re-evalluation", "re-eval"),
        # Handle "re-evaluatio" → "re-eval"
        (r"re-evaluatio", "re-eval"),
        # Handle "re-evalution" → "re-eval"
        (r"re-evalution", "re-eval"),
        # Handle any "re-eval" + extra letters pattern (but not numbers)
        (r"re-eval[a-z]+", "re-eval"),
    ]
    for pat, repl in re_eval_variations:
        s = s.str.replace(pat, repl, regex=True)

    # Handle "re-eval" + numbers (like "re-eval1" → "re-eval")
    s = s.str.replace(r"re-eval\d+", "re-eval", regex=True)

    # Handle "re-eval-letter" patterns (like "re-eval-p" → "re-eval p")
    s = s.str.replace(r"re-eval-([a-z])", r"re-eval \1", regex=True)

    # ─── 3) EARLY: Any standalone "reevaluation" variants without hyphens ─────────
    standalone_reeval = [
        (r"reevaluation", "re-eval"),
        (r"reeval", "re-eval"),
        (r"reevalation", "re-eval"),
        (r"reevaluatin", "re-eval"),
        (r"reevaluayion", "re-eval"),
        (r"reevalutation", "re-eval"),
        (r"reevalution", "re-eval"),
        (r"reevaluaiton", "re-eval"),
        (r"reevalutaiton", "re-eval"),
        (r"reeval[a-z]+", "re-eval"),  # catch any "reeval…" string
    ]
    for pat, repl in standalone_reeval:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 4) NEW: Additional French variants from screenshots (substring match) ──────
    french_screenshots = [
        (r"réé[ac]l?u?ation", "re-eval"),
        (r"rééval(?:uation)?\s+paro", "perio re-eval"),  # FIXED: removed .*
        (r"réévaluation\s+parodontale?", "perio re-eval"),  # FIXED: removed .*
        (r"réévaluation\s+bouche\s+complète", "re-eval"),  # FIXED: removed .*
        (r"rééval(?:uation)?\s+annuel\s+paro", "perio re-eval"),  # FIXED: removed .*
        (r"ré-\s*évaluation", "re-eval"),
        (r"réévaluation\s+paro\s+re-eval", "perio re-eval"),  # FIXED: removed .*
        (r"réévaluation\s+parodontale?", "perio re-eval"),  # FIXED: removed .*
    ]
    for pat, repl in french_screenshots:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 5) Handle French variations of "re-évaluation" anywhere ─────────────────
    french_variations = [
        (r"réév(?:al|\.)?(?:uation)?", "re-eval"),
        (r"ré-éval(?:uation|uatio)?(?:n)?", "re-eval"),
        (r"ré-évaluation\s+\d+\s+mois", "re-eval"),  # FIXED: removed .*
        (r"ré-éval(?:uatio)?(?:n)?\s+paro|ré-éval(?:uatio)?(?:n)?\s+perio", "re-eval"),  # FIXED: removed .*
        (r"acquisition\s+ré-éval(?:uation)?", "re-eval"),  # FIXED: removed .*
        (r"\bs\s+réév(?:al)?(?:uation)?", "re-eval"),
        (r"\bc\s+réév(?:al)?(?:uation)?", "re-eval"),
        (r"e\s+données\s+réév(?:\.)?(?:al)?(?:uation)?", "re-eval"),
    ]
    for pat, repl in french_variations:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 6) "consultation pré-ortho" (unrelated to re-eval) ───────────────────────
    s = s.str.replace(r"consultation\s+pré-ortho", "consultation pre-ortho", regex=True)

    # ─── 7) Specific misspellings from images (substring match) ────────────────────
    specific_misspellings = [
        (r"perio\s+reevaulation", "perio re-eval"),  # FIXED: removed .*
        (r"reevalaua?tion\s+perio", "perio re-eval"),  # FIXED: removed .*
        (r"perio\s+reevlulation", "perio re-eval"),  # FIXED: removed .*
        (r"perio\s+reeaval", "perio re-eval"),  # FIXED: removed .*
        (r"6\s+week\s+re-evaluatution", "6 week re-eval"),
        (r"perio\s+re-evalutation", "perio re-eval"),  # FIXED: removed .*
        (r"1\s+year\s+re-eval\.\s+periodontic", "1 year re-eval periodontic"),
    ]
    for pat, repl in specific_misspellings:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 8) Incorrect hyphenation/spelling of "re-e-val" (substring match) ─────────
    hyphen_spelling = [
        (r"perio\s+re-ev[aeol][aeol]?", "perio re-eval"),  # FIXED: removed .*
        (r"r-eval\s+perio", "re-eval perio"),  # FIXED: removed .*
        (r"re-ev[aeol][aeol]?", "re-eval"),
        (r"r-eval", "re-eval"),
        (r"perio\s+re-ea?v[aeol][aeol]?", "perio re-eval"),  # FIXED: removed .*
        (r"perio\s+re-ev[aeol][aeol]?", "perio re-eval"),  # FIXED: removed .*
        (r"perio\s+re-ev[o]", "perio re-eval"),  # FIXED: removed .*
        (r"re-ev[o]", "re-eval"),
    ]
    for pat, repl in hyphen_spelling:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 9) Truncated/misspelled "re-eva*" variations (substring match) ───────────
    truncated_variations = [
        (r"paro\s+re-eva(?![l])", r"perio re-eval"),  # FIXED: removed .*
        (r"perio\s+re-eva(?![l])", r"perio re-eval"),  # FIXED: removed .*
        (r"re-eva(?![l])", "re-eval"),
    ]
    for pat, repl in truncated_variations:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 10) Edge-case fixes (substring match) ────────────────────────────────────
    edge_cases = [
        (r"ree\W*ual", "re-eval"),
        (r"rre[-_\s]?eval", "re-eval"),
        (r"re[-_\s]?evaluate", "re-eval"),
        (r"re[-_\s]?evaluation", "re-eval"),
    ]
    for pat, repl in edge_cases:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 11) Broad pattern to catch various misspellings (substring match) ────────
    broad_patterns = [
        (r"paro\s+re\+[ae]v[ae]l\s+t", r"perio re-eval"),  # FIXED: removed .*
        (r"perio\s+re\+[ae]v[ae]l\s+t", r"perio re-eval"),  # FIXED: removed .*
    ]
    for pat, repl in broad_patterns:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 12) Handle "reval" variations (substring match) ──────────────────────────
    s = s.str.replace(r"reval(?:uation)?", "re-eval", regex=True)

    # ─── 13) French variants from images (substring match) ────────────────────────
    s = s.str.replace(r"reev\.?\s+mesures\s+paro\.?", "perio re-eval", regex=True)

    # ─── 15) "charte paro revaluation" (substring match) ──────────────────────────
    s = s.str.replace(r"charte\s+re[-_\s]?val(?:uation)?", r"perio re-eval", regex=True)  # FIXED: removed .*

    # ─── 16) Reversed order patterns (substring match) ────────────────────────────
    reversed_order = [
        (r"reevalu[a-z]*\s+paro|reevalu[a-z]*\s+perio", r"perio re-eval"),  # FIXED: removed .*
        (r"paro\s+reevalu[a-z]*|perio\s+reevalu[a-z]*", r"perio re-eval"),  # Only direct adjacency
    ]
    for pat, repl in reversed_order:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 17) "re-evalua*" with suffixes (substring match) ─────────────────────────
    re_evalua = [
        (r"paro\s+re-evalua[a-z]*", r"perio re-eval"),  # Only direct adjacency
        (r"perio\s+re-evalua[a-z]*", r"perio re-eval"),  # Only direct adjacency
        (r"re-evalua[a-z]*", "re-eval"),
    ]
    for pat, repl in re_evalua:
        s = s.str.replace(pat, repl, regex=True)

    # ─── 18) Hyphenated combinations (substring match) ───────────────────────────
    s = s.str.replace(r"paro-?re?val", r"perio re-eval", regex=True)
    s = s.str.replace(r"perio-?re?val", r"perio re-eval", regex=True)

    # ─── 19) Split stuck-on reevaluation or anagrams (substring match) ────────────
    s = s.str.replace(r"([a-z0-9]+?)reeevaluation", r"\1 re-eval", regex=True)
    anags = ["reeval", "reevla", "reveal", "reevual", "reevalution", "reevaulation", "reevlulation"]
    pat_anag = "|".join(map(re.escape, anags))
    s = s.str.replace(rf"([a-z0-9]+?)({pat_anag})", r"\1 re-eval", regex=True)

    # ─── 20) Collapse standalone anagrams and variations ─────────────────────────
    anags.extend(["reval", "revaluation", "reeaval"])
    pat_anag = "|".join(map(re.escape, anags))
    s = s.str.replace(rf"(?:{pat_anag})", "re-eval", regex=True)

    # ─── 21) Normalize separators when "eval" appears (substring match) ───────────
    s = s.str.replace(r"re[:_\s-]?eval", "re-eval", regex=True)

    # ─── 22) Catch full evaluation family - MOVED TO END TO AVOID CONFLICTS ─────
    s = s.str.replace(r"ree?[-_\s]?evalu(?:ate|ation|tion|at)[a-z-]*", "re-eval", regex=True)
    s = s.str.replace(r"reval(?:uation|uate)[a-z-]*", "re-eval", regex=True)

    # NEW: Additional broad patterns to catch remaining misspellings
    s = s.str.replace(r"ree+[aei]*l[aiu]*[aet]*[aeit]*o?n?", "re-eval", regex=True)  # Catches many e/a/i variations
    s = s.str.replace(r"re\s*e+[aei]*[lv][aiu]*[aet]*[ei]*o?n?", "re-eval", regex=True)  # Spaced versions

    # ─── 23) Standardize French terms (substring match) ───────────────────────────
    s = s.str.replace(r"mesures\s+paro|mesures\s+perio", r"perio re-eval", regex=True)
    s = s.str.replace(r"revaluation\s+paro|revaluation\s+perio", r"perio re-eval", regex=True)  # FIXED: removed .*

    # ─── 24) Add spaces around punctuation when adjacent to "re-eval" (substring) ───
    punct_pattern = r"([/,;:.!?])"
    s = s.str.replace(rf"re-eval{punct_pattern}(\w)", r"re-eval \1 \2", regex=True)
    s = s.str.replace(rf"re-eval{punct_pattern}\s+(\w)", r"re-eval \1 \2", regex=True)
    s = s.str.replace(rf"(\w){punct_pattern}re-eval", r"\1 \2 re-eval", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}re-eval", r"\1 \2 re-eval", regex=True)

    # ─── 25) Remove standalone punctuation at the end of "re-eval" ──────────────────
    s = s.str.replace(r"re-eval[,;:.!?]+", "re-eval", regex=True)

    # ─── 26) Remove standalone punctuation at the beginning ────────────────────────
    s = s.str.replace(r"[,;:.!?]+re-eval", "re-eval", regex=True)

    # ─── 27) Remove "re-eval.réév." pattern (substring match) ─────────────────────
    s = s.str.replace(r"re-eval\.réév\.", "re-eval", regex=True)

    # ─── 28) Any non-word character followed by re-eval ───────────────────────────
    s = s.str.replace(r"[^\w\s]+re-eval", "re-eval", regex=True)

    # ─── 29) Parentheses around re-eval ───────────────────────────────────────────
    s = s.str.replace(r"\(re-eval\)", "re-eval", regex=True)
    s = s.str.replace(r"\(\s*\)", "", regex=True)  # Remove empty parentheses

    # ─── Tidy up extra spaces ────────────────────────────────────────────────
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "data collection normalization"
    )

    df[text_col] = s
    return df, word_diff