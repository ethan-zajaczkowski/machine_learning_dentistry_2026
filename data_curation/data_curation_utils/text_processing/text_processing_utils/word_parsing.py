import re
from typing import Set
import pandas as pd

## ----- Record All String Changes ----- ##

def record_string_changes(original_series, final_series, function_name=""):
    """ Record and display changes made as a result of the word standardization """

    transformations = []

    # Capture changes
    for original, final in zip(original_series, final_series):
        if original != final:
            transformations.append(f"'{original}' → '{final}'")

    total_changes = len(transformations)
    unique_changes = len(set(transformations))

    # Count unique words before and after
    original_unique_words = (
        original_series
        .fillna("")
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    final_unique_words = (
        final_series
        .fillna("")
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    word_difference = final_unique_words - original_unique_words

    # Print comprehensive stats
    print(f"\n{function_name} Results:")
    print("+" + "-" * 15 + "+" + "-" * 15 + "+" + "-" * 15 + "+" + "-" * 15 + "+")
    print(f"| {'Unique Changes':<13} | {'Original Words':<13} | {'Final Words':<13} | {'Difference':<13} |")
    print("+" + "-" * 15 + "+" + "-" * 15 + "+" + "-" * 15 + "+" + "-" * 15 + "+")
    print(f"| {unique_changes:<13} | {original_unique_words:<13} | {final_unique_words:<13} | {word_difference:<13} |")
    print("+" + "-" * 15 + "+" + "-" * 15 + "+" + "-" * 15 + "+" + "-" * 15 + "+")

    return transformations, total_changes, unique_changes, original_unique_words, final_unique_words, word_difference


## ----- Acquisition ----- ##

def normalize_acquisition(df, text_col: str = "exam_type"):
    """ Normalize all variations of "acquisition". Also handle case of "a donnees", which means "acquisition donnees". """

    df = df.copy()

    # Add back the preprocessing steps
    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r"^a donnees$", "acquisition donnees", regex=True)         # 1) "a donnees" → "acquisition donnees"
    s = s.str.replace(r"\bac\.([^\s]+)", r"acquisition \1", regex=True)          # 2) ac.<suffix> → "acquisition <suffix>"
    s = s.str.replace(r"\bac\.?\b", "acquisition", regex=True)                   # 3) standalone "ac" or "ac." → "acquisition"
    s = s.str.replace(r"\beacquisition\b", "acquisition", regex=True)            # 4) fix eaquisition → acquisition
    s = s.str.replace(r"\bacq[^\s]*\.(?=\S)", "acquisition ", regex=True)        # 5) split off stuck-on dot e.g. "acqui.donnees"
    s = s.str.replace(r"\b(?:e?aqui|acq)[^\s]*\b", "acquisition", regex=True)    # 6) catch any token starting with acq… or aqui… → "acquisition"

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # Handle punctuation after "acquisition"
    s = s.str.replace(rf"acquisition{punct_pattern}(\w)", r"acquisition \1 \2", regex=True)
    s = s.str.replace(rf"acquisition{punct_pattern}\s+(\w)", r"acquisition \1 \2", regex=True)

    # Handle punctuation before "acquisition"
    s = s.str.replace(rf"(\w){punct_pattern}acquisition", r"\1 \2 acquisition", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}acquisition", r"\1 \2 acquisition", regex=True)

    # Remove standalone punctuation at the end of "acquisition" (when not followed by another word)
    s = s.str.replace(r'\bacquisition[,;:.!?]+(\s|$)', r'acquisition\1', regex=True)

    # Remove standalone punctuation at the beginning (when not preceded by a word)
    s = s.str.replace(r'(^|\s)[,;:_.!?]+acquisition\b', r'\1acquisition', regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function - unpack all 6 return values
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "acquisition normalization"
    )

    df[text_col] = s

    return df, word_diff


## ----- Data Collection ----- ##

def normalize_data_collection(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of data collection. """

    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\b(?:daata|dfata|datac)\b", "data", regex=True)                                   # 1) Fix "data" misspellings first
    s = s.str.replace(r"\bdc\b", "data collection", regex=True)                                           # 2) Handle "dc" abbreviation → "data collection"
    s = s.str.replace(r"\bdata\s+collect(?:6ion|ion|in|iom|tion|6|$)", "data collection", regex=True)     # 3) Fix "data collect" variations (without "ion" ending) → "data collection"
    s = s.str.replace(r"\bdata\s+collect\b", "data collection", regex=True)
    s = s.str.replace(r"\bdata\s+coll\b", "data collection", regex=True)                                  # 4) Fix "data coll" (incomplete) → "data collection"

    # 5) Fix "collection" misspellings when preceded by "data"
    collection_variants = [
        "collectoin", "collction", "collestion", "colletion", "colection",
        "collecltion", "collectiom", "collect6ion", "colecltion"
    ]

    for variant in collection_variants:
        s = s.str.replace(rf"\bdata\s+{re.escape(variant)}\b", "data collection", regex=True)

    s = s.str.replace(r"\bdata\s+coll[a-z]*\b", "data collection", regex=True)

    # 6) Handle standalone misspelled "collection" words that should be "data collection"
    standalone_collection_pattern = r"\b(?:collectoin|collction|collestion|colletion|colection|collecltion|collectiom|collect6ion)\b"
    s = s.str.replace(standalone_collection_pattern, "data collection", regex=True)

    # 7) Split off stuck-on punctuation e.g. "data collection.something"
    s = s.str.replace(r"\bdata\s+collection[^\s]*\.(?=\S)", "data collection ", regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # Handle punctuation after "data collection"
    s = s.str.replace(rf"data collection{punct_pattern}(\w)", r"data collection \1 \2", regex=True)
    s = s.str.replace(rf"data collection{punct_pattern}\s+(\w)", r"data collection \1 \2", regex=True)

    # Handle punctuation before "data collection"
    s = s.str.replace(rf"(\w){punct_pattern}data collection", r"\1 \2 data collection", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}data collection", r"\1 \2 data collection", regex=True)

    # Remove standalone punctuation at the end of "data collection"
    s = s.str.replace(r'\bdata collection[,;:.!?]+(\s|$)', r'data collection\1', regex=True)

    # Remove standalone punctuation at the beginning
    s = s.str.replace(r'(^|\s)[,;:_.!?]+data collection\b', r'\1data collection', regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function - unpack all 6 return values
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "data collection normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Perio ----- ##

def normalize_perio(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "perio" """
    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r"\bperiom\b", "perio", regex=True)                  # 1) Handle "periom" variations (extra 'm')
    s = s.str.replace(r"\bparo\b", "perio", regex=True)                    # 2) Handle standalone "paro" → "perio" (must come before paro* patterns)
    s = s.str.replace(r"\bperi\b", "perio", regex=True)                    # 3) Handle exact "peri" → "perio"
    s = s.str.replace(r"\bpario\b", "perio", regex=True)                   # 4) Handle "pario" variations (misspelling of perio)
    s = s.str.replace(r"\bpero\b", "perio", regex=True)                    # 5) Handle "pero" variations (missing 'i')
    s = s.str.replace(r"\bparo\w+", "perio", regex=True)                   # 6) Handle all remaining paro* variations (paro-eval, parogramme, etc.) This comes after standalone "paro" to avoid conflicts
    s = s.str.replace(r"\bparodont\w*", "perio", regex=True)               # 7) Handle all parodont* variations (parodontal, parodontie, etc.)
    s = s.str.replace(r"\bparondont\w*", "perio", regex=True)              # 8) Handle parondont* variations (missing 'do')
    s = s.str.replace(r"\bperiod\b", "perio", regex=True)                  # 9) Handle "period" variations (period assess, period re-eval, etc.)
    s = s.str.replace(r"\bpre\b", "perio", regex=True)                     # 10) Handle "pre" when it's clearly meant to be "perio" (like "pre (period re-eval)")
    s = s.str.replace(r"\b-paro\w*", "perio", regex=True)                  # 11) Handle leading dash variations
    s = s.str.replace(r"\bperiodont\w*", "perio", regex=True)              # 12) Handle all periodontal variations (periodontist, periodontal, periodontic, etc.)
    s = s.str.replace(r"\bperidontal?", "perio", regex=True)               # 13) Handle peridontal variations (missing 'o')
    s = s.str.replace(r"\bperidontic", "perio", regex=True)                # 14) Handle peridontic variations
    s = s.str.replace(r"\bperiodontie", "perio", regex=True)               # 15) Handle periodontie variation
    s = s.str.replace(r"\bperiodonc", "perio", regex=True)                 # 16) Handle periodonc variations (like "periodonc" from "re-eval periodonc")
    s = s.str.replace(r"\bperiodeontie", "perio", regex=True)              # 17) Handle "periodeontie" variation
    s = s.str.replace(r"\bperiio\b", "perio", regex=True)                  # 18) Handle "periio" variations (double 'i')
    s = s.str.replace(r"\bperiio\w+", "perio", regex=True)                 # 19) Handle "periiodontal" and similar double 'i' variations
    s = s.str.replace(r"\bpeo\b", "perio", regex=True)
    s = s.str.replace(r'\bpao\b', 'perio', regex=True)
    s = s.str.replace(r'\bpaor\b', 'perio', regex=True)
    s = s.str.replace(r'\berio\b', 'perio', regex=True)
    s = s.str.replace(r'\bpeiro\b', 'perio', regex=True)
    s = s.str.replace(r'\bp\b', 'perio', regex=True)
    s = s.str.replace(r'\bp\b', 'preio', regex=True)
    s = s.str.replace(r'\bpreio\b', 'perio', regex=True)
    s = s.str.replace(r'\bpaeriodontal\b', 'perio', regex=True)

    # 20) Handle words stuck to perio (before or after)
    s = s.str.replace(r'(\w+)perio\b', r'\1 perio', regex=True)            # Pattern: word + perio (like "yearlyperio" → "yearly perio")
    s = s.str.replace(r'\bperio([a-z]+)', r'perio \1', regex=True)         # Pattern: perio + word (like "perionouvelle" → "perio nouvelle")

    s = s.str.replace(r'\bperio(\d+)', r'perio \1', regex=True)            # 21) Handle perio + numbers (like "perio1", "perio2" → "perio 1", "perio 2")
    s = s.str.replace(r'\bperio_(\w+)', r'perio \1', regex=True)           # 22) Handle underscores in perio (like "perio_eval" → "perio eval")

    # 23) Remove specific punctuation immediately before perio (but preserve >, <, etc.)"
    s = s.str.replace(r'[-=(){}[\]]+perio\b', ' perio', regex=True)        # Handles: "-perio", "=perio", "(perio", etc. but NOT ">perio", "<perio

    # 24) Remove simple punctuation immediately after perio
    s = s.str.replace(r'\bperio[)\/\\|=]+(?=\s|$)', 'perio', regex=True)   # Handles: "perio)", "perio/", "perio\", "perio=", etc. → just "perio"


    s = s.str.replace(r'\bperio\(([a-z]+)', r'perio (\1', regex=True)      # 25) Handle "perio(word" patterns (like "perio(charting" → "perio (charting")
    s = s.str.replace(r'\bperio-([a-z]+)', r'perio \1', regex=True)        # 26) Handle "perio-word" patterns (like "perio-nouvelle" → "perio nouvelle")

    # 27) Remove punctuation immediately after perio (general case)
    s = s.str.replace(r'\bperio[-=.,:;!?]+(\s|$)', r'perio\1', regex=True)  # Handle "perio-" at end or "perio-punctuation"
    s = s.str.replace(r'\bperio-([^a-z\s])', r'perio \1', regex=True)       # Handle "perio-" followed by non-letters (like "perio-r." → "perio r.")

    s = s.str.replace(r'\bp0erio\b', 'perio', regex=True)                   # 28) Handle specific typos
    s = s.str.replace(r'\(perio\)', 'perio', regex=True)                    # 39) Clean up parentheses around perio
    s = s.str.replace(r'\bpe\b', 'perio', regex=True)
    s = s.str.replace(r'modified p\.', 'modified perio', regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"
    s = s.str.replace(rf"perio{punct_pattern}(\w)", r"perio \1 \2", regex=True)
    s = s.str.replace(rf"perio{punct_pattern}\s+(\w)", r"perio \1 \2", regex=True)
    s = s.str.replace(rf"(\w){punct_pattern}perio", r"\1 \2 perio", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}perio", r"\1 \2 perio", regex=True)

    # Remove standalone punctuation at the end of "perio"
    s = s.str.replace(r'\bperio[,;:.!?]+(\s|$)', r'perio\1', regex=True)

    # Remove standalone punctuation at the beginning of "perio"
    s = s.str.replace(r'(^|\s)[,;:_.!?]+perio\b', r'\1perio', regex=True)

    # Remove leading/trailing punctuation that might be left over (FIXED - preserve >, <, etc.)
    s = s.str.replace(r'^[-_=(){}[\],.;:!?]+', '', regex=True)  # Remove leading junk punct
    s = s.str.replace(r'[-_=(){}[\],.;:!?]+$', '', regex=True)  # Remove trailing junk punct
    s = s.str.replace(r'^\s*,\s*perio', 'perio', regex=True)

    # Final cleanup - remove multiple spaces and trim
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "perio normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Charting ----- ##

def normalize_charting(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "charting". """
    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r"\bchrat\b", "charting", regex=True)                    # 1) "chrat" → "charting"
    s = s.str.replace(r"\bchrtng\b", "charting", regex=True)                   # 2) "chrtng" → "charting"
    s = s.str.replace(r"\bcaharting\b", "charting", regex=True)                # 3) "caharting" → "charting"
    s = s.str.replace(r"\bcahrting\b", "charting", regex=True)                 # 4) "cahrting" → "charting"

    # 5) Handle cases where misspellings are stuck to other text with punctuation/numbers
    s = s.str.replace(r"\bcahrting([#\d])", r"charting \1", regex=True)        # "cahrting#9" → "charting #9"
    s = s.str.replace(r"\bcaharting([#\d])", r"charting \1", regex=True)
    s = s.str.replace(r"\bchrtng([#\d])", r"charting \1", regex=True)


    s = s.str.replace(r"\bcharte?\b", "charting", regex=True)                  # 6) exact fixes: "chart" or "charte" → "charting"
    s = s.str.replace(r"\bcharte?[^\s]*\.(?=\S)", "charting ", regex=True)     # 7) split off stuck-on dot, e.g. "charte.donnees" → "charting "
    s = s.str.replace(r"\bcharte?(?!ing\b)[^\s]*\b","charting", regex=True)    # 8) FIXED: catch tokens starting with "chart" or "charte" BUT NOT "charting"

    # 9) Handle hyphens and punctuation after "charting"
    s = s.str.replace(r"\bcharting-(\w+)", r"charting \1", regex=True)
    s = s.str.replace(r"\bcharting[.,;:!?]+(?=\s|$)",  "charting", regex=True)

    s = s.str.replace(r"\b(\w+?)charte?\b", r"\1 charting", regex=True)         # 10) Handle cases where "chart" is stuck to other words like "periochart" → "perio charting"
    s = s.str.replace(r"\b(\w+?)charte?(\w+)\b", r"\1 charting \2", regex=True) # 11) Handle "chart" variations in middle of words like "periochartimplant" → "perio charting implant"
    s = s.str.replace(r"\bcharting([^\s])", r"charting \1", regex=True)         # 12) "charting>3mm" → "charting >3mm"
    s = s.str.replace(r"([^\s])charting\b", r"\1 charting", regex=True)         # 13) Handle words/symbols stuck to the beginning of "charting" ">3mmcharting" → ">3mm charting"
    s = s.str.replace(r'\bcharint\b', 'charting', regex=True)

    # 14) final cleanup: collapse multiple spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "charting normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Donnes ----- ##

def normalize_donnees(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variants of donnees (turned to data later) """

    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r'\bdonne\b', 'donnees', regex=True)  # 1) collapse singular "donne" → "donnees"
    s = s.str.replace(r'\bdonnes\b', 'donnees', regex=True)  # 2) collapse "donnes" → "donnees"
    s = s.str.replace(r'^\ben\s+donnees\b.*$', 'donnees',
                      regex=True)  # 3) any string starting "en donnees…" → "donnees"
    s = s.str.replace(r'\bdonn*e{2,}s?\b', 'donnees', regex=True)  # 4) collapse donnee / donnnee / donnnees → "donnees"
    s = s.str.replace(r'\bdeonnees\b', 'donnees', regex=True)  # 5) collapse singular "deonnees" → "donnees"
    s = s.str.replace(r'\bdonnees\b', 'data', regex=True)
    s = s.str.replace(r"\ba\s+donnees\s+du\b", "data collection", regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 6) Handle punctuation after "donnees"
    s = s.str.replace(rf"donnees{punct_pattern}(\w)", r"donnees \1 \2", regex=True)
    s = s.str.replace(rf"donnees{punct_pattern}\s+(\w)", r"donnees \1 \2", regex=True)

    # 7) Handle punctuation before "donnees"
    s = s.str.replace(rf"(\w){punct_pattern}donnees", r"\1 \2 donnees", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}donnees", r"\1 \2 donnees", regex=True)

    # 8) Remove standalone punctuation at the end of "donnees"
    s = s.str.replace(r'\bdonnees[,;:.!?]+(\s|$)', r'donnees\1', regex=True)

    # 9) Remove standalone punctuation at the beginning of "donnees"
    s = s.str.replace(r'(^|\s)[,;:_.!?]+donnees\b', r'\1donnees', regex=True)

    # 10) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "donnees normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Full ----- ##

def normalize_full(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variants of full """

    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r'^[\(\-]*full[\)\.\,\-]*$', 'full mouth', regex=True)                # 1) exact‐full variants → "full mouth"
    s = s.str.replace(r'^full[\.\,]?\s+(?!mouth\b)(.+)$', r'full mouth \1', regex=True)     # 2) "full[. ,]? <word…>" (but not "mouth") → "full mouth <word…>"

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "full normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Full Mouth ----- ##

def normalize_full_mouth(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variants of full mouth """

    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r'\bbouche\s+(?:comp(?:lete)?|compl)\b', 'full mouth', regex=True)           # 1) 'bouche comp…' → 'full mouth'
    s = s.str.replace(r'\b(?:bouche|bouchie)\b', 'mouth', regex=True)                              # 2) plain 'bouche' or 'bouchie' → 'mouth'
    s = s.str.replace(r'\bb(?:[\s._-]*c|\.complete|[\s._-]*cre-eval)\b', 'full mouth',regex=True)  # 3) bc‐variants → full mouth
    s = s.str.replace(r'^[\(\[\-]*full[\)\]\.\,\-]*$', 'full mouth', regex=True)                   # 4) exact‐full variants → full mouth
    s = s.str.replace(r'^[\(\[\-]*full[\.\,]?\s+(?!mouth\b)(.+)$', r'full mouth \1', regex=True)   # 5) full + other (not mouth) → full mouth + other

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 6) Handle punctuation after "mouth"
    s = s.str.replace(rf"mouth{punct_pattern}(\w)", r"mouth \1 \2", regex=True)
    s = s.str.replace(rf"mouth{punct_pattern}\s+(\w)", r"mouth \1 \2", regex=True)

    # 7) Handle punctuation before "mouth"
    s = s.str.replace(rf"(\w){punct_pattern}mouth", r"\1 \2 mouth", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}mouth", r"\1 \2 mouth", regex=True)

    # 8) Remove standalone punctuation at the end of "mouth"
    s = s.str.replace(r'\bmouth[,;:.!?]+(\s|$)', r'mouth\1', regex=True)

    # 9) Remove standalone punctuation at the beginning of "mouth"
    s = s.str.replace(r'(^|\s)[,;_:.!?]+mouth\b', r'\1mouth', regex=True)

    # 10) Strip trailing punctuation at end of string
    s = s.str.replace(r'[\.\,\;\:\-]+$', '', regex=True)

    # 11) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "full mouth normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Enrollment ----- ##

def normalize_enrollment(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variants of enrollment """

    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r'\b(?:enrlement|enroelement)\b', 'enrollment', regex=True)  # 1) explicit known misspellings "enrlement" or "enroelement" → "enrollment"
    s = s.str.replace(r'\bentolement\b', 'enrollment', regex=True)

    # 2) anyone containing enrol / enrle / enroel (covers all the rest) → "enrollment"
    mask = s.str.contains(r'enrol|enrle|enroel')
    s.loc[mask] = 'enrollment'

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 3) Handle punctuation after "enrollment"
    s = s.str.replace(rf"enrollment{punct_pattern}(\w)", r"enrollment \1 \2", regex=True)
    s = s.str.replace(rf"enrollment{punct_pattern}\s+(\w)", r"enrollment \1 \2", regex=True)

    # 4) Handle punctuation before "enrollment"
    s = s.str.replace(rf"(\w){punct_pattern}enrollment", r"\1 \2 enrollment", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}enrollment", r"\1 \2 enrollment", regex=True)

    # 5) Remove standalone punctuation at the end of "enrollment"
    s = s.str.replace(r'\benrollment[,;:.!?]+(\s|$)', r'enrollment\1', regex=True)

    # 6) Remove standalone punctuation at the beginning of "enrollment"
    s = s.str.replace(r'(^|\s)[,;_:.!?]+enrollment\b', r'\1enrollment', regex=True)

    # 7) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "enrollment normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Pockets ----- ##

def normalize_pockets(df, text_col: str = "exam_type"):
    """ Normalize all variations of pockets """

    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r"\bpocket\b", "pockets", regex=True)              # 1) "pocket" (singular) → "pockets"
    s = s.str.replace(r"\bpoches\b", "pockets", regex=True)              # 2) "poches" (French plural) → "pockets"
    s = s.str.replace(r"\bpoche\b", "pockets", regex=True)               # 3) "poche" (French singular) → "pockets"
    s = s.str.replace(r"\bpocke\s", "pockets ", regex=True)              # 4) "pocke" (misspelling) with trailing space → "pockets "
    s = s.str.replace(r"\bpocke\b", "pockets", regex=True)               # 5) "pocke" at word boundary → "pockets"
    s = s.str.replace(r"\bpoc[a-z]*\b", "pockets", regex=True)           # 6) catch other potential misspellings starting with "poc"
    s = s.str.replace(r"\bppds\b", "pockets", regex=True)                # 7) handle abbreviation "ppds" → "pockets"
    s = s.str.replace(r"\bpds\b", "pockets", regex=True)                 # 8) handle abbreviation "pds" → "pockets"
    s = s.str.replace(r"\bpd\b", "pockets", regex=True)                  # 9) handle abbreviation "pd" → "pockets"
    s = s.str.replace(r'\bpo\b', 'pockets', regex=True)

    # Ensure pockets is separated from other words/symbols
    s = s.str.replace(r"\bpockets([^\s])", r"pockets \1", regex=True)    # 10) handle words/symbols stuck to end of "pockets"
    s = s.str.replace(r"([^\s])pockets\b", r"\1 pockets",regex=True)     # 11) handle words/symbols stuck to beginning of "pockets"

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 12) Handle punctuation after "pockets"
    s = s.str.replace(rf"pockets{punct_pattern}(\w)", r"pockets \1 \2", regex=True)
    s = s.str.replace(rf"pockets{punct_pattern}\s+(\w)", r"pockets \1 \2", regex=True)

    # 13) Handle punctuation before "pockets"
    s = s.str.replace(rf"(\w){punct_pattern}pockets", r"\1 \2 pockets", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}pockets", r"\1 \2 pockets", regex=True)

    # 14) Remove standalone punctuation at the end of "pockets"
    s = s.str.replace(r"\bpockets[,;:.!?]+(\s|$)", r"pockets\1", regex=True)

    # 15) Remove standalone punctuation at the beginning of "pockets"
    s = s.str.replace(r"(^|\s)[,;_:.!?]+pockets\b", r"\1pockets", regex=True)

    # 16) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "pockets normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Recessions ----- ##

def normalize_recessions(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variants of recession """
    df = df.copy()

    s = (df[text_col].fillna("").astype(str))
    s_original = s.copy()

    s = s.str.replace(r"\bresession\b", "recessions", regex=True)                            # 1) Handle "ging resession #46" → "ging recessions #46" (fix misspelling in compound phrases)
    s = s.str.replace(r"\brecession(\W)", r"recessions\1", regex=True)                       # 2) Handle "recession" followed by punctuation/characters → "recessions" + same suffix
    s = s.str.replace(r"\brecession\b", "recessions", regex=True)                            # 3) Handle standalone "recession" (singular) → "recessions"
    s = s.str.replace(r"\bracession\b", "recessions", regex=True)                            # 4) Handle misspellings like "racession" → "recessions"
    s = s.str.replace(r"\br[ae]c[a-z]*ession[a-z]*\b", "recessions", regex=True)             # 5) Catch other potential misspellings starting with "rec" or "rac"
    s = s.str.replace(r'\brecssion\b', 'recessions', regex=True)
    s = s.str.replace(r'\brecessions([a-zA-Z])', r'recessions \1', regex=True)  # recessions+word → recessions word
    s = s.str.replace(r'([a-zA-Z])recessions\b', r'\1 recessions', regex=True)  # word+recessions → word recessions

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 6) Handle punctuation after "recessions"
    s = s.str.replace(rf"recessions{punct_pattern}(\w)", r"recessions \1 \2", regex=True)
    s = s.str.replace(rf"recessions{punct_pattern}\s+(\w)", r"recessions \1 \2", regex=True)

    # 7) Handle punctuation before "recessions"
    s = s.str.replace(rf"(\w){punct_pattern}recessions", r"\1 \2 recessions", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}recessions", r"\1 \2 recessions", regex=True)

    # 8) Remove standalone punctuation at the end of "recessions"
    s = s.str.replace(r"\brecessions[,;:.!?]+(\s|$)", r"recessions\1", regex=True)

    # 9) Remove standalone punctuation at the beginning of "recessions"
    s = s.str.replace(r"(^|\s)[,;:_.!?]+recessions\b", r"\1recessions", regex=True)

    # 10) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    s = s.str.replace(r"\br\.", "recessions", regex=True)

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Recessions normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Eval ----- ##

def normalize_eval(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize variations of "eval" while preserving "re-eval" """
    df = df.copy()

    s = (df[text_col].fillna(""))
    s_original = s.copy()

    s = s.str.replace(r'\be-valuation\b','eval', regex=True)                                 # 1) Handle "e-valuation" → "eval"
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evaluate\b', 'eval', regex=True)                # 2) Handle "evaluate" → "eval"
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evaluation\b','eval', regex=True)               # 3) Handle "evaluation" → "eval"
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evaluations\b', 'eval', regex=True)             # 4) Handle "evaluations" → "eval"
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evlauation\b','eval', regex=True)               # 5) Handle "evlauation" (common misspelling)
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evalutations\b', 'eval', regex=True)            # 6) Handle "evalutations" (common misspelling)
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evaluaton\b', 'eval', regex=True)               # 7) Handle "evaluaton" (missing 'i')
    s = s.str.replace(r'(?<!re[\s\-])(?<!re)evaluat[io]n\b', 'eval', regex=True)            # 8) Handle other common evaluation misspellings
    s = s.str.replace(r'\beval-\b', 'eval', regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 9) Handle punctuation after "eval" (but not after "re-eval")
    s = s.str.replace(rf"(?<!re[\s\-])eval{punct_pattern}(\w)", r"eval \1 \2", regex=True)
    s = s.str.replace(rf"(?<!re[\s\-])eval{punct_pattern}\s+(\w)", r"eval \1 \2", regex=True)

    # 10) Handle punctuation before "eval" (but preserve "re-eval")
    s = s.str.replace(rf"(\w){punct_pattern}(?<!re[\s\-])eval", r"\1 \2 eval", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}(?<!re[\s\-])eval", r"\1 \2 eval", regex=True)

    # 11) Remove standalone punctuation at the end of "eval" (when not part of "re-eval")
    s = s.str.replace(r'(?<!re[\s\-])eval[,;:.!?]+(\s|$)', r'eval\1', regex=True)

    s = s.str.replace(r'\bevaulation\b', 'eval', regex=True)
    s = s.str.replace(r'\bevauluation\b', 'eval', regex=True)
    s = s.str.replace(r'\beval utation\b', 'eval', regex=True)
    s = s.str.replace(r'\beval ution\b', 'eval', regex=True)

    # 12) Remove standalone punctuation at the beginning of "eval"
    s = s.str.replace(r'(^|\s)[,;_:.!?]+eval\b', r'\1eval', regex=True)

    # 13) Strip trailing punctuation at end of string
    s = s.str.replace(r'[\.\,\;\:\-]+$', '', regex=True)
    s = s.str.replace(r'\beval([a-zA-Z])', r'eval \1', regex=True)
    s = s.str.replace(r'([a-zA-Z])eval\b', r'\1 eval', regex=True)

    # 14) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Eval normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Premolars ----- ##

def normalize_premolars(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "pre-molars" """
    df = df.copy()

    s = (df[text_col].fillna(""))
    s_original = s.copy()

    s = s.str.replace(r"\bprem\.", "pre-molars", regex=True)                                # 1) "prem." → "pre-molars"
    s = s.str.replace(r"\bpremol\.", "pre-molars", regex=True)                              # 2) "premol." → "pre-molars"
    s = s.str.replace(r"\bpremol\.e\b", "pre-molars", regex=True)                           # 3) "premol.e" → "pre-molars"
    s = s.str.replace(r"\bpremole\.", "pre-molars", regex=True)                             # 4) "premole." → "pre-molars"
    s = s.str.replace(r"\bpremolar\b", "pre-molars", regex=True)                            # 5) "premolar" (singular) → "pre-molars"
    s = s.str.replace(r"\bpremolars\b", "pre-molars", regex=True)                           # 6) "premolars" (plural without hyphen) → "pre-molars"
    s = s.str.replace(r"\bpremolaire\b", "pre-molars", regex=True)                          # 7) "premolaire" (French) → "pre-molars"
    s = s.str.replace(r"\bpremolaires\b", "pre-molars", regex=True)                         # 8) "premolaires" (French plural) → "pre-molars"
    s = s.str.replace(r"\bprem\b", "pre-molars", regex=True)                                # 9) "prem" without dot → "pre-molars"
    s = s.str.replace(r"\bpremol\b", "pre-molars", regex=True)                              # 10) "premol" without dot → "pre-molars"
    s = s.str.replace(r"\bpremole\b", "pre-molars", regex=True)                             # 11) "premole" without dot → "pre-molars"
    s = s.str.replace(r"\bpre\s+molarse\b", "pre-molars", regex=True)                       # 12) "pre molarse" → "pre-molars"
    s = s.str.replace(r"\bpre-molarse\b", "pre-molars", regex=True)                         # 13) "pre-molarse" → "pre-molars"
    s = s.str.replace(r"\bprem[a-z]*\.?\b", "pre-molars", regex=True)                       # 14) Catch other potential variations starting with "prem"

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 15) Handle punctuation after "pre-molars"
    s = s.str.replace(rf"pre-molars{punct_pattern}(\w)", r"pre-molars \1 \2", regex=True)
    s = s.str.replace(rf"pre-molars{punct_pattern}\s+(\w)", r"pre-molars \1 \2", regex=True)

    # 16) Handle punctuation before "pre-molars"
    s = s.str.replace(rf"(\w){punct_pattern}pre-molars", r"\1 \2 pre-molars", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}pre-molars", r"\1 \2 pre-molars", regex=True)

    # 17) Remove standalone punctuation at the end of "pre-molars"
    s = s.str.replace(r"\bpre-molars[,;:.!?]+(\s|$)", r"pre-molars\1", regex=True)

    # 18) Remove standalone punctuation at the beginning
    s = s.str.replace(r"(^|\s)[,;_:.!?]+pre-molars\b", r"\1pre-molars", regex=True)

    # 19) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Premolars normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Validation ----- ##

def normalize_validation(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "validation" including common misspellings """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bvalidatiion\b", "validation", regex=True)                         # 1) "validatiion" (double 'i') → "validation"
    s = s.str.replace(r"\bvaliadtion\b", "validation", regex=True)                          # 2) "valiadtion" (swapped 'i' and 'd') → "validation"
    s = s.str.replace(r"\bvalidatin\b", "validation", regex=True)                           # 3) "validatin" (missing 'o') → "validation"
    s = s.str.replace(r"\b(\w+)validation\b", r"\1 validation", regex=True)                 # 4) "wordvalidation" → "word validation"
    s = s.str.replace(r"([a-zA-Z0-9]+)-validation\b", r"\1 validation", regex=True)         # 5) "word-validation" → "word validation" (remove hyphen)
    s = s.str.replace(r"([a-zA-Z0-9]+)-validation", r"\1 validation", regex=True)           # 6) Additional hyphen removal
    s = s.str.replace(r"\bvalidation(\w+)\b", r"validation \1", regex=True)                 # 7) "validationword" → "validation word"
    s = s.str.replace(r"\bval\.\b", "validation", regex=True)                               # 8) "val." → "validation"
    s = s.str.replace(r"\bvalid\.\b", "validation", regex=True)                             # 9) "valid." → "validation"
    s = s.str.replace(r"\bvalid[a-z]*ion\b", "validation", regex=True)                      # 10) Catch variations starting with "valid"
    s = s.str.replace(r"\bval[a-z]*tion\b", "validation", regex=True)                       # 11) Catch variations starting with "val"
    s = s.str.replace(r"\bvalid[^\s]*\.(?=\S)", "validation ", regex=True)                  # 12) Split off stuck-on dot e.g. "valid.donnees"

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 13) Handle punctuation after "validation"
    s = s.str.replace(rf"validation{punct_pattern}(\w)", r"validation \1 \2", regex=True)
    s = s.str.replace(rf"validation{punct_pattern}\s+(\w)", r"validation \1 \2", regex=True)

    # 14) Handle punctuation before "validation"
    s = s.str.replace(rf"(\w){punct_pattern}validation", r"\1 \2 validation", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}validation", r"\1 \2 validation", regex=True)

    # 15) Remove standalone punctuation at the end of "validation"
    s = s.str.replace(r'\bvalidation[,;:.!?]+(\s|$)', r'validation\1', regex=True)

    # 16) Remove standalone punctuation at the beginning
    s = s.str.replace(r'(^|\s)[,;:_.!?]+validation\b', r'\1validation', regex=True)

    # 17) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Validation normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- DCP ----- ##

def normalize_dcp(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Turn psd, "plan do doins dentaires" into dcp "dental care plan" """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace("psd", "dcp", regex=True)                                             # 1) "psd" → "dcp"

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "dcp normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Plaque ----- ##

def normalize_plaque(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "plaque" """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bplaq(?!ue)\b", "plaque", regex=True)                              # 1) Handle "plaq" without the "ue" ending
    s = s.str.replace(r"\bplaq(?=[^a-z\s])", "plaque", regex=True)                          # 2) Handle "plaq" followed by punctuation/numbers (like "plaq#1")

    # Handle punctuation around plaque
    s = s.str.replace(rf"([+#/,;:.!?-])plaque", r"\1 plaque", regex=True)                   # 3) Handle punctuation before "plaque" (like "+plaque" → "+ plaque")
    s = s.str.replace(rf"plaque([+#/,;:.!?-])", r"plaque \1", regex=True)                   # 4) Handle punctuation after "plaque" (like "plaque#1" → "plaque #1")
    s = s.str.replace(rf"(\w)([+#/,;:.!?-])plaque", r"\1 \2 plaque", regex=True)            # 5) Handle cases where words are stuck to plaque with punctuation
    s = s.str.replace(rf"plaque([+#/,;:.!?-])(\w)", r"plaque \1 \2", regex=True)            # 6) Handle plaque stuck to words with punctuation
    s = s.str.replace(rf"([+#/,;:.!?-]+)plaque", r"\1 plaque", regex=True)                  # 7) Handle multiple punctuation marks before
    s = s.str.replace(rf"plaque([+#/,;:.!?-]+)", r"plaque \1", regex=True)                  # 8) Handle multiple punctuation marks after
    s = s.str.replace(r"plaque\s+([+#])\s+(\w)", r"plaque \1\2", regex=True)                # 9) Clean up cases where we might have added too many spaces
    s = s.str.replace(r"plaque\s+#\s+(\d+)", r"plaque #\1", regex=True)                     # 10) Handle score/number patterns specifically
    s = s.str.replace(r'\bpla\b', 'plaque', regex=True)
    s = s.str.replace(r'\bpaque\b', 'plaque', regex=True)

    # 11) Remove standalone punctuation at the end of "plaque" when not meaningful
    s = s.str.replace(r'\bplaque[,;:.!?]+(\s|$)', r'plaque\1', regex=True)

    # 12) Remove standalone punctuation at the beginning
    s = s.str.replace(r'(^|\s)[,;:_.!?]+plaque\b', r'\1plaque', regex=True)

    # 13) final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "plaque normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Remove Doctor Names ----- ##

def remove_doctor_names(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove doctor names and related patterns from text data. """

    df = df.copy()

    # Convert to lowercase and handle missing values
    s = df[text_col]
    s_original = s.copy()

    # Set to store names we've found and want to remove globally
    names_to_remove: Set[str] = set()

    # Step 1: Find and remove doctor patterns, collecting names
    def process_doctor_patterns(text: str) -> str:
        """Process a single text string for doctor patterns"""

        # Pattern 1: "dr word" or "dr. word" OR "dre word" or "dre. word"
        pattern1 = r'\b([a-z]\.?\s+)?(dr|dre)\.?\s+([a-z]+)\b'

        matches = list(re.finditer(pattern1, text, re.IGNORECASE))
        for match in reversed(matches):
            prefix = match.group(1)
            doctor_title = match.group(2)
            name = match.group(3)

            # FIXED: Add filter for common words that shouldn't be removed
            common_words = {'re', 'eval', 'perio', 'the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
                            'by'}

            # Add name to removal list if it's not a single character AND not a common word
            if len(name) > 1 and name.lower() not in common_words:
                names_to_remove.add(name.lower())

            # Remove the entire match from text
            text = text[:match.start()] + text[match.end():]

        # Pattern 2: "dr a. word" or "dre a. word"
        pattern2 = r'\b(dr|dre)\.?\s+[a-z]\.\s+([a-z]+)\b'

        matches = list(re.finditer(pattern2, text, re.IGNORECASE))
        for match in reversed(matches):
            doctor_title = match.group(1)
            name = match.group(2)

            # FIXED: Add same filter here
            common_words = {'re', 'eval', 'perio', 'the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
                            'by'}

            # Add name to removal list if it's not a single character AND not a common word
            if len(name) > 1 and name.lower() not in common_words:
                names_to_remove.add(name.lower())

            # Remove the entire match from text
            text = text[:match.start()] + text[match.end():]

        return text

    # Apply doctor pattern removal to all rows
    print("Step 1: Removing doctor patterns...")
    processed_texts = []

    for i, text in enumerate(s):
        if pd.isna(text) or text == "":
            processed_texts.append("")
            continue

        original_text = text
        processed_text = process_doctor_patterns(text)

        if original_text != processed_text:
            print(f"  Row {i}: '{original_text}' → '{processed_text}'")

        processed_texts.append(processed_text)

    # Update the series with processed texts
    s = pd.Series(processed_texts)

    # Step 1.5: Remove standalone dr, dr., dre, dre. words
    print(f"\nStep 1.5: Removing standalone doctor titles...")
    standalone_pattern = r'\b(dr|dre)\.?\b'
    standalone_matches = s.str.count(standalone_pattern, flags=re.IGNORECASE).sum()
    if standalone_matches > 0:
        print(f"  Removing standalone dr/dr./dre/dre. ({standalone_matches} occurrences)")
        s = s.str.replace(standalone_pattern, '', regex=True, flags=re.IGNORECASE)

    print(f"\nStep 2: Found {len(names_to_remove)} names to remove globally:")
    for name in sorted(names_to_remove):
        print(f"  - {name}")

    # Step 2: Remove all instances of collected names from the entire column
    if names_to_remove:
        print(f"\nStep 3: Removing all instances of collected names...")

        for name in names_to_remove:
            # Create pattern to match the name as a whole word
            name_pattern = rf'\b{re.escape(name)}\b'

            # Count how many times we'll remove this name
            total_matches = s.str.count(name_pattern, flags=re.IGNORECASE).sum()
            if total_matches > 0:
                print(f"  Removing '{name}' ({total_matches} occurrences)")
                s = s.str.replace(name_pattern, '', regex=True, flags=re.IGNORECASE)

    # Step 3: Clean up extra whitespace
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "doctor names removed"
    )

    # Update the dataframe
    df[text_col] = s

    return df, word_diff


## ----- Remove Ms. Names ----- ##

def remove_ms_names(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove "ms" and "ms." name patterns from text data. """

    df = df.copy()

    # Convert to lowercase and handle missing values
    s = df[text_col]
    s_original = s.copy()

    # Set to store names we've found and want to remove globally
    names_to_remove: Set[str] = set()

    # Step 1: Find and remove "ms" patterns, collecting names
    def process_ms_patterns(text: str) -> str:
        """Process a single text string for "ms" patterns."""

        # Pattern 1: Optional initial + "ms" or "ms." + name
        #   e.g. "a ms austin", "ms gupta", "ms. austin"
        pattern1 = r'\b([a-z]\.?\s+)?ms\.?\s+([a-z]+)\b'

        matches = list(re.finditer(pattern1, text, re.IGNORECASE))
        for match in reversed(matches):
            prefix_initial = match.group(1)  # optional single char initial (like "a ")
            name = match.group(2)  # the name after "ms"/"ms."

            # Only collect names longer than one character
            if len(name) > 1:
                names_to_remove.add(name.lower())

            # Remove the entire match (initial + title + name) from text
            text = text[:match.start()] + text[match.end():]

        # Pattern 2: "ms a. word" or "ms. a. word"
        #   e.g. "ms a. smith", "ms. b. wang"
        pattern2 = r'\bms\.?\s+[a-z]\.\s+([a-z]+)\b'

        matches = list(re.finditer(pattern2, text, re.IGNORECASE))
        for match in reversed(matches):
            name = match.group(1)  # the name after "ms a."

            if len(name) > 1:
                names_to_remove.add(name.lower())

            text = text[:match.start()] + text[match.end():]

        return text

    # Apply ms-pattern removal to all rows
    print("Step 1: Removing 'ms' patterns...")
    processed_texts = []
    for i, text in enumerate(s):
        if pd.isna(text) or text == "":
            processed_texts.append("")
            continue

        original_text = text
        processed_text = process_ms_patterns(text)

        if original_text != processed_text:
            print(f"  Row {i}: '{original_text}' → '{processed_text}'")

        processed_texts.append(processed_text)

    # Update the series with processed texts
    s = pd.Series(processed_texts)

    # Step 1.5: Remove standalone "ms" and "ms." words
    print("\nStep 1.5: Removing standalone 'ms'/'ms.'...")
    standalone_pattern = r'\bms\.?\b'
    standalone_matches = s.str.count(standalone_pattern, flags=re.IGNORECASE).sum()
    if standalone_matches > 0:
        print(f"  Removing standalone ms/ms. ({standalone_matches} occurrences)")
        s = s.str.replace(standalone_pattern, "", regex=True, flags=re.IGNORECASE)

    print(f"\nStep 2: Found {len(names_to_remove)} names to remove globally:")
    for name in sorted(names_to_remove):
        print(f"  - {name}")

    # Step 2: Remove all instances of collected names from the entire column
    if names_to_remove:
        print("\nStep 3: Removing all instances of collected names...")
        for name in names_to_remove:
            name_pattern = rf'\b{re.escape(name)}\b'
            total_matches = s.str.count(name_pattern, flags=re.IGNORECASE).sum()
            if total_matches > 0:
                print(f"  Removing '{name}' ({total_matches} occurrences)")
                s = s.str.replace(name_pattern, "", regex=True, flags=re.IGNORECASE)

    # Step 4: Clean up extra whitespace
    s = s.str.replace(r'\s+', " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "ms names removed"
    )

    # Update the dataframe
    df[text_col] = s
    return df, word_diff


## ----- Remove Major Names ----- ##

def remove_major_names(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove 'maj' and 'major' name patterns from text data—but do NOT strip
    out 'perio' when it appears immediately after 'maj'/'major' (as in
    'maj perio re-eval'). """

    df = df.copy()

    # Step 0: Lowercase + fill NaN + strip
    s = df[text_col]
    s_original = s.copy()

    # STEP 0: Insert a space between "maj" and any letters that follow immediately.
    #   e.g. "majwong" → "maj wong".  (We still don’t touch "majorwong" here,
    #   but you can add a similar rule if needed.)
    print("Step 0: Fixing 'maj<word>' concatenations...")
    fixed_texts = []
    insert_space_pattern = re.compile(r'\bmaj([a-z]+)\b', re.IGNORECASE)

    for i, text in enumerate(s):
        if not text:
            fixed_texts.append("")
            continue

        fixed = insert_space_pattern.sub(r'maj \1', text)
        if fixed != text:
            print(f"  Row {i}: '{text}' → '{fixed}'")
        fixed_texts.append(fixed)

    s = pd.Series(fixed_texts)

    # We'll collect ANY “name” (longer than 1 character) that follows “maj”/“major” (except “perio”).
    names_to_remove: Set[str] = set()
    EXCEPTIONS = {"perio"}  # if the “name” is exactly “perio,” skip it

    # STEP 1: Remove “maj”/“major” patterns (but skip if the captured name == “perio”)
    def process_major_patterns(text: str) -> str:
        """
        Process a single text string for 'maj'/'major' patterns, but do not strip “perio.”
        """

        # Pattern 1: optional single-letter initial + (maj|major)[.]? + name
        #    e.g. "a maj smith", "maj jones", "major harris"
        # We still require the name be followed by space or end-of-string, so we use (?=\s|$).
        pattern1 = re.compile(
            r'\b'                      # word boundary
            r'([a-z]\.?\s+)?'          # optional single-letter initial + optional dot + space
            r'(maj|major)\.?\s+'       # "maj" or "major", maybe with '.', followed by at least one space
            r'([a-z]+)'                # capture the name
            r'(?=\s|$)',               # ensure it’s followed by space or end-of-string
            re.IGNORECASE
        )

        matches1 = list(pattern1.finditer(text))
        for m in reversed(matches1):
            name = m.group(3).lower()
            if name in EXCEPTIONS:
                # -> skip “perio” (do not remove)
                continue

            # only collect if length > 1
            if len(name) > 1:
                names_to_remove.add(name)
            text = text[:m.start()] + text[m.end():]

        # Pattern 2: (maj|major)[.]? + single-letter initial + "." + name
        #    e.g. "maj a. smith", "major b. turner"
        # Again require (?=\s|$) so that “maj a. re-eval” does NOT match name="re"
        pattern2 = re.compile(
            r'\b'                        # word boundary
            r'(maj|major)\.?\s+'         # "maj" or "major" + optional '.' + space
            r'[a-z]\.\s+'                # single-letter initial + dot + space
            r'([a-z]+)'                  # capture the name
            r'(?=\s|$)',                 # must be followed by space or end-of-string
            re.IGNORECASE
        )

        matches2 = list(pattern2.finditer(text))
        for m in reversed(matches2):
            name = m.group(2).lower()
            if name in EXCEPTIONS:
                # -> skip removing “perio” as well
                continue

            if len(name) > 1:
                names_to_remove.add(name)
            text = text[:m.start()] + text[m.end():]

        return text

    print("Step 1: Removing 'maj'/'major' patterns (but skipping 'perio')...")
    processed_texts = []
    for i, text in enumerate(s):
        if not text:
            processed_texts.append("")
            continue

        original_text = text
        processed_text = process_major_patterns(text)

        if original_text != processed_text:
            print(f"  Row {i}: '{original_text}' → '{processed_text}'")

        processed_texts.append(processed_text)

    s = pd.Series(processed_texts)

    # STEP 1.5: Remove standalone “maj”, “maj.”, “major”, “major.”
    # We still use \b to ensure we catch “.maj ” or “maj. ”, etc.
    print("\nStep 1.5: Removing standalone 'maj'/'major' titles...")
    standalone_pattern = re.compile(r'\b(maj|major)\.?\b', re.IGNORECASE)
    standalone_count = s.str.count(standalone_pattern).sum()
    if standalone_count > 0:
        print(f"  Removing standalone maj/major ({standalone_count} occurrences)")
        s = s.str.replace(standalone_pattern, "", regex=True)

    # STEP 2: Show which names we gathered (excluding “perio”)
    print(f"\nStep 2: Found {len(names_to_remove)} names to remove globally:")
    for nm in sorted(names_to_remove):
        print(f"  - {nm}")

    # STEP 3: Remove ALL occurrences of those collected names (as whole words)
    if names_to_remove:
        print("\nStep 3: Removing all instances of collected names...")
        for nm in names_to_remove:
            name_pattern = re.compile(rf'\b{re.escape(nm)}\b', re.IGNORECASE)
            count_matches = s.str.count(name_pattern).sum()
            if count_matches > 0:
                print(f"  Removing '{nm}' ({count_matches} occurrences)")
                s = s.str.replace(name_pattern, "", regex=True)

    # STEP 4: Collapse multiple spaces → single, then trim
    s = s.str.replace(r'\s+', " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "major names removed"
    )

    df[text_col] = s
    return df, word_diff


## ----- Remove Captain Names ----- ##

def remove_captain_names(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove 'capt', 'captain', and 'captaine' name patterns from text data, including
    instances where these titles are concatenated with a name or surrounded by random punctuation. """

    df = df.copy()

    # Step 0: Lowercase, fill NaN, strip whitespace
    s = df[text_col]
    s_original = s.copy()

    # Step 0: Fix concatenations like "captjohn" → "capt john",
    # "captainpaz" → "captain paz", "captainevanasse" → "captaine vanasse"
    print("Step 0: Fixing concatenated 'capt', 'captain', or 'captaine' with names...")
    fixed_texts = []
    concat_pattern = re.compile(r'\b(capt|captain|captaine)([a-z]+)\b', re.IGNORECASE)

    for i, text in enumerate(s):
        if not text:
            fixed_texts.append("")
            continue

        fixed = concat_pattern.sub(r'\1 \2', text)
        if fixed != text:
            print(f"  Row {i}: '{text}' → '{fixed}'")
        fixed_texts.append(fixed)

    s = pd.Series(fixed_texts)

    # We'll collect any "name" longer than one character that follows "capt"/"captain"/"captaine"
    names_to_remove: Set[str] = set()

    # Step 1: Find & remove "capt"/"captain"/"captaine" patterns, collecting names
    def process_captain_patterns(text: str) -> str:
        """
        Process a single string to remove:
          - optional single-letter initial + title + name
            e.g. "a capt smith", "capt jones", "(capt paz)"
          - title + single-letter initial + "." + name
            e.g. ".capt a. smith", "(captain b. jones)", etc.
        But only if the "name" is immediately followed by whitespace or end-of-string.
        """
        # Pattern A: optional initial + (capt|captain|captaine)[.]? + name
        #    e.g. "a capt smith", "capt. jones", "(capt paz)"
        #
        # We replaced the original '([a-z]+)\b' with '([a-z]+)(?=\s|$)',
        # so that "capt re-eval" will NOT match name="re".
        pattern_a = re.compile(
            r'\b'                      # word boundary before possible initial
            r'([a-z]\.?\s+)?'          # optional "a " or "b. " as single-letter initial
            r'(capt|captain|captaine)\.?\s+'  # the title + optional dot + space
            r'([a-z]+)'                # capture the name
            r'(?=\s|$)',               # ensure it’s followed by whitespace or end-of-string
            re.IGNORECASE
        )

        matches_a = list(pattern_a.finditer(text))
        for m in reversed(matches_a):
            name = m.group(3)  # the “name” after "capt"/"captain"/"captaine"
            if len(name) > 1:
                names_to_remove.add(name.lower())
            text = text[:m.start()] + text[m.end():]

        # Pattern B: (capt|captain|captaine)[.]? + single-letter initial + "." + name
        #    e.g. "capt a. smith", "captain b. jones"
        # Again, we replaced '([a-z]+)\b' with '([a-z]+)(?=\s|$)'.
        pattern_b = re.compile(
            r'\b'                           # word boundary before the title
            r'(capt|captain|captaine)\.?\s+'  # title + optional dot + space
            r'[a-z]\.\s+'                   # single-letter initial + dot + space
            r'([a-z]+)'                     # capture the name
            r'(?=\s|$)',                    # ensure it’s followed by whitespace or end-of-string
            re.IGNORECASE
        )

        matches_b = list(pattern_b.finditer(text))
        for m in reversed(matches_b):
            name = m.group(2)
            if len(name) > 1:
                names_to_remove.add(name.lower())
            text = text[:m.start()] + text[m.end():]

        return text

    print("Step 1: Removing 'capt'/'captain'/'captaine' patterns...")
    processed_texts = []
    for i, text in enumerate(s):
        if not text:
            processed_texts.append("")
            continue

        original = text
        cleaned = process_captain_patterns(text)
        if cleaned != original:
            print(f"  Row {i}: '{original}' → '{cleaned}'")
        processed_texts.append(cleaned)

    s = pd.Series(processed_texts)

    # Step 1.5: Remove standalone "capt", "capt.", "captain", "captain.", "captaine", "captaine."
    print("\nStep 1.5: Removing standalone 'capt', 'captain', 'captaine' titles...")
    standalone_pattern = re.compile(r'\b(capt|captain|captaine)\.?\b', re.IGNORECASE)
    total_standalone = s.str.count(standalone_pattern).sum()
    if total_standalone > 0:
        print(f"  Removing standalone titles ({total_standalone} occurrences)")
        s = s.str.replace(standalone_pattern, "", regex=True)

    # Step 2: Report which names we collected
    print(f"\nStep 2: Found {len(names_to_remove)} names to remove globally:")
    for nm in sorted(names_to_remove):
        print(f"  - {nm}")

    # Step 3: Remove all occurrences of those collected names (as whole words)
    if names_to_remove:
        print("\nStep 3: Removing all instances of collected names...")
        for nm in names_to_remove:
            name_pattern = re.compile(rf'\b{re.escape(nm)}\b', re.IGNORECASE)
            count_occurrences = s.str.count(name_pattern).sum()
            if count_occurrences > 0:
                print(f"  Removing '{nm}' ({count_occurrences} occurrences)")
                s = s.str.replace(name_pattern, "", regex=True)

    # Step 4: Collapse multiple spaces → single, then trim
    s = s.str.replace(r'\s+', " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "captain names removed"
    )

    df[text_col] = s
    return df, word_diff


## ----- Remove CPL and SGT Names ----- ##

def remove_cpl_sgt_names(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove 'cpl' and 'sgt' name patterns from text data, including instances where these titles
    are concatenated with a name or surrounded by random punctuation. """

    df = df.copy()

    # Step 0: Lowercase, fill NaN, strip whitespace
    s = df[text_col]
    s_original = s.copy()

    # Step 0: Fix concatenations like "cpljohn" → "cpl john", "sgtpaz" → "sgt paz"
    print("Step 0: Fixing concatenated 'cpl' or 'sgt' with names...")
    fixed_texts = []
    concat_pattern = re.compile(r'\b(cpl|sgt)([a-z]+)\b', re.IGNORECASE)

    for i, text in enumerate(s):
        if not text:
            fixed_texts.append("")
            continue

        fixed = concat_pattern.sub(r'\1 \2', text)
        if fixed != text:
            print(f"  Row {i}: '{text}' → '{fixed}'")
        fixed_texts.append(fixed)

    s = pd.Series(fixed_texts)

    # We'll collect any "name" longer than one character that follows "cpl"/"sgt"
    names_to_remove: Set[str] = set()

    # Step 1: Find & remove "cpl"/"sgt" patterns, collecting names
    def process_cpl_sgt_patterns(text: str) -> str:
        """
        Process a single string to remove:
          - optional single-letter initial + title + name
            e.g. "a cpl smith", "cpl jones", "(cpl paz)"
          - title + single-letter initial + "." + name
            e.g. ".cpl a. smith", "(sgt b. jones)", etc.
        But only if the "name" is immediately followed by whitespace or end-of-string.
        """
        # Pattern A: optional initial + (cpl|sgt)[.]? + name
        #    e.g. "a cpl smith", "cpl. jones", "(cpl paz)"
        #
        # We replaced the original '([a-z]+)\b' with '([a-z]+)(?=\s|$)',
        # so that "cpl re-eval" will NOT match name="re".
        pattern_a = re.compile(
            r'\b'  # word boundary before possible initial
            r'([a-z]\.?\s+)?'  # optional "a " or "b. " as single-letter initial
            r'(cpl|sgt)\.?\s+'  # the title + optional dot + space
            r'([a-z]+)'  # capture the name
            r'(?=\s|$)',  # ensure it's followed by whitespace or end-of-string
            re.IGNORECASE
        )

        matches_a = list(pattern_a.finditer(text))
        for m in reversed(matches_a):
            name = m.group(3)  # the "name" after "cpl"/"sgt"
            if len(name) > 1:
                names_to_remove.add(name.lower())
            text = text[:m.start()] + text[m.end():]

        # Pattern B: (cpl|sgt)[.]? + single-letter initial + "." + name
        #    e.g. "cpl a. smith", "sgt b. jones"
        # Again, we replaced '([a-z]+)\b' with '([a-z]+)(?=\s|$)'.
        pattern_b = re.compile(
            r'\b'  # word boundary before the title
            r'(cpl|sgt)\.?\s+'  # title + optional dot + space
            r'[a-z]\.\s+'  # single-letter initial + dot + space
            r'([a-z]+)'  # capture the name
            r'(?=\s|$)',  # ensure it's followed by whitespace or end-of-string
            re.IGNORECASE
        )

        matches_b = list(pattern_b.finditer(text))
        for m in reversed(matches_b):
            name = m.group(2)
            if len(name) > 1:
                names_to_remove.add(name.lower())
            text = text[:m.start()] + text[m.end():]

        return text

    print("Step 1: Removing 'cpl'/'sgt' patterns...")
    processed_texts = []
    for i, text in enumerate(s):
        if not text:
            processed_texts.append("")
            continue

        original = text
        cleaned = process_cpl_sgt_patterns(text)
        if cleaned != original:
            print(f"  Row {i}: '{original}' → '{cleaned}'")
        processed_texts.append(cleaned)

    s = pd.Series(processed_texts)

    # Step 1.5: Remove standalone "cpl", "cpl.", "sgt", "sgt."
    # BUT preserve "1yr cpl" and "1yr sgt" patterns
    print("\nStep 1.5: Removing standalone 'cpl', 'sgt' titles (but preserving '1yr cpl/sgt')...")

    # Create a pattern that matches standalone cpl/sgt but NOT when preceded by "1yr"
    # Use negative lookbehind to exclude "1yr cpl" and "1yr sgt"
    standalone_pattern = re.compile(r'(?<!1yr\s)\b(cpl|sgt)\.?\b', re.IGNORECASE)
    total_standalone = s.str.count(standalone_pattern).sum()
    if total_standalone > 0:
        print(f"  Removing standalone titles ({total_standalone} occurrences)")
        s = s.str.replace(standalone_pattern, "", regex=True)

    # Step 2: Report which names we collected
    print(f"\nStep 2: Found {len(names_to_remove)} names to remove globally:")
    for nm in sorted(names_to_remove):
        print(f"  - {nm}")

    # Step 3: Remove all occurrences of those collected names (as whole words)
    if names_to_remove:
        print("\nStep 3: Removing all instances of collected names...")
        for nm in names_to_remove:
            name_pattern = re.compile(rf'\b{re.escape(nm)}\b', re.IGNORECASE)
            count_occurrences = s.str.count(name_pattern).sum()
            if count_occurrences > 0:
                print(f"  Removing '{nm}' ({count_occurrences} occurrences)")
                s = s.str.replace(name_pattern, "", regex=True)

    # Step 4: Collapse multiple spaces → single, then trim
    s = s.str.replace(r'\s+', " ", regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "captain and sergeant names removed"
    )

    df[text_col] = s
    return df, word_diff


## ----- Remove Numeric Codes ----- ##

def remove_numeric_codes(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove numeric codes and clean up exam types """

    df = df.copy()
    s = df[text_col]
    s_original = s.copy()

    # Step 1: Remove patterns of "00" (multiple zeros)
    s = s.str.replace(r'\b00+\b', '', regex=True)  # Remove standalone "00", "000", etc.
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()  # Clean up spaces

    # Step 2: Remove numeric codes but keep meaningful words
    def remove_codes_keep_words(text):
        """Remove numeric codes but preserve meaningful words"""
        if not text or text.strip() == "":
            return ""

        text = text.strip()

        # Split by common separators
        parts = re.split(r'[//]+', text)  # Split on //
        cleaned_parts = []

        for part in parts:
            part = part.strip()
            if not part:
                continue

            # Remove specific code patterns from each part
            words = part.split()
            filtered_words = []

            for word in words:
                # Skip empty words, but keep single characters/digits that might be meaningful
                if len(word) == 0:
                    continue

                # Remove punctuation for exploratory_data_analysis but keep original word
                clean_word = re.sub(r'[^\w]', '', word.lower())

                # Patterns to remove:
                should_remove = False

                # Pattern 1: Letter + 4+ digits (b45225845, c10821199, r72504049)
                if re.match(r'^[a-z]\d{4,}$', clean_word):
                    should_remove = True

                # Pattern 2: Short letter + numbers (cf530, k59, t51242343) - but only if 3+ digits
                elif re.match(r'^[a-z]{1,2}\d{3,}$', clean_word):
                    should_remove = True

                # Pattern 3: Pure number sequences 6+ digits (526508, 242343)
                elif re.match(r'^\d{6,}$', clean_word):
                    should_remove = True

                # Pattern 4: Medium number sequences that are clearly codes (not years/dates/weeks)
                elif re.match(r'^\d{3,5}$', clean_word):
                    # Keep if it might be a year (1900-2099) or day/month
                    if not (1900 <= int(clean_word) <= 2099 or int(clean_word) <= 31):
                        should_remove = True

                # NEW: Keep single and double digit numbers (1-99) as they're likely meaningful
                # These could be weeks, days, visits, etc.
                elif re.match(r'^\d{1,2}$', clean_word):
                    should_remove = False  # Explicitly keep these

                # Keep meaningful words and single digits
                if not should_remove:
                    filtered_words.append(word)

            # Join the filtered words back
            cleaned_part = ' '.join(filtered_words).strip()
            if cleaned_part:
                cleaned_parts.append(cleaned_part)

        # Join parts back with appropriate separator
        result = ' '.join(cleaned_parts)

        # Clean up extra spaces
        result = re.sub(r'\s+', ' ', result).strip()

        return result

    # Apply the cleaning function
    s = s.apply(remove_codes_keep_words)

    # Step 3: Clean up any remaining patterns
    # Remove entries that are just punctuation or very short (but keep single meaningful digits)
    s = s.str.replace(r'^[^a-z0-9]*$', '', regex=True)  # Remove if no letters or digits
    s = s.str.replace(r'^\s*[-/\\,.;:]+\s*$', '', regex=True)  # Remove if just punctuation

    # Final cleanup
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "numeric codes removed"
    )

    df[text_col] = s
    return df, word_diff


## ----- Remove Names ----- ##

def remove_names(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Remove specific names and related patterns from text data. """

    df = df.copy()
    s = df[text_col]
    s_original = s.copy()

    # Names to remove (exact word matches)
    names_to_remove = [
        "chaudhari", "chaurdhari", "mansfield", "grabowski", "hopkins", "lavoie", "lra", "normand", "drolet", "vaillancourt",
        "melaniem", "korosi", "mcpl", "soliman", "kalgi", "pawluk", "russu", "chan", "faits", "tawell", "chirurgicale",
        "bianca", "robin", "jorge", "wo", "woodcroft", "khosravi", "lehtinen", "ville", "skidmore", "greffe",
        "macdonald", "valcartier", "2.201valcartier", "barker", "schneider", "irwin", "wong", "sheehy", 'cho',
        "helen", "hillier", "humble", "kelly", "wheeler", "buchanan", "jc", "olsen", "stewart taylor",
        "doidge", "swan", "boutliier", "harvey", "hardwick", "chaffey", "rdh", "louise", "chirurgivale", "fournisseur",
        "padua", "maria", "germano", "sweeny", "reed", "ant", "vanasse", "suivi", "losier", "ykf", "fait",
        "petroff", "t. mcfadden", "stevens", "tara", "tawall", "thompson", "turenne", "louisechamppigny", "thomson",
        "vaillancourt", "castellanos", "fiche", "picard", "mclean", "louise champigny", "tawnya", "yorganci", "yera",
        "wheeler217", "westlake", "winnet", "carter", "carte", "valcartier", ". winnet", "winnett", "chirurgie", "atkinson",
        "blackmoreb16739292", "bouchard", "glenna", "sullivan", "desbiens", "falardeau", "melanie", "cgrabowski", "richards"
    ]

    # Step 1: Remove exact word matches for regular names
    for name in names_to_remove:
        pattern = rf'\b{re.escape(name)}\b'
        s = s.str.replace(pattern, '', regex=True)

    # Step 2: Handle multi-word combinations
    multi_word_patterns = [
        r'\bmelaniem\s+korosi\b',
        r'\bbianca\s+robin\b',
        r'\br\.\s*shaw\b',
        r'\bbujold\s+jc\b'
    ]

    for pattern in multi_word_patterns:
        s = s.str.replace(pattern, '', regex=True)

    # Step 3: Special handling for "shaw" and "bujold" - remove entire words containing them
    def remove_words_containing_substrings(text):
        """Remove entire words that contain 'shaw' or 'bujold' as substrings"""
        if not text or text.strip() == "":
            return ""

        words = text.split()
        filtered_words = []

        for word in words:
            # Remove punctuation for checking but keep original word structure
            clean_word = re.sub(r'[^\w]', '', word.lower())

            # Check if word contains 'shaw' or 'bujold' as substring
            if 'shaw' in clean_word or 'bujold' in clean_word:
                continue  # Skip this word entirely
            else:
                filtered_words.append(word)

        return ' '.join(filtered_words)

    s = s.apply(remove_words_containing_substrings)

    # Step 4: Clean up extra spaces and punctuation
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()

    # Remove entries that are just punctuation
    s = s.str.replace(r'^[^\w]*$', '', regex=True)

    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "names removed"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Years ----- ##

def normalize_year_annual(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize year and annual variations """

    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\b(\d+)\s+years?\b", r"\1 yr", regex=True)                          # 1) "1 year" → "1 yr", "2 year" → "2 yr"
    s = s.str.replace(r"\b(\d+)\s+yrs?\b", r"\1 yr", regex=True)                            # 2) "1 yr" → "1 yr" (standardize)
    s = s.str.replace(r"\b(\d+)yrs?\b", r"\1 yr", regex=True)                               # 3) Handle attached number+year: "1yr" → "1 yr"
    s = s.str.replace(r"\b(\d+)years?\b", r"\1 yr", regex=True)                             # 4) Handle attached number+year: "1year" → "1 yr"
    s = s.str.replace(r"\b(\d+)\s*(?:years?|yeaer)\b", r"\1 yr", regex=True)                # 5) Handle misspellings: "1yeaer" → "1 yr"
    s = s.str.replace(r"(?<!\d\s)\byears?\b", "1 yr", regex=True)                           # 6) Standalone year without preceding numbers → "1 yr"
    s = s.str.replace(r"(?<!\d\s)\byrs?\b", "1 yr", regex=True)                             # 7) Standalone yr without preceding numbers → "1 yr"
    s = s.str.replace(r"(?<!\d\s)\byeaers?\b", "1 yr", regex=True)                          # 8) Standalone misspelling → "1 yr"
    s = s.str.replace(r"\byer\b", "yr", regex=True)
    s = s.str.replace(r'\bannueel\b', 'yearly', regex=True)
    s = s.str.replace(r'\bannel\b', 'yearly', regex=True)

    # Annual/yearly normalizations
    s = s.str.replace(r"\bannual-?\b", "yearly", regex=True)                                # 9) "annual" → "yearly"
    s = s.str.replace(r"\bannuel\b", "yearly", regex=True)                                  # 10) "annuel" (French) → "yearly"
    s = s.str.replace(r"\bannnual\b", "yearly", regex=True)                                 # 11) "annnual" (misspelling) → "yearly"
    s = s.str.replace(r"\byearly\b", "yearly", regex=True)                                  # 12) "yearly" → "yearly" (standardize)
    s = s.str.replace(r'\bannuelle\b', 'yearly', regex=True)
    s = s.str.replace(r'\bannulle\b', 'yearly', regex=True)

    # Punctuation cleanup
    s = s.str.replace(r'\b(\d+ yr|yearly)[,;:.!?]+(\s|$)', r'\1\2', regex=True)             # 13) Remove standalone punctuation
    s = s.str.replace(r'(^|\s)[,;:_.!?]+(\d+ yr|yearly)\b', r'\1\2', regex=True)            # 14) Remove leading punctuation
    s = s.str.replace(r"-(\d+ yr)", r"- \1", regex=True)                                    # 15) Fix "-1 yr" → "- 1 yr"
    s = s.str.replace(r"-yearly", "- yearly", regex=True)                                   # 16) Fix "-yearly" → "- yearly"
    s = s.str.replace(r"\((\d+ yr)\)", r"\1", regex=True)                                   # 17) Remove complete parentheses
    s = s.str.replace(r"\((\d+ yr)", r"\1", regex=True)                                     # 18) Remove opening parenthesis
    s = s.str.replace(r"\(yearly\)", "yearly", regex=True)                                  # 19) Remove parentheses around yearly
    s = s.str.replace(r"\(yearly", "yearly", regex=True)                                    # 20) Remove opening parenthesis from yearly
    s = s.str.replace(r"([/\\])(\d+ yr)", r"\1 \2", regex=True)                             # 21) Handle slash punctuation
    s = s.str.replace(r"([/\\])yearly", r"\1 yearly", regex=True)                           # 22) Handle slash with yearly

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "year/annual normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Month ----- ##

def normalize_month(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize month variations """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\b(\d+)\s+months?\b", r"\1 mth", regex=True)                        # 1) "4 month" → "4 mth", "6 months" → "6 mth"
    s = s.str.replace(r"\b(\d+)\s+mths?\b", r"\1 mth", regex=True)                          # 2) "4 mth" → "4 mth" (standardize)
    s = s.str.replace(r"\b(\d+)mths?\b", r"\1 mth", regex=True)                             # 3) Handle attached: "4mth" → "4 mth"
    s = s.str.replace(r"\b(\d+)months?\b", r"\1 mth", regex=True)                           # 4) Handle attached: "6month" → "6 mth"
    s = s.str.replace(r"(?<!\d\s)\bmonths?\b", "1 mth", regex=True)                         # 5) Standalone month without preceding numbers → "1 mth"
    s = s.str.replace(r"(?<!\d\s)\bmths?\b", "1 mth", regex=True)                           # 6) Standalone mth without preceding numbers → "1 mth"
    s = s.str.replace(r"(\d+)m\b", r"\1 mth", regex=True)
    s = s.str.replace(r"(\d+)mos?\b\.?", r"\1 mth", regex=True)
    s = s.str.replace(r'(\d+)\s+m\b', r'\1 mths', regex=True)
    s = s.str.replace(r'(\d+)\s+mos\b', r'\1 mth', regex=True)
    s = s.str.replace(r'(\d+)\s+mrc\b', r'\1 mth', regex=True)
    s = s.str.replace(r'(\d+)mrc\b', r'\1 mth', regex=True)
    s = s.str.replace(r'\bmois\b', 'mths', regex=True)

    # Punctuation cleanup
    s = s.str.replace(r'\b(\d+ mth)[,;:.!?]+(\s|$)', r'\1\2', regex=True)                   # 7) Remove standalone punctuation
    s = s.str.replace(r'(^|\s)[,;:_.!?]+(\d+ mth)\b', r'\1\2', regex=True)                  # 8) Remove leading punctuation
    s = s.str.replace(r"-(\d+ mth)", r"- \1", regex=True)                                   # 9) Fix "-4 mth" → "- 4 mth"
    s = s.str.replace(r"\((\d+ mth)\)", r"\1", regex=True)                                  # 10) Remove complete parentheses
    s = s.str.replace(r"\((\d+ mth)", r"\1", regex=True)                                    # 11) Remove opening parenthesis
    s = s.str.replace(r"([/\\])(\d+ mth)", r"\1 \2", regex=True)                            # 12) Handle slash punctuation
    s = s.str.replace(r"\bmo\b", r"mth", regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "month normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Week ----- ##

def normalize_week(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize week variations """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\b(\d+)\s+weeks?\b", r"\1 wk", regex=True)                          # 1) "6 week" → "6 wk", "8 weeks" → "8 wk"
    s = s.str.replace(r"\b(\d+)\s+wks?\b", r"\1 wk", regex=True)                            # 2) "6 wk" → "6 wk" (standardize)
    s = s.str.replace(r"\b(\d+)wks?\b", r"\1 wk", regex=True)                               # 3) Handle attached: "6wk" → "6 wk"
    s = s.str.replace(r"\b(\d+)weeks?\b", r"\1 wk", regex=True)                             # 4) Handle attached: "8wks" → "8 wk"
    s = s.str.replace(r"(?<!\d\s)\bweeks?\b", "1 wk", regex=True)                           # 5) Standalone week without preceding numbers → "1 wk"
    s = s.str.replace(r"(?<!\d\s)\bwks?\b", "1 wk", regex=True)                             # 6) Standalone wks without preceding numbers → "1 wk"
    s = s.str.replace(r'\bsemaines\b', 'wks', regex=True)

    # Punctuation cleanup
    s = s.str.replace(r'\b(\d+ wk)[,;:.!?]+(\s|$)', r'\1\2', regex=True)                    # 7) Remove standalone punctuation
    s = s.str.replace(r'(^|\s)[,;:_.!?]+(\d+ wk)\b', r'\1\2', regex=True)                   # 8) Remove leading punctuation
    s = s.str.replace(r"-(\d+ wk)", r"- \1", regex=True)                                    # 9) Fix "-6 wk" → "- 6 wk"
    s = s.str.replace(r"\((\d+ wk)\)", r"\1", regex=True)                                   # 10) Remove complete parentheses
    s = s.str.replace(r"\((\d+ wk)", r"\1", regex=True)                                     # 11) Remove opening parenthesis
    s = s.str.replace(r"([/\\])(\d+ wk)", r"\1 \2", regex=True)                             # 12) Handle slash punctuation

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "week normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Mandibular ----- ##

def normalize_mandibular(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "mandibular" """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bmandibule\b", "mandibular", regex=True)                           # 1) "mandibule" (French) → "mandibular"
    s = s.str.replace(r"(?<!nor)\bmand\b", "mandibular", regex=True)                        # 2) Standalone "mand" → "mandibular" (exclude "normand")

    # Handle "mand" in dental contexts
    dental_contexts = [
        r"probing\s+mand\b", r"perio\s+mand\b", r"charting\s+mand\b", r"data collection\s+mand\b",
        r"re-eval\s+mand\b", r"\bmand\s+probing", r"\bmand\s+teeth", r"\bmand\s+arch",
        r"\bmand\s+only", r"1 year\s+re-eval\s+mand\b", r"yearly\s+.*\s+mand\b"
    ]

    for i, pattern in enumerate(dental_contexts, 3):                                        # 3-13) Handle "mand" in dental contexts
        s = s.str.replace(pattern, lambda m: m.group(0).replace('mand', 'mandibular'), regex=True)

    s = s.str.replace(r"\bmand$", "mandibular", regex=True)                                 # 14) "mand" at end of dental phrases → "mandibular"

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "mandibular normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Maxillary ----- ##

def normalize_maxillary(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize all variations of "maxillary" """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bmaxillaire\b", "maxillary", regex=True)                           # 1) "maxillaire" (French) → "maxillary"
    s = s.str.replace(r"\bmaxillar\b", "maxillary", regex=True)                             # 2) "maxillar" (incomplete) → "maxillary"
    s = s.str.replace(r"\bmax\.(\w+)", r"maxillary \1", regex=True)                         # 3) "max.sup" → "maxillary sup"
    s = s.str.replace(r"\bmax\.", "maxillary", regex=True)                                  # 4) "max." → "maxillary"

    # Handle "max" in dental contexts
    dental_contexts = [
        r"pockets\s+max\b", r"perio\s+.*\s+max\b", r"charting\s+.*\s+max\b", r"data collection\s+.*\s+max\b",
        r"re-eval\s+.*\s+max\b", r"acquisition\s+.*\s+max\b", r"\bmax\s+only", r"\bmax\s+perio",
        r"\bmax\s+charting", r"\bmax\s+probing", r"\bmax\s+probe", r"\bmax\s+after",
        r"recessions\s+max\b", r"\bmax\s+4mm", r"\bmax\s+anterior", r"1 year\s+.*\s+max\b",
        r"yearly\s+.*\s+max\b", r"month\s+.*\s+max\b"
    ]

    for i, pattern in enumerate(dental_contexts, 5):                                        # 5-21) Handle "max" in dental contexts
        s = s.str.replace(pattern, lambda m: m.group(0).replace('max', 'maxillary'), regex=True)

    s = s.str.replace(r"\bmax$", "maxillary", regex=True)                                   # 22) "max" at end of dental phrases → "maxillary"

    # Additional max beginning patterns
    max_beginning_patterns = [
        r"\bmax\s+only", r"\bmax\s+perio", r"\bmax\s+charting",
        r"\bmax\s+probing", r"\bmax\s+probe", r"\bmax\s+anterior"
    ]

    for i, pattern in enumerate(max_beginning_patterns, 23):                                # 23-28) Handle "max" at beginning
        s = s.str.replace(pattern, lambda m: m.group(0).replace('max', 'maxillary'), regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "maxillary normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize French Text And Symbols ----- ##

def normalize_french_text_and_symbols(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize French text elements and symbols """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\s+des\s+", " ", regex=True)                                        # 1) Remove " des " (French definite article)
    s = s.str.replace(r"^des\s+", "", regex=True)                                           # 2) Remove "des " at start
    s = s.str.replace(r"\s+des$", "", regex=True)                                           # 3) Remove " des" at end
    s = s.str.replace(r"\bsondage\b", "probing", regex=True)                                # 4) "sondage" → "probing"
    s = s.str.replace(r"\bseulement\b", "only", regex=True)                                 # 5) "seulement" → "only"
    s = s.str.replace(r"\bsondaga\b", "probing", regex=True)                                # 6) "sondaga" → "probing" (misspelling)
    s = s.str.replace(r"(\w+)\s+et\s+(\w+)", r"\1 and \2", regex=True)                      # 7) Convert "et" to "and" when between words
    s = s.str.replace(r"&", "and", regex=True)                                              # 8) Convert "&" to "and"
    s = s.str.replace(r">>", ">", regex=True)                                               # 9) Convert ">>" → ">"
    s = s.str.replace(r"<<", "<", regex=True)                                               # 10) Convert "<<" → "<"
    s = s.str.replace(r">\s+(\d+)", r">\1", regex=True)                                     # 11) Remove spaces around comparison operators
    s = s.str.replace(r"<\s+(\d+)", r"<\1", regex=True)                                     # 12) "< 3" → "<3"
    s = s.str.replace(r"=\s+(\d+)", r"=\1", regex=True)                                     # 13) "= 5" → "=5"
    s = s.str.replace(r">=\s+(\d+)", r">=\1", regex=True)                                   # 14) ">= 4" → ">=4"
    s = s.str.replace(r"<=\s+(\d+)", r"<=\1", regex=True)                                   # 15) "<= 3" → "<=3"

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "french text and symbols normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Acquisition to Data Collection ----- ##

def normalize_acquisition_to_data_collection(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize acquisition variations to "data collection" """

    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bacquisition\s+donnees\b", "data collection", regex=True)          # 1) "acquisition donnees" → "data collection"
    s = s.str.replace(r"\bacquisition\s+do\.?\b", "data collection", regex=True)            # 2) "acquisition do" → "data collection"
    s = s.str.replace(r"\bacquisition\b", "data collection", regex=True)                    # 3) standalone "acquisition" → "data collection"

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "acquisition to data collection normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Full Mouth Perio ----- ##

def normalize_fmp(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize "fmp" variations to "full mouth perio" """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bfmp\d+", "fmp", regex=True)                                       # 1) "fmp" followed by numbers → "fmp"
    s = s.str.replace(r"\bfmp-([a-z]+)", r"full mouth perio \1", regex=True)                # 2) "fmp-assessment" → "full mouth perio assessment"
    s = s.str.replace(r"\bfmp[^\w\s]*(?=\s|$)", "full mouth perio", regex=True)             # 3) "fmp" with trailing punctuation → "full mouth perio"
    s = s.str.replace(r"[^\w\s]+fmp\b", " full mouth perio", regex=True)                    # 4) "fmp" with leading punctuation → "full mouth perio"
    s = s.str.replace(r"\(fmp\)", "full mouth perio", regex=True)                           # 5) "(fmp)" → "full mouth perio"
    s = s.str.replace(r"\bfmp\b", "full mouth perio", regex=True)                           # 6) standalone "fmp" → "full mouth perio"

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "full mouth perio normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Variables ----- ##

def normalize_variables(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize various dental examination variables """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bsup\b", "suppuration", regex=True)                                # 1) "sup" → "suppuration"
    s = s.str.replace(r"\bbop\b", "bleeding on probing", regex=True)                        # 2) "bop" → "bleeding on probing"
    s = s.str.replace(r"\bmobilities\b", "mobility", regex=True)                            # 3) "mobilities" → "mobility"
    s = s.str.replace(r"\bindexing\b", "index", regex=True)                                 # 4) "indexing" → "index"

    # Handle variables with attached symbols/numbers
    s = s.str.replace(r"\bsup([#\d><=+\-])", r"suppuration \1", regex=True)                 # 5) "sup" with attached symbols/numbers
    s = s.str.replace(r"\bbop([#\d><=+\-])", r"bleeding on probing \1", regex=True)         # 6) "bop" with attached symbols/numbers
    s = s.str.replace(r"\bmobility([#\d><=+\-])", r"mobility \1", regex=True)               # 7) "mobility" with attached symbols/numbers
    s = s.str.replace(r"\bindex([#\d><=+\-])", r"index \1", regex=True)                     # 8) "index" with attached symbols/numbers

    # Ensure variables are separated from other words/symbols
    s = s.str.replace(r"\bsuppuration([^\s])", r"suppuration \1", regex=True)               # 9) Handle words/symbols stuck to end of variables
    s = s.str.replace(r"\bmobility([^\s])", r"mobility \1", regex=True)                     # 10) Handle mobility separation
    s = s.str.replace(r"\bindex([^\s])", r"index \1", regex=True)                           # 11) Handle index separation
    s = s.str.replace(r"\bbleeding on probing([^\s])", r"bleeding on probing \1", regex=True)  # 12) Handle bleeding on probing separation
    s = s.str.replace(r"([^\s])suppuration\b", r"\1 suppuration", regex=True)               # 13) Handle words stuck to beginning of variables
    s = s.str.replace(r"([^\s])mobility\b", r"\1 mobility", regex=True)                     # 14) Handle mobility beginning separation
    s = s.str.replace(r"([^\s])index\b", r"\1 index", regex=True)                           # 15) Handle index beginning separation
    s = s.str.replace(r"([^\s])bleeding on probing\b", r"\1 bleeding on probing", regex=True)  # 16) Handle bleeding on probing beginning separation


    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # Handle punctuation for each variable
    for variable in ["suppuration", "mobility", "index"]:
        s = s.str.replace(rf"{variable}{punct_pattern}(\w)", rf"{variable} \1 \2", regex=True)      # 17-19) Handle punctuation after variables
        s = s.str.replace(rf"{variable}{punct_pattern}\s+(\w)", rf"{variable} \1 \2", regex=True)   # 20-22) Handle spaced punctuation after variables
        s = s.str.replace(rf"(\w){punct_pattern}{variable}", rf"\1 \2 {variable}", regex=True)      # 23-25) Handle punctuation before variables
        s = s.str.replace(rf"(\w)\s+{punct_pattern}{variable}", rf"\1 \2 {variable}", regex=True)   # 26-28) Handle spaced punctuation before variables

    # Special handling for "bleeding on probing" punctuation
    s = s.str.replace(rf"bleeding on probing{punct_pattern}(\w)", r"bleeding on probing \1 \2", regex=True)  # 29) Handle punctuation after bleeding on probing
    s = s.str.replace(rf"bleeding on probing{punct_pattern}\s+(\w)", r"bleeding on probing \1 \2", regex=True)  # 30) Handle spaced punctuation after bleeding on probing
    s = s.str.replace(rf"(\w){punct_pattern}bleeding on probing", r"\1 \2 bleeding on probing", regex=True)  # 31) Handle punctuation before bleeding on probing
    s = s.str.replace(rf"(\w)\s+{punct_pattern}bleeding on probing", r"\1 \2 bleeding on probing", regex=True)  # 32) Handle spaced punctuation before bleeding on probing

    # Remove standalone punctuation at the end of variables
    s = s.str.replace(r"\bsuppuration[,;:.!?]+(\s|$)", r"suppuration\1", regex=True)        # 33) Remove punctuation at end of suppuration
    s = s.str.replace(r"\bmobility[,;:.!?]+(\s|$)", r"mobility\1", regex=True)              # 34) Remove punctuation at end of mobility
    s = s.str.replace(r"\bindex[,;:.!?]+(\s|$)", r"index\1", regex=True)                    # 35) Remove punctuation at end of index
    s = s.str.replace(r"\bbleeding on probing[,;:.!?]+(\s|$)", r"bleeding on probing\1", regex=True)  # 36) Remove punctuation at end of bleeding on probing

    # Remove standalone punctuation at the beginning of variables
    s = s.str.replace(r"(^|\s)[,;_:.!?]+suppuration\b", r"\1suppuration", regex=True)       # 37) Remove punctuation at beginning of suppuration
    s = s.str.replace(r"(^|\s)[,;_:.!?]+mobility\b", r"\1mobility", regex=True)             # 38) Remove punctuation at beginning of mobility
    s = s.str.replace(r"(^|\s)[,;_:.!?]+index\b", r"\1index", regex=True)                   # 39) Remove punctuation at beginning of index
    s = s.str.replace(r"(^|\s)[,;_:.!?]+bleeding on probing\b", r"\1bleeding on probing", regex=True)  # 40) Remove punctuation at beginning of bleeding on probing

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "variables normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Hygeinist ----- ##

def normalize_hygienist(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize various hygienist-related terms """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bhygiene\b", "hygienist", regex=True)                              # 1) "hygiene" → "hygienist"
    s = s.str.replace(r"\bhyg\b", "hygienist", regex=True)                                  # 2) "hyg" → "hygienist"
    s = s.str.replace(r"-hyg\b", "- hygienist", regex=True)                                 # 3) "-hyg" → "- hygienist"
    s = s.str.replace(r"-hygiene\b", "- hygienist", regex=True)                             # 4) "-hygiene" → "- hygienist"
    s = s.str.replace(r"\bhyg([#\d><=+\-])", r"hygienist \1", regex=True)                   # 5) "hyg" with attached symbols/numbers
    s = s.str.replace(r"\bhygiene([#\d><=+\-])", r"hygienist \1", regex=True)              # 6) "hygiene" with attached symbols/numbers
    s = s.str.replace(r"\bhygienist([^\s])", r"hygienist \1", regex=True)                   # 7) Handle words/symbols stuck to end of "hygienist"
    s = s.str.replace(r"([^\s])hygienist\b", r"\1 hygienist", regex=True)                   # 8) Handle words/symbols stuck to beginning of "hygienist"
    s = s.str.replace(r'\bhygit\b', 'hygienist', regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 9) Handle punctuation after "hygienist"
    s = s.str.replace(rf"hygienist{punct_pattern}(\w)", r"hygienist \1 \2", regex=True)
    s = s.str.replace(rf"hygienist{punct_pattern}\s+(\w)", r"hygienist \1 \2", regex=True)

    # 10) Handle punctuation before "hygienist"
    s = s.str.replace(rf"(\w){punct_pattern}hygienist", r"\1 \2 hygienist", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}hygienist", r"\1 \2 hygienist", regex=True)

    # 11) Remove standalone punctuation at the end of "hygienist"
    s = s.str.replace(r"\bhygienist[,;:.!?]+(\s|$)", r"hygienist\1", regex=True)

    # 12) Remove standalone punctuation at the beginning of "hygienist"
    s = s.str.replace(r"(^|\s)[,;_:.!?]+hygienist\b", r"\1hygienist", regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "hygienist normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Forensic ----- ##

def normalize_forensic(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize variants of forensic """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bforensics\b", "forensic", regex=True)                             # 1) "forensics" → "forensic" (plural to singular)
    s = s.str.replace(r"\bforenesic\b", "forensic", regex=True)                             # 2) "forenesic" → "forensic" (fix misspelling)
    s = s.str.replace(r'["\'"]+forensic\b', "forensic", regex=True)                         # 3) Remove leading quotes from "forensic"
    s = s.str.replace(r"\bforensic([#\d><=+\-])", r"forensic \1", regex=True)               # 4) "forensic" with attached symbols/numbers
    s = s.str.replace(r"\bforensic([^\s])", r"forensic \1", regex=True)                     # 5) Handle words/symbols stuck to end of "forensic"
    s = s.str.replace(r"([^\s])forensic\b", r"\1 forensic", regex=True)                     # 6) Handle words/symbols stuck to beginning of "forensic"

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 7) Handle punctuation after "forensic"
    s = s.str.replace(rf"forensic{punct_pattern}(\w)", r"forensic \1 \2", regex=True)
    s = s.str.replace(rf"forensic{punct_pattern}\s+(\w)", r"forensic \1 \2", regex=True)

    # 8) Handle punctuation before "forensic"
    s = s.str.replace(rf"(\w){punct_pattern}forensic", r"\1 \2 forensic", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}forensic", r"\1 \2 forensic", regex=True)

    # 9) Remove standalone punctuation at the end of "forensic"
    s = s.str.replace(r"\bforensic[,;:.!?]+(\s|$)", r"forensic\1", regex=True)

    # 10) Remove standalone punctuation at the beginning of "forensic"
    s = s.str.replace(r"(^|\s)[,;_:.!?]+forensic\b", r"\1forensic", regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "forensic normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Consultation ----- ##

def normalize_consultation(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize variants of consultation """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bconsultaion\b", "consultation", regex=True)                       # 1) "consultaion" → "consultation" (fix misspelling)
    s = s.str.replace(r"\bconsulte\b", "consultation", regex=True)                          # 2) "consulte" → "consultation"
    s = s.str.replace(r"\bconsuly\b", "consultation", regex=True)                           # 3) "consuly" → "consultation"
    s = s.str.replace(r"\bconsult\b", "consultation", regex=True)                           # 4) "consult" → "consultation"
    s = s.str.replace(r"\bconsul\b", "consultation", regex=True)                            # 5) "consul" → "consultation"
    s = s.str.replace(r"\bcons\b", "consultation", regex=True)                              # 6) "cons" → "consultation"

    # Handle consultation variations with attached symbols/numbers
    s = s.str.replace(r"\bconsul([#\d><=+\-])", r"consultation \1", regex=True)             # 7) "consul" with attached symbols
    s = s.str.replace(r"\bconsult([#\d><=+\-])", r"consultation \1", regex=True)            # 8) "consult" with attached symbols
    s = s.str.replace(r"\bconsulte([#\d><=+\-])", r"consultation \1", regex=True)           # 9) "consulte" with attached symbols
    s = s.str.replace(r"\bconsuly([#\d><=+\-])", r"consultation \1", regex=True)            # 10) "consuly" with attached symbols

    s = s.str.replace(r"\bconsultation([^\s])", r"consultation \1", regex=True)             # 11) Handle words/symbols stuck to end of "consultation"
    s = s.str.replace(r"([^\s])consultation\b", r"\1 consultation", regex=True)             # 12) Handle words/symbols stuck to beginning of "consultation"
    s = s.str.replace(r'\bconsutt\b', 'consultation', regex=True)
    s = s.str.replace(r'\bconslult\b', 'consultation', regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 13) Handle punctuation after "consultation"
    s = s.str.replace(rf"consultation{punct_pattern}(\w)", r"consultation \1 \2", regex=True)
    s = s.str.replace(rf"consultation{punct_pattern}\s+(\w)", r"consultation \1 \2", regex=True)

    # 14) Handle punctuation before "consultation"
    s = s.str.replace(rf"(\w){punct_pattern}consultation", r"\1 \2 consultation", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}consultation", r"\1 \2 consultation", regex=True)

    # 15) Remove standalone punctuation at the end of "consultation"
    s = s.str.replace(r"\bconsultation[,;:.!?]+(\s|$)", r"consultation\1", regex=True)

    # 16) Remove standalone punctuation at the beginning of "consultation"
    s = s.str.replace(r"(^|\s)[,;_:.!?]+consultation\b", r"\1consultation", regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "consultation normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize New Patient ----- ##

def normalize_new_patient(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize variants of new patient """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bnew pat\b", "new patient", regex=True)                            # 1) "new pat" → "new patient"
    s = s.str.replace(r"\bnew pt\b", "new patient", regex=True)                             # 2) "new pt" → "new patient"
    s = s.str.replace(r"\bnpp\b", "new patient", regex=True)                                # 3) "npp" → "new patient"
    s = s.str.replace(r"\bnp\b", "new patient", regex=True)                                 # 4) "np" → "new patient"
    s = s.str.replace(r"\bnew pt-", "new patient -", regex=True)                            # 5) "new pt-" → "new patient -"

    # Handle other punctuation attached to variations
    s = s.str.replace(r"\bnp([#\d><=+\-])", r"new patient \1", regex=True)                  # 6) "np" with attached symbols
    s = s.str.replace(r"\bnpp([#\d><=+\-])", r"new patient \1", regex=True)                 # 7) "npp" with attached symbols
    s = s.str.replace(r"\bnew pt([#\d><=+\-])", r"new patient \1", regex=True)              # 8) "new pt" with attached symbols
    s = s.str.replace(r"\bnew pat([#\d><=+\-])", r"new patient \1", regex=True)             # 9) "new pat" with attached symbols

    # Handle cases where terms are stuck to other words
    s = s.str.replace(r"\bnpp([a-z]+)", r"new patient \1", regex=True)                      # 10) "nppexam" → "new patient exam"
    s = s.str.replace(r"\bnp([a-z]+)", r"new patient \1", regex=True)                       # 11) "npexam" → "new patient exam"
    s = s.str.replace(r'\(new patient\b', "new patient", regex=True)                        # 12) Remove leading parenthesis from "new patient"

    s = s.str.replace(r"\bnew patient([^\s])", r"new patient \1", regex=True)               # 13) Handle words/symbols stuck to end of "new patient"
    s = s.str.replace(r"([^\s])new patient\b", r"\1 new patient", regex=True)               # 14) Handle words/symbols stuck to beginning of "new patient"

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 15) Handle punctuation after "new patient"
    s = s.str.replace(rf"new patient{punct_pattern}(\w)", r"new patient \1 \2", regex=True)
    s = s.str.replace(rf"new patient{punct_pattern}\s+(\w)", r"new patient \1 \2", regex=True)

    # 16) Handle punctuation before "new patient"
    s = s.str.replace(rf"(\w){punct_pattern}new patient", r"\1 \2 new patient", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}new patient", r"\1 \2 new patient", regex=True)

    # 17) Remove standalone punctuation at the end of "new patient"
    s = s.str.replace(r"\bnew patient[,;:.!?]+(\s|$)", r"new patient\1", regex=True)

    # 18) Remove standalone punctuation at the beginning of "new patient"
    s = s.str.replace(r"(^|\s)[,;_:.!?]+new patient\b", r"\1new patient", regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "new patient normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Normalize Implant ----- ##

def normalize_implant(df: pd.DataFrame, text_col: str = "exam_type"):
    """ Normalize variants of implant """
    df = df.copy()

    s = (df[text_col])
    s_original = s.copy()

    s = s.str.replace(r"\bimplants\b", "implant", regex=True)                               # 1) "implants" → "implant" (plural to singular)
    s = s.str.replace(r"\bimplans\b", "implant", regex=True)                                # 2) "implans" → "implant" (fix misspelling)
    s = s.str.replace(r'\(implant\b', "implant", regex=True)                               # 3) Remove leading parenthesis from "implant"

    # Handle implant variations with attached symbols/numbers
    s = s.str.replace(r"\bimplants([#\d><=+\-])", r"implant \1", regex=True)                # 4) "implants" with attached symbols/numbers
    s = s.str.replace(r"\bimplans([#\d><=+\-])", r"implant \1", regex=True)                 # 5) "implans" with attached symbols/numbers

    s = s.str.replace(r"\bimplant([^\s])", r"implant \1", regex=True)                       # 6) Handle words/symbols stuck to end of "implant"
    s = s.str.replace(r"([^\s])implant\b", r"\1 implant", regex=True)                       # 7) Handle words/symbols stuck to beginning of "implant"
    s = s.str.replace(r'\bimpl\b', 'implant', regex=True)

    # Punctuations
    punct_pattern = r"([/,;:.!?])"

    # 8) Handle punctuation after "implant"
    s = s.str.replace(rf"implant{punct_pattern}(\w)", r"implant \1 \2", regex=True)
    s = s.str.replace(rf"implant{punct_pattern}\s+(\w)", r"implant \1 \2", regex=True)

    # 9) Handle punctuation before "implant"
    s = s.str.replace(rf"(\w){punct_pattern}implant", r"\1 \2 implant", regex=True)
    s = s.str.replace(rf"(\w)\s+{punct_pattern}implant", r"\1 \2 implant", regex=True)

    # 10) Remove standalone punctuation at the end of "implant"
    s = s.str.replace(r"\bimplant[,;:.!?]+(\s|$)", r"implant\1", regex=True)

    # 11) Remove standalone punctuation at the beginning of "implant"
    s = s.str.replace(r"(^|\s)[,;_:.!?]+implant\b", r"\1implant", regex=True)

    # final cleanup: collapse multi-spaces & strip
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()

    # Record changes using the helper function
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "implant normalization"
    )

    df[text_col] = s
    return df, word_diff


## ----- Remove Isolated Numbers ----- ##

def remove_isolated_numbers(df: pd.DataFrame, text_col: str = "exam_type"):
    """Remove values that are just isolated numbers"""
    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)

    # More direct approach - check each value individually
    def is_just_number(val):
        if pd.isna(val) or val == '':
            return False
        # Convert to string and strip whitespace
        val_str = str(val).strip()
        # Check if it's just digits (possibly with one decimal point)
        try:
            float(val_str)
            # If it converts to float, check if it contains only digits and at most one decimal point
            return bool(re.match(r'^\d+(\.\d*)?$', val_str))
        except ValueError:
            return False

    # Apply the function to create mask
    mask = s_original.apply(is_just_number)

    # Create final series
    s_final = s_original.copy()
    s_final[mask] = ''

    # Update dataframe
    df[text_col] = s_final

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s_final, "isolated numbers removal"
    )

    return df, word_diff


## ----- Clinical Perio Exam ----- ##

def normalize_cpe(df: pd.DataFrame, text_col: str = "exam_type"):
    """Convert 'cpe' to 'clinical perio exam'"""
    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.str.replace(r'\bcpe\b', 'clinical perio exam', regex=True)

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "CPE normalization"
    )

    return df, word_diff


## ----- Follow Up ----- #

def normalize_follow_up(df: pd.DataFrame, text_col: str = "exam_type"):
    """C onvert 'f u' to 'follow up', 'f up' to 'follow up', 'follow up' to 'follow-up', and remove trailing punctuation"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.str.replace(r'\bf u\b', 'follow up', regex=True)
    s = s.str.replace(r'\bf up\b', 'follow up', regex=True)
    s = s.str.replace(r'\bfollow up\b', 'follow-up', regex=True)
    s = s.str.replace(r'\bfollow-up[,;:.!?]+', 'follow-up', regex=True)
    s = s.str.replace(r'\bfu\b', 'follow up', regex=True)

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "follow up normalization"
    )

    return df, word_diff


## ----- Base Line ----- ##

def normalize_baseline(df: pd.DataFrame, text_col: str = "exam_type"):
    """Convert 'base line' to 'baseline'"""
    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.str.replace(r'\bbase line\b', 'baseline', regex=True)
    s = s.str.replace(r'\bbasseline\b', 'baseline', regex=True)

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "baseline normalization"
    )

    return df, word_diff


## ----- Normalize Leading Punctuations ----- ##

def normalize_leading_punctuation(df: pd.DataFrame, text_col: str = "exam_type"):
    """Remove random leading punctuation like -, ,, or , but keep < and >"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)

    # Remove leading dashes, commas, and other punctuation but keep < and >
    s = s_original.str.replace(r'^[-,;:.!?_]+\s*', '', regex=True)
    s = s.str.replace(r'^\s*,\s*perio', 'perio', regex=True)

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "leading punctuation cleanup"
    )

    return df, word_diff


## ----- Normalize French Words ----- ##

def normalize_french_au_to_to(df: pd.DataFrame, text_col: str = "exam_type"):
    """Convert French 'au' to English 'to'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.str.replace(r'\bau\b', 'to', regex=True)

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "french au to to normalization"
    )

    return df, word_diff


def normalize_french_traitement(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize French 'traitement(s)' and variations to 'treatment'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize "traitement(s)" and common misspellings to "treatment"
    s = s.str.replace(r'\btraitements?\b', 'treatment', regex=True)
    s = s.str.replace(r'\btraitement\b', 'treatment', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "french traitement normalization"
    )

    return df, word_diff


def normalize_french_externe(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize French 'externe' and variations to 'external'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize "externe" and misspellings to "external"
    s = s.str.replace(r'\bexterne\b', 'external', regex=True)
    s = s.str.replace(r'\bextrene\b', 'external', regex=True)  # Fix misspelling
    s = s.str.replace(r'\bext\b', 'external', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "french externe normalization"
    )

    return df, word_diff


## ----- Normalize Treatment ----- ##

def normalize_treatment(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize misspellings of 'treatment'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize treatment misspellings
    s = s.str.replace(r'\btreatament\b', 'treatment', regex=True)
    s = s.str.replace(r'\btreatmente\b', 'treatment', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "treatment spelling normalization"
    )

    return df, word_diff


## ----- Normalize Civilian ----- ##

def normalize_civil_to_civilian(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'civvie', 'civi', and 'civil' to 'civilian'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize civil variations to civilian
    s = s.str.replace(r'\bcivvie\b', 'civilian', regex=True)
    s = s.str.replace(r'\bcivi\b', 'civilian', regex=True)
    s = s.str.replace(r'\bcivil\b', 'civilian', regex=True)
    s = s.str.replace(r'\bciv\.\b', 'civilian', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "civil to civilian normalization"
    )

    return df, word_diff

## ----- Normalize Referral ----- ##

def normalize_referral(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'ref', 'referra', and 'referred' to 'referral'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize referral variations
    s = s.str.replace(r'\bref\b', 'referral', regex=True)
    s = s.str.replace(r'\breferra\b', 'referral', regex=True)
    s = s.str.replace(r'\breferred\b', 'referral', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "referral spelling normalization"
    )

    return df, word_diff


## ----- Normalize External ----- ##

def normalize_external(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'ext.', 'l'external', '-external' to 'external' but keep 'sext' distinct"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize external variations (but avoid matching 'sext')
    s = s.str.replace(r'\bext.\s*', 'external ', regex=True)  # Handle ext. with optional space
    s = s.str.replace(r'\bl\'external\b', 'external', regex=True)
    s = s.str.replace(r'\b-external\b', 'external', regex=True)
    s = s.str.replace(r'^-external\b', 'external', regex=True)  # Handle at start of string
    s = s.str.replace(r'\bexternal([a-zA-Z])', r'external \1', regex=True)  # external+word → external word
    s = s.str.replace(r'([a-zA-Z])external\b', r'\1 external', regex=True)  # word+external → word external

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "External variations normalization"
    )

    return df, word_diff


## ----- Root Canal Treatment ----- ##

def normalize_rct(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'rct' to 'root canal treatment'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize RCT to root canal treatment
    s = s.str.replace(r'\brct\b', 'root canal treatment', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "RCT normalization"
    )

    return df, word_diff


## ----- Screening Types ----- ##

def normalize_periodontal_screening(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'ps' to 'perio screening', 'psr' to 'perio screening and recording', and 'pscore' to 'perio score'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize periodontal screening terms
    # Order matters: pscore and psr first to avoid ps matching parts of them
    s = s.str.replace(r'\bpscore\b', 'perio score', regex=True)
    s = s.str.replace(r'\bpsr\b', 'perio screening and recording', regex=True)
    s = s.str.replace(r'\bps\b', 'perio screening', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    # MISSING LINE: Assign the modified series back to the dataframe
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Perio screening normalization"
    )

    return df, word_diff


## ----- Normalize Endodontics ----- ##

def normalize_endo_to_endodontic(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'endo' to 'endodontic' and ensure 'endodontic' is properly separated from other words"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # First, normalize 'endo' to 'endodontic'
    s = s.str.replace(r'\bendo\b', 'endodontic', regex=True)
    s = s.str.replace(r'\bendodontic([a-zA-Z])', r'endodontic \1', regex=True)

    # Handle words stuck to the beginning of 'endodontic'
    s = s.str.replace(r'([a-zA-Z])endodontic\b', r'\1 endodontic', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Endo to endodontic normalization"
    )

    return df, word_diff


## ----- Normalize Limited ----- ##

def normalize_limited(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize to 'limited'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize ltd variations to limited
    s = s.str.replace(r'\bltd\.\b', 'limited', regex=True)  # ltd.
    s = s.str.replace(r'\bltd-\b', 'limited', regex=True)  # ltd-
    s = s.str.replace(r'\bltd\b', 'limited', regex=True)  # ltd
    s = s.str.replace(r'\blimite\b', 'limited', regex=True)

    s = s.str.replace(r'\blimited([a-zA-Z])', r'limited \1', regex=True)  # limitedmgg → limited mgg
    s = s.str.replace(r'([a-zA-Z])limited\b', r'\1 limited', regex=True)  # wordlimited → word limited

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Ltd to limited normalization"
    )

    return df, word_diff


## ----- Normalize Quadrant ----- ##

def normalize_quadrant(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'quad', 'quadran' to 'quadrant' and separate attached numbers like 'quad2' to 'quad 2'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    s = s.str.replace(r'(\d)([a-zA-Z])', r'\1 \2', regex=True)  # number+letter → number letter
    s = s.str.replace(r'([a-zA-Z])(\d)', r'\1 \2', regex=True)  # letter+number → letter number

    # First, handle attached numbers/letters to quad variations
    s = s.str.replace(r'\bquad(\d+)', r'quad \1', regex=True)  # quad2 → quad 2
    s = s.str.replace(r'\bquadran(\d+)', r'quadran \1', regex=True)  # quadran2 → quadran 2

    # Then normalize quad variations to quadrant
    s = s.str.replace(r'\bquadran\b', 'quadrant', regex=True)  # quadran → quadrant
    s = s.str.replace(r'\bquad\b', 'quadrant', regex=True)  # quad → quadrant
    s = s.str.replace(r'\bq(\d+)\b', r'quadrant \1', regex=True)
    s = s.str.replace(r'\bq\s+(\d+)\b', r'quadrant \1', regex=True)
    s = s.str.replace(r'\bqu\s+iv\b', 'quadrant 4', regex=True)   # qu iv → quadrant 4
    s = s.str.replace(r'\bqu\s+iii\b', 'quadrant 3', regex=True)  # qu iii → quadrant 3
    s = s.str.replace(r'\bqu\s+ii\b', 'quadrant 2', regex=True)   # qu ii → quadrant 2
    s = s.str.replace(r'\bqu\s+i\b', 'quadrant 1', regex=True)
    s = s.str.replace(r'\bquand\b', 'quadrant', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Quad to quadrant normalization"
    )

    return df, word_diff


## ----- Normalize Extraction ----- ##

def normalize_extraction(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'exo' to 'extraction'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize exo to extraction
    s = s.str.replace(r'\bexo\b', 'extraction', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Exo to extraction normalization"
    )

    return df, word_diff


## ----- Normalize Surgery ----- ##

def normalize_surgery(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'surg', 'surgical', 'surgeries' to 'surgery'"""

    df = df.copy()

    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize surgical variations to surgery
    s = s.str.replace(r'\bsurgeries\b', 'surgery', regex=True)  # surgeries → surgery
    s = s.str.replace(r'\bsurgical\b', 'surgery', regex=True)  # surgical → surgery
    s = s.str.replace(r'\bsugery\b', 'surgery', regex=True)  # sugery → surgery (misspelling)
    s = s.str.replace(r'\bsurg\b', 'surgery', regex=True)  # surg → surgery

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Surgical to surgery normalization"
    )

    return df, word_diff


## ----- Normalize Pit ----- ##

def normalize_pit(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'pitr', 'pitre' to 'pit' and ensure 'pit' is properly separated from other words"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # First, normalize pitr and pitre to pit
    s = s.str.replace(r'\bpitre\b', 'pit', regex=True)  # pitre → pit
    s = s.str.replace(r'\bpitr\b', 'pit', regex=True)  # pitr → pit
    s = s.str.replace(r'\bpite\b', 'pit', regex=True)  # pite → pit

    # Then ensure 'pit' is separated from other words
    # Handle words stuck to the end of 'pit' (like 'pitere-eval' → 'pit re-eval')
    s = s.str.replace(r'\bpit([a-zA-Z])', r'pit \1', regex=True)

    # Handle words stuck to the beginning of 'pit'
    s = s.str.replace(r'([a-zA-Z])pit\b', r'\1 pit', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Pit normalization"
    )

    return df, word_diff


## ----- Seperate Brackets From Words ----- ##

def separate_brackets_from_words(df: pd.DataFrame, text_col: str = "exam_type"):
    """Separate brackets from words: '(word' -> '( word' and 'word)' -> 'word )'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Separate opening brackets from words: (word -> ( word
    s = s.str.replace(r'\(([a-zA-Z])', r'( \1', regex=True)

    # Separate closing brackets from words: word) -> word )
    s = s.str.replace(r'([a-zA-Z])\)', r'\1 )', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Bracket separation normalization"
    )

    return df, word_diff


## ----- Post Dash Removal ----- ##

def normalize_post_dash_removal(df: pd.DataFrame, text_col: str = "exam_type"):
    """Remove dashes from post- words: 'post-surgery' -> 'post surgery', 'post-op' -> 'post op', etc."""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Remove dash after "post"
    # This handles: post-surgery, post-op, post- op, etc.
    s = s.str.replace(r'\bpost-\s*', 'post ', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Post dash removal normalization"
    )

    return df, word_diff


## ----- Normalize Examination ----- ##

def normalize_examination(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'examen', 'exament', 'exam' to 'examination'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize exam variations to examination
    # Order matters: longer words first to avoid partial matches
    s = s.str.replace(r'\bexament\b', 'examination', regex=True)  # exament → examination
    s = s.str.replace(r'\bexamen\b', 'examination', regex=True)  # examen → examination
    s = s.str.replace(r'\bexam\b', 'examination', regex=True)  # exam → examination
    s = s.str.replace(r'\beaxamen\b', 'examination', regex=True)  # eaxamen → examination
    s = s.str.replace(r'\beaxmen\b', 'examination', regex=True)   # eaxmen → examination
    s = s.str.replace(r'\bex\.\b', 'examination', regex=True)
    s = s.str.replace(r'\bex\b', 'examination', regex=True)
    s = s.str.replace(r'\besam\b', 'examination', regex=True)
    s = s.str.replace(r'\bexm\b', 'examination', regex=True)
    s = s.str.replace(r'\bexamination([a-zA-Z])', r'examination \1', regex=True)  # examination+word → examination word
    s = s.str.replace(r'([a-zA-Z])examination\b', r'\1 examination', regex=True)

    s = s.str.replace(r'\bexamination([a-zA-Z])', r'examination \1', regex=True)

    # Handle words stuck to the beginning of 'examination'
    s = s.str.replace(r'([a-zA-Z])examination\b', r'\1 examination', regex=True)


    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Exam to examination normalization"
    )

    return df, word_diff


## ----- Translate to English ----- ##

def translate_to_english(df: pd.DataFrame, text_col: str = "exam_type"):
    """Translate various French words to English equivalents"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # French to English translations
    s = s.str.replace(r'\bajout\b', 'add', regex=True)
    s = s.str.replace(r'\bpartielle\b', 'partial', regex=True)
    s = s.str.replace(r'\bpartielles\b', 'partial', regex=True)
    s = s.str.replace(r'\bpartille\b', 'partial', regex=True)
    s = s.str.replace(r'\bpartiel\b', 'partial', regex=True)
    s = s.str.replace(r'\bchangement\b', 'change', regex=True)
    s = s.str.replace(r'\bchangements\b', 'change', regex=True)
    s = s.str.replace(r'\bavant\b', 'before', regex=True)
    s = s.str.replace(r'\btherapie\b', 'therapy', regex=True)
    s = s.str.replace(r'\bsommaire\b', 'summary', regex=True)
    s = s.str.replace(r'\bsomm\.\b', 'summary', regex=True)
    s = s.str.replace(r'\bdent\b', 'tooth', regex=True)
    s = s.str.replace(r'\bhaut\b', 'high', regex=True)
    s = s.str.replace(r'\bspecifique\b', 'specific', regex=True)
    s = s.str.replace(r'\bcote\b', 'site', regex=True)
    s = s.str.replace(r'\bgause\b', 'left', regex=True)
    s = s.str.replace(r'\bgauce\b', 'left', regex=True)
    s = s.str.replace(r'\bpour\b', 'for', regex=True)
    s = s.str.replace(r'\bbas\b', 'bottom', regex=True)
    s = s.str.replace(r'\brefaite\b', 'redone', regex=True)
    s = s.str.replace(r'\bnouvelle\b', 'new', regex=True)
    s = s.str.replace(r'\bcollecte\b', 'collection', regex=True)
    s = s.str.replace(r'\bsodage\b', 'survey', regex=True)
    s = s.str.replace(r'\bsanfaco\b', 'surface', regex=True)
    s = s.str.replace(r'\bmolaire\b', 'molar', regex=True)
    s = s.str.replace(r'\bmobilites\b', 'mobility', regex=True)
    s = s.str.replace(r'\bmobilites\b', 'mobility', regex=True)
    s = s.str.replace(r'\bmobilites\b', 'mobility', regex=True)
    s = s.str.replace(r'\bfaits a l\'ext\b', '', regex=True)
    s = s.str.replace(r'\bfait ville\b', '', regex=True)
    s = s.str.replace(r'\bfaite\b', '', regex=True)
    s = s.str.replace(r'\bal et\b', 'and', regex=True)
    s = s.str.replace(r'\bseul\b', 'alone', regex=True)
    s = s.str.replace(r'\bsomm\.\b', 'summary', regex=True)

    # Remove specific words
    s = s.str.replace(r'\bdu\b', '', regex=True)
    s = s.str.replace(r'\bdet\b', '', regex=True)
    s = s.str.replace(r'\bba\b', '', regex=True)
    s = s.str.replace(r'\ben\b', '', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "French to English translation"
    )

    return df, word_diff


## ----- Comprehensive ----- ##

def normalize_comprehensive(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'cemproehensive' to 'comprehensive'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize comprehensive misspelling
    s = s.str.replace(r'\bcemproehensive\b', 'comprehensive', regex=True)
    s = s.str.replace(r'\bcomp\b', 'comprehensive', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Comprehensive spelling normalization"
    )

    return df, word_diff


## ----- Local ----- ##

def normalize_local(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'localisees', 'localise' to 'local'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize local variations
    s = s.str.replace(r'\blocalisees\b', 'local', regex=True)  # localisees → local
    s = s.str.replace(r'\blocalise\b', 'local', regex=True)  # localise → local
    s = s.str.replace(r'\bloc\b', 'local', regex=True)
    s = s.str.replace(r'\blocal\'d\b', 'local', regex=True)
    s = s.str.replace(r'\blocalized\'d\b', 'local', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Local normalization"
    )

    return df, word_diff


## ----- Complete ----- ##

def normalize_complete(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'complette' to 'complete'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize complete variation
    s = s.str.replace(r'\bcomplette\b', 'complete', regex=True)  # complette → complete
    s = s.str.replace(r'\bcomplet\b', 'complete', regex=True)


    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Complete normalization"
    )

    return df, word_diff


## ----- Normalize Plus Spacing ----- ##

def normalize_plus_spacing(df: pd.DataFrame, text_col: str = "exam_type"):
    """Ensure all '+' symbols have spacing before and after"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Add spaces around + symbols
    # First handle cases where + is attached to text on either side
    s = s.str.replace(r'(\w)\+(\w)', r'\1 + \2', regex=True)  # word+word → word + word
    s = s.str.replace(r'(\w)\+', r'\1 +', regex=True)  # word+ → word +
    s = s.str.replace(r'\+(\w)', r'+ \1', regex=True)  # +word → + word

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Plus spacing normalization"
    )

    return df, word_diff


## ----- Normalize Minus Spacing ----- ##

def normalize_dash_spacing(df: pd.DataFrame, text_col: str = "exam_type"):
    """Ensure all '-' symbols have spacing before and after"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Add spaces around - symbols
    # First handle cases where - is attached to text on either side
    s = s.str.replace(r'(\w)-(\w)', r'\1 - \2', regex=True)  # word-word → word - word
    s = s.str.replace(r'(\w)-', r'\1 -', regex=True)  # word- → word -
    s = s.str.replace(r'-(\w)', r'- \1', regex=True)  # -word → - word

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Dash spacing normalization"
    )

    return df, word_diff


## ----- Normalize Medical ----- ##

def normalize_medical(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'medico', 'medicaux.', 'medio', 'medi' to 'medical'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize medical variations
    s = s.str.replace(r'\bmedico\b', 'medical', regex=True)  # medico → medical
    s = s.str.replace(r'\bmedicaux\.\b', 'medical', regex=True)  # medicaux. → medical
    s = s.str.replace(r'\bmedio\b', 'medical', regex=True)  # medio → medical
    s = s.str.replace(r'\bmedi\b', 'medical', regex=True)  # medi → medical
    s = s.str.replace(r'\bmedicaux\b', 'medical', regex=True)


    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Medical variations normalization"
    )

    return df, word_diff


## ----- Normalize Period Spacing ----- #

def normalize_period_spacing(df: pd.DataFrame, text_col: str = "exam_type"):
    """Ensure all '.' symbols have spacing before and after"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Add spaces around . symbols
    # First handle cases where . is attached to text on either side
    s = s.str.replace(r'(\w)\.(\w)', r'\1 . \2', regex=True)  # word.word → word . word
    s = s.str.replace(r'(\w)\.', r'\1 .', regex=True)  # word. → word .
    s = s.str.replace(r'\.(\w)', r'. \1', regex=True)  # .word → . word

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Period spacing normalization"
    )

    return df, word_diff


## ----- Normalize Correction ----- ##

def normalize_correction(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'corrected' to 'correction'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize corrected to correction
    s = s.str.replace(r'\bcorrected\b', 'correction', regex=True)
    s = s.str.replace(r'\bcorrectio\b', 'correction', regex=True)


    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "correction normalization"
    )

    return df, word_diff


## ----- Normalize Sextant ----- ##

def normalize_sextant(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'sext', 'sex', 'sextants' to 'sextant'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize sextant variations
    # Handle plural first to avoid partial matches
    s = s.str.replace(r'\bsextants\b', 'sextant', regex=True)  # sextants → sextant
    s = s.str.replace(r'\bsext\b', 'sextant', regex=True)  # sext → sextant
    s = s.str.replace(r'\bsex\b', 'sextant', regex=True)  # sex → sextant
    s = s.str.replace(r'\bs(\d+)\b', r'sextant \1', regex=True)      # s1 → sextant 1
    s = s.str.replace(r'\bs\s+(\d+)\b', r'sextant \1', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Sextant normalization"
    )

    return df, word_diff


## ----- Normalize Ortho ----- ##

def normalize_ortho(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'orthi' to 'ortho'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize orthi to ortho
    s = s.str.replace(r'\borthi\b', 'ortho', regex=True)
    s = s.str.replace(r'\borth\b', 'ortho', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "ortho normalization"
    )

    return df, word_diff


## ----- Normalize Odontogram ----- ##

def normalize_odontogram(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'odonto' to 'odontogram' and 'odontogramme' to 'odontogram'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize odontogram variations
    # Handle longer word first to avoid partial matches
    s = s.str.replace(r'\bodontogramme\b', 'odontogram', regex=True)  # odontogramme → odontogram
    s = s.str.replace(r'\bodonto\b', 'odontogram', regex=True)  # odonto → odontogram

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Odontogram normalization"
    )

    return df, word_diff


## ----- Normalize Assessment ----- ##

def normalize_assessment(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'acessment', 'assess' to 'assessment'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize assessment variations
    s = s.str.replace(r'\bacessment\b', 'assessment', regex=True)  # acessment → assessment (misspelling)
    s = s.str.replace(r'\bassess\b', 'assessment', regex=True)  # assess → assessment
    s = s.str.replace(r'\bassesment\b', 'assessment', regex=True)  # assesment → assessment
    s = s.str.replace(r'\bassessmment\b', 'assessment', regex=True)  # assessmment → assessment
    s = s.str.replace(r'\bassesment\b', 'assessment', regex=True)
    s = s.str.replace(r'\bass\b', 'assessment', regex=True)
    s = s.str.replace(r'\basessment\b', 'assessment', regex=True)
    s = s.str.replace(r'\bassessmen\b', 'assessment', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Assessment normalization"
    )

    return df, word_diff


## ----- Normalize Legal ----- ##

def normalize_legal(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'legale' to 'legal'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize legale to legal
    s = s.str.replace(r'\blegale\b', 'legal', regex=True)
    s = s.str.replace(r'\blegual\b', 'legal', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "legal normalization"
    )

    return df, word_diff


## ----- Normalize Probing ----- ##

def normalize_probing(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'probe' to 'probing'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize probe to probing
    s = s.str.replace(r'\bprobe\b', 'probing', regex=True)
    s = s.str.replace(r'\bprobings\b', 'probing', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Probing normalization"
    )

    return df, word_diff


## ----- Initial ----- ##

def normalize_initial(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'initiale', 'initialy', 'initie' to 'initial'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize initial variations
    s = s.str.replace(r'\binitiale\b', 'initial', regex=True)
    s = s.str.replace(r'\binitialy\b', 'initial', regex=True)
    s = s.str.replace(r'\binitie\b', 'initial', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Initial normalization"
    )

    return df, word_diff


## ----- Gingival ----- ##

def normalize_gingival(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize 'gingivales', 'ging' to 'gingival'"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Normalize gingival variations
    s = s.str.replace(r'\bgingivales\b', 'gingival', regex=True)  # gingivales → gingival
    s = s.str.replace(r'\bging\b', 'gingival', regex=True)  # ging → gingival

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Gingival normalization"
    )

    return df, word_diff


## ----- Miscellaneous ----- ##

def normalize_outsourced_prior_phase_side(df: pd.DataFrame, text_col: str = "exam_type"):
    """Normalize outsource/os to outsourced, prio to prior, ph/phae to phase, sd to side"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Outsource variations
    s = s.str.replace(r'\boutsource\b', 'outsourced', regex=True)
    s = s.str.replace(r'\bos\b', 'outsourced', regex=True)

    # Prio to prior
    s = s.str.replace(r'\bprio\b', 'prior', regex=True)

    # Phase variations
    s = s.str.replace(r'\bphae\b', 'phase', regex=True)
    s = s.str.replace(r'\bph\b', 'phase', regex=True)

    # Sd to side
    s = s.str.replace(r'\bsd\b', 'side', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Outsourced prior phase side normalization"
    )

    return df, word_diff


## ----- Final Modifications ----- ##

def final_modifications(df: pd.DataFrame, text_col: str = "exam_type"):
    """Apply final modifications to normalize remaining variations"""

    df = df.copy()
    s_original = df[text_col].fillna("").astype(str)
    s = s_original.copy()

    # Reassess variations to re-assessment
    s = s.str.replace(r'\breassessment\b', 're-assessment', regex=True)
    s = s.str.replace(r'\breassess\b', 're-assessment', regex=True)

    # Re-assessment spacing
    s = s.str.replace(r'\bre-assessment\b', 're - assessment', regex=True)

    # Standardize re-eval variations to "re - eval"
    s = s.str.replace(r'\bre\s*-\s*eval\'\b', 're - eval', regex=True)  # "re - eval'" → "re - eval"
    s = s.str.replace(r'\bre\s*-\s*evaul\b', 're - eval', regex=True)  # "re - evaul" → "re - eval"
    s = s.str.replace(r'\bre-eval\b', 're - eval', regex=True)

    # Evaluation variations to eval
    s = s.str.replace(r'\beval utation\b', 'eval', regex=True)
    s = s.str.replace(r'\beval ution\b', 'eval', regex=True)

    s = s.str.replace(r'^=', '', regex=True)

    # Evel to eval
    s = s.str.replace(r'\bevel\b', 'eval', regex=True)

    # Apres to after
    s = s.str.replace(r'\bapres\b', 'after', regex=True)

    # Re veal to re-eval
    s = s.str.replace(r'\bre veal\b', 're-eval', regex=True)

    # Clean up extra spaces
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    df[text_col] = s

    # Record changes
    transformations, total_changes, unique_changes, orig_words, final_words, word_diff = record_string_changes(
        s_original, s, "Final modifications"
    )

    return df, word_diff