import re
import pandas as pd

# More precise date regex that respects word boundaries better
_COMBINED_DATE_RE = re.compile(
    r"(?<!\w)"  # Not preceded by a word character
    r"("
    # Standard formats
    r"\d{4}-\d{1,2}-\d{1,2}"  # YYYY-MM-DD
    r"|\d{1,2}[\/\-\.,]\d{1,2}[\/\-\.,](?:\d{4}|\d{2})"  # MM/DD/YYYY, MM/DD/YY

    # Month Day Year formats (with various separators)
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}\s+\d{2,4}"  # 22 Jul 2011, 27 Oct 16, 19 AUg 2016
    r"|\d{1,2}(?:st|nd|rd|th)?\s*[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}\s+\d{2,4}"  # Handle missing space
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?\s+\d{2,4}"  # Jul 22 2011, June 29 16
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?[\/\-]\d{2,4}"  # Apr 25/16, June 29/16

    # Day-Month-Year with dashes (but not part of compound words)
    r"|\d{1,2}-[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}-\d{2,4}"  # 21-Aug-2018, 24-Oct-2013

    # Month Year formats
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}\s+\d{4}"  # July 2011
    r"|\d{4}\s+[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}"  # 2011 July

    # Standalone month-day without year
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?"  # July 22
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}"  # 22 July
    r")"
    r"(?!\w)",  # Not followed by a word character
    flags=re.IGNORECASE
)


# 1) Build a strict “month” pattern (only real English months/abbreviations):
MONTH = r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|' \
        r'jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|' \
        r'oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'


# French → English month normalization
_FRENCH_MONTHS = {
    r"\bjanvier\b": "Jan",
    r"\bfévrier\b": "Feb", r"\bfevrier\b": "Feb",
    r"\bmars\b": "Mar",
    r"\bavril\b": "Apr",
    r"\bmai\b": "May",
    r"\bjuin\b": "Jun",
    r"\bjuillet\b": "Jul",
    r"\baoût\b": "Aug", r"\baout\b": "Aug",
    r"\bseptembre\b": "Sep",
    r"\boctobre\b": "Oct",
    r"\bnovembre\b": "Nov",
    r"\bdécembre\b": "Dec", r"\bdecembre\b": "Dec",
    r"\bjanv\.?\b": "Jan",
    r"\bfévr?\.?\b": "Feb", r"\bfevr?\.?\b": "Feb",
    r"\bavr?\.?\b": "Apr",
    r"\bjuill?\.?\b": "Jul",
    r"\bsept?\.?\b": "Sep",
    r"\bdéc?\.?\b": "Dec", r"\bdec?\.?\b": "Dec",
}

# 1) compile everything once at module top
_DATE_NUMERIC_RE  = r"\b\d{1,2}[\/\-.]\d{1,2}(?:[\/\-.]\d{2,4})\b"
_DATE_TEXT_RE     = r"\b\d{1,2}[ \-/,\.]+[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[ \-/,\.]+\d{2,4})\b"
_DATE_EXTRACT_RE  = re.compile(f"({_DATE_NUMERIC_RE})|({_DATE_TEXT_RE})", flags=re.IGNORECASE)

# build one giant month‐replacement regex
_FRENCH_MONTHS_COMPILED = { k: v for k, v in _FRENCH_MONTHS.items() }


# reuse your French→English month map
_FRENCH_MONTHS = {
    r"\bjanvier\b": "Jan", r"\bfévrier\b": "Feb", r"\bfevrier\b": "Feb",
    r"\bmars\b":    "Mar", r"\bavril\b":   "Apr", r"\bmai\b":     "May",
    r"\bjuin\b":    "Jun", r"\bjuillet\b": "Jul", r"\baoût\b":    "Aug",
    r"\baout\b":    "Aug", r"\bseptembre\b":"Sep", r"\boctobre\b":"Oct",
    r"\bnovembre\b":"Nov", r"\bdécembre\b":"Dec", r"\bdecembre\b":"Dec",
    r"\bjanv\.?\b": "Jan", r"\bfévr?\.?\b": "Feb", r"\bfevr?\.?\b": "Feb",
    r"\bavr?\.?\b": "Apr", r"\bjuill?\.?\b":"Jul", r"\bsept?\.?\b":"Sep",
    r"\bdéc?\.?\b": "Dec", r"\bdec?\.?\b":  "Dec",
}

# patterns from extract_dates_in_string_6
_PATTERNS_6 = [
    r"\b[A-Za-zÀ-ÖØ-öø-ÿ]+ *\d{1,2}/\d{2,4}\b",    # MonthNameDay/YY
    r"\b\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b",      # DD/MM/YY or DD-MM-YYYY
    r"\b\d{1,2} +[A-Za-zÀ-ÖØ-öø-ÿ]+ +\d{2,4}\b",   # Day MonthName YY
    r"\b(?:[A-Za-zÀ-ÖØ-öø-ÿ]+|\d{1,2})/\d{2,4}\b",  # MonthName/YY or MM/YY
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|may|june|july|august|september|october|november|december)-?\d{2}\b"  # Only actual month names
]
_COMBINED_6 = re.compile("(" + "|".join(_PATTERNS_6) + ")", flags=re.IGNORECASE)


_PATTERNS_7 = [
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",            # DD/MM/YY(YY)
    r"\b[A-Za-zÀ-ÖØ-öø-ÿ]+/\d{2,4}\b",          # Month/YY(YY)
    r"\b[A-Za-zÀ-ÖØ-öø-ÿ]+ +\d{2,4}\b",         # Month YY(YY)
    r"\b\d{1,2}-[A-Za-zÀ-ÖØ-öø-ÿ]+-\d{4}\b",    # DD-Mon-YYYY
]
_COMBINED_7 = re.compile("(" + "|".join(_PATTERNS_7) + ")", flags=re.IGNORECASE)



ENGLISH_MONTHS = [
    r"jan(?:uary)?", r"feb(?:ruary)?", r"mar(?:ch)?", r"apr(?:il)?",
    r"may", r"jun(?:e)?", r"jul(?:y)?", r"aug(?:ust)?",
    r"sep(?:t(?:ember)?)?", r"oct(?:ober)?", r"nov(?:ember)?", r"dec(?:ember)?"
]

FRENCH_MONTHS = [
    r"janvier", r"février", r"fevrier", r"mars", r"avril", r"mai",
    r"juin", r"juillet", r"août", r"aout", r"septembre", r"octobre",
    r"novembre", r"décembre", r"decembre",
    r"janv\.?", r"févr?\.?", r"fevr?\.?", r"avr?\.?", r"juill?\.?",
    r"sept?\.?", r"déc?\.?", r"dec?\.?"
]

_ALL_MONTHS = ENGLISH_MONTHS + FRENCH_MONTHS

# matches “Jan”, “February”, “février”, etc.
MONTH_NAME_RE = re.compile(
    r"\b(?:" + "|".join(_ALL_MONTHS) + r")\b",
    flags=re.IGNORECASE
)
# also matches “Feb9”, “Oct7”, etc.
MONTH_NAME_DIGIT_RE = re.compile(
    r"\b(?:" + "|".join(_ALL_MONTHS) + r")\d{1,2}\b",
    flags=re.IGNORECASE
)

# ——————————————————————————————————————————————————
# 2) The remover + stats printer
# ——————————————————————————————————————————————————
ENGLISH_MONTHS = [
    r"jan(?:uary)?", r"feb(?:ruary)?", r"mar(?:ch)?", r"apr(?:il)?",
    r"may", r"jun(?:e)?", r"jul(?:y)?", r"aug(?:ust)?",
    r"sep(?:t(?:ember)?)?", r"oct(?:ober)?", r"nov(?:ember)?", r"dec(?:ember)?"
]

FRENCH_MONTHS = [
    r"janvier", r"février", r"fevrier", r"mars", r"avril", r"mai",
    r"juin", r"juillet", r"août", r"aout", r"septembre", r"octobre",
    r"novembre", r"décembre", r"decembre",
    r"janv\.?", r"févr?\.?", r"fevr?\.?", r"avr?\.?", r"juill?\.?",
    r"sept?\.?", r"déc?\.?", r"dec?\.?"
]

_ALL_MONTHS = ENGLISH_MONTHS + FRENCH_MONTHS

# matches “Jan”, “February”, “février”, etc.
MONTH_NAME_RE = re.compile(
    r"\b(?:" + "|".join(_ALL_MONTHS) + r")\b",
    flags=re.IGNORECASE
)
# matches “Feb9”, “Oct7”, etc.
MONTH_NAME_DIGIT_RE = re.compile(
    r"\b(?:" + "|".join(_ALL_MONTHS) + r")\d{1,2}\b",
    flags=re.IGNORECASE
)


def remove_full_dates_from_exam_types_v1(df, text_col):
    """ Removes date-like substrings from exam_type column. """

    def remove_dates(text):
        if pd.isna(text):
            return text

        text = str(text).strip()

        # List of date patterns to remove (most specific first)
        date_patterns = [
            # Day Month Year patterns
            r'\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}\b',  # 19 AUg 2016, 27 Oct 16, 22 Jul 2011
            r'\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2}\b',  # 27 Oct 16

            # Day-Month-Year with dashes
            r'\b\d{1,2}-[A-Za-z]{3,9}-\d{4}\b',  # 21-Aug-2018, 24-Oct-2013
            r'\b\d{1,2}-[A-Za-z]{3,9}-\d{2}\b',  # 21-Aug-18

            # Month Day Year patterns
            r'\b[A-Za-z]{3,9}\s+\d{1,2}\s+\d{4}\b',  # June 29 2016
            r'\b[A-Za-z]{3,9}\s+\d{1,2}\s+\d{2}\b',  # June 29 16
            r'\b[A-Za-z]{3,9}\s+\d{1,2}/\d{2,4}\b',  # Apr 25/16, June 29/16

            # YYYY-MM-DD formats
            r'\b\d{4}-\d{1,2}-\d{1,2}\b',  # 2016-08-21

            # MM/DD/YYYY formats
            r'\b\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}\b',  # 08/21/2016, 8-21-16

            # Month Year
            r'\b[A-Za-z]{3,9}\s+\d{4}\b',  # August 2016

            # Standalone patterns that might be left
            r'\b\d{4}\b',  # Standalone years
        ]

        for pattern in date_patterns:
            text = re.sub(pattern, ' ', text, flags=re.IGNORECASE)

        # Clean up the result
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    df = df.copy()

    original_words = (
        df[text_col]
        .astype(str)
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
    )
    original_unique = len(original_words)

    df[text_col] = df[text_col].apply(remove_dates)

    df[text_col] = (
        df[text_col]
        .astype(str)
        .str.replace(
            r"(?<=\d)(?:st|nd|rd|th)\b",
            "",
            flags=re.IGNORECASE,
            regex=True
        )
    )

    df[text_col] = df[text_col].str.replace(r'\s+', ' ', regex=True).str.strip()

    remaining_words = (
        df[text_col]
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
    )

    remaining_unique = len(remaining_words)
    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_dates_and_normalize(df, text_col: str = "exam_type"):
    """
    1) Counts original unique words in `exam_type`.
    2) Normalizes French month names → English abbr.
    3) Removes all DMY or text‐date substrings.
    4) Counts remaining unique words.
    5) Prints stats and returns cleaned DataFrame.
    """

    df = df.copy()

    original_unique = (
        df[text_col]
        .fillna("")
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    # --- 1) French → English month normalization ---
    df[text_col] = df[text_col].fillna("").astype(str)
    for fr_pattern, en_abbr in _FRENCH_MONTHS.items():
        df[text_col] = df[text_col].str.replace(
            fr_pattern,
            en_abbr,
            flags=re.IGNORECASE,
            regex=True
        )

    # --- 2) regex for DMY / text‐date ---
    num_re = r"\b\d{1,2}[\/\-\., ]\d{1,2}[\/\-\., ]\d{2,4}\b"
    txt_re = r"\b\d{1,2}(?:[ \-/,\.]*)[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[ \-/,\.]*\d{2,4})\b"
    combined = f"({num_re}|{txt_re})"
    pattern = re.compile(combined, flags=re.IGNORECASE)

    # --- 3) remove all date substrings ---
    df[text_col] = (
        df[text_col]
        .str.replace(pattern, "", regex=True)
        .str.strip()
    )

    # --- 4) remaining unique words ---
    remaining_unique = (
        df[text_col]
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )
    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_dates_and_stats(df, text_col: str = "exam_type"):
    """
    1) Count original unique words in `text_col`.
    2) Normalize French month names → English abbr.
    3) Remove all date‐like substrings—but ONLY if the “month” is one of the 12 real English names/abbreviations.
    4) Count remaining unique words.
    5) Print stats and return cleaned DataFrame.
    """

    df = df.copy()
    s = df[text_col]

    # --- 0) original unique words ---
    original_unique = (
        s.str.lower()
         .str.findall(r"\b\w+\b")
         .explode()
         .dropna()
         .unique()
         .shape[0]
    )

    # --- 1) French → English month normalization (unchanged) ---
    for fr_pat, en_abbr in _FRENCH_MONTHS.items():
        s = s.str.replace(fr_pat, en_abbr, flags=re.IGNORECASE, regex=True)

    # --- 2) Combined‐date regex, but now restrict “month” to real month names only ---
    date_pat = rf"""(
        \b\d{{4}}[\/\-\.,]\d{{1,2}}[\/\-\.,]\d{{1,2}}\b        |  # ISO (YYYY-MM-DD, YYYY/MM/DD, etc.)
        \b\d{{1,2}}[\/\-\.,]\d{{1,2}}[\/\-\.,]\d{{2,4}}\b      |  # D/M/Y numeric (e.g. 3/2/2020)
        \b\d{{1,2}}(?:[ \-/,\.]*){MONTH}(?:[ \-/,\.]*\d{{2,4}})?   |  # 3 Feb 2020  OR  3 Feb
        \b{MONTH}(?:[ \-/,\.]+)\d{{1,2}}(?:[ \-/,\.]+\d{{2,4}})?     |  # Feb 3 2020  OR  Feb 3
        \b{MONTH}[ \-/,\.]\d{{4}}\b                               |  # Feb-2020
        \b\d{{4}}[ \-/,\.]?{MONTH}\b                                # 2020 Feb
    )"""
    pattern = re.compile(date_pat, flags=re.IGNORECASE | re.VERBOSE)

    # --- 3) Remove all matched date substrings ---
    cleaned = (
        s.str.replace(pattern, "", regex=True)
         .str.replace(r"\s{2,}", " ", regex=True)
         .str.strip()
    )
    df[text_col] = cleaned

    # --- 4) Remaining unique words ---
    remaining_unique = (
        cleaned.str.lower()
               .str.findall(r"\b\w+\b")
               .explode()
               .dropna()
               .unique()
               .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_dates_and_stats_2(df, text_col: str = "exam_type"):
    """
    1) Counts original unique words in `exam_type`.
    2) Uses improved date regexes that avoid matching non-date words like "Year".
    3) Removes all matched date substrings from the original text.
    4) Counts remaining unique words.
    5) Prints the stats and returns the cleaned DataFrame.
    """

    df = df.copy()
    s_orig = df[text_col]

    # --- 0) Count original unique words ---
    original_unique = (
        s_orig
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    # --- 1) Build more specific date patterns ---
    ISO_RE = r"\b\d{4}[\/\-\.,]\d{1,2}[\/\-\.,]\d{1,2}\b"
    DMY_NUMERIC_RE = r"\b\d{1,2}[\/\-\.,]\d{1,2}[\/\-\.,]\d{2,4}\b"
    DMY_TEXT_RE = r"\b\d{1,2}(?:[ \-/,\.]*)[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}(?:[ \-/,\.]*\d{2,4})\b"  # Limit month name length
    MDY_TEXT_RE = r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{3,9}(?:[ \-/,\.]+)\d{1,2}(?:[ \-/,\.]+\d{2,4})\b"  # Limit month name length

    # Make these more specific to actual month names or require 4-digit years
    MON_YEAR_RE = r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|may|june|july|august|september|october|november|december)[ \-/,\.]\d{4}\b"
    YEAR_MON_RE = r"\b\d{4}[ \-/,\.](?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|may|june|july|august|september|october|november|december)\b"

    combined_pat = (
        f"({ISO_RE}|{DMY_NUMERIC_RE}|{DMY_TEXT_RE}|"
        f"{MDY_TEXT_RE}|{MON_YEAR_RE}|{YEAR_MON_RE})"
    )
    pattern = re.compile(combined_pat, flags=re.IGNORECASE)

    # --- 2) Remove every matched date‐substring from the original text ---
    df[text_col] = (
        s_orig
        .str.replace(pattern, "", regex=True)
        .str.strip()
    )

    # --- 3) Count remaining unique words ---
    remaining_unique = (
        df[text_col]
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_dates_and_stats_3(df, text_col: str = "exam_type"):
    """
    1) Count original unique words in `text_col`.
    2) Pre-clean (strip * : ; drop “yr/year”).
    3) Normalize French month names → English abbr.
    4) Remove all date-like substrings using _DATE_EXTRACT_RE.
    5) Count remaining unique words.
    6) Print stats and return cleaned DataFrame.
    """

    df = df.copy()
    s_orig = df[text_col]

    # 0) original unique words
    original_unique = (
        s_orig
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    # 1) pre-clean
    s = (
        s_orig
        .str.replace(r"[\*:]", " ", regex=True)
        .str.strip()
    )

    # 2) French → English month normalization
    s = s.replace(_FRENCH_MONTHS_COMPILED, regex=True)

    # 3) remove date substrings
    cleaned = (
        s
        .str.replace(_DATE_EXTRACT_RE, "", regex=True)
        .str.replace(r"\s{2,}", " ", regex=True)
        .str.strip()
    )
    df[text_col] = cleaned

    # 4) remaining unique words
    remaining_unique = (
        cleaned
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_dates_and_stats_4(df, text_col: str = "exam_type"):
    """
    1) Count original unique words in `text_col`.
    2) Pre-clean (strip ordinals and backticks).
    3) Remove any substring matching the extract_dates_in_string_6 patterns.
    4) Count remaining unique words.
    5) Print stats and return cleaned DataFrame.
    """

    df = df.copy()
    s_orig = df[text_col]

    # 0) original unique words
    original_unique = (
        s_orig
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    # 1) pre-clean: strip ordinals (“st”, “nd”, etc.) and backticks
    s_clean = (
        s_orig
        .str.replace(r"(\d{1,2})(?:st|nd|rd|th)\b", r"\1", flags=re.IGNORECASE, regex=True)
        .str.replace("`", "", regex=False)
        .str.strip()
    )

    # 2) remove all matched date-substrings
    cleaned = (
        s_clean
        .str.replace(_COMBINED_6, "", regex=True)
        .str.replace(r"\s{2,}", " ", regex=True)  # collapse multiple spaces
        .str.strip()
    )
    df[text_col] = cleaned

    # 3) remaining unique words
    remaining_unique = (
        cleaned
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_dates_and_stats_5(df, text_col: str = "exam_type"):
    """
    1) Count original unique words in `text_col`.
    2) Pre-clean ordinals/backticks/spaces.
    3) Normalize French month names → English abbr.
    4) Remove all substrings matching DD/MM/YY, Month/YY, Month YY, or DD-Mon-YYYY.
    5) Count remaining unique words.
    6) Print stats and return cleaned DataFrame.
    """

    df = df.copy()
    s_orig = df[text_col]

    # 1) original unique words
    original_unique = (
        s_orig
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    # 2) pre-clean
    s = (
        s_orig
        .str.replace(r"(\d{1,2})(?:st|nd|rd|th)\b", r"\1", flags=re.IGNORECASE, regex=True)
        .str.replace("`", "", regex=False)
        .str.strip()
    )

    # 3) French→English month normalization
    for fr_pat, en_abbr in _FRENCH_MONTHS.items():
        s = s.str.replace(fr_pat, en_abbr, flags=re.IGNORECASE, regex=True)

    # 4) remove all matched date substrings
    cleaned = (
        s
        .str.replace(_COMBINED_7, "", regex=True)
        .str.replace(r"\s{2,}", " ", regex=True)  # collapse multiple spaces
        .str.strip()
    )
    df[text_col] = cleaned

    # 5) remaining unique words
    remaining_unique = (
        cleaned
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_years_and_stats(df, text_col: str = "exam_type"):
    """
    1) Count original unique words in `text_col`.
    2) Remove any standalone 4-digit year (19xx or 20xx).
    3) Count remaining unique words.
    4) Print stats and return cleaned DataFrame.
    """

    df = df.copy()
    s_orig = df[text_col].fillna("").astype(str)

    # --- 0) original unique words ---
    original_unique = (
        s_orig
          .str.lower()
          .str.findall(r"\b\w+\b")
          .explode()
          .dropna()
          .unique()
          .shape[0]
    )

    # --- 1) remove standalone year substrings ---
    year_pattern = r"(?<!\d)((?:19|20)\d{2})(?!\d)"
    cleaned = (
        s_orig
          .str.replace(year_pattern, "", regex=True)
          .str.replace(r"\s{2,}", " ", regex=True)  # collapse double spaces
          .str.strip()
    )
    df[text_col] = cleaned

    # --- 2) remaining unique words ---
    remaining_unique = (
        cleaned
          .str.lower()
          .str.findall(r"\b\w+\b")
          .explode()
          .dropna()
          .unique()
          .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff


def remove_months_and_numbers_and_stats(df, text_col: str = "exam_type"):
    """
    1) Count original unique words.
    2) Remove any standalone month‐names (Eng/Fr) and month+digits.
    3) Only in those rows, also strip leftover standalone 1–2 digit tokens.
    4) Collapse extra spaces.
    5) Recount unique words, print stats, and return cleaned DataFrame.
    """

    df = df.copy()
    s_orig = df[text_col]

    # 1) original unique words
    original_unique = (
        s_orig
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    # 2) first strip month‐names & month+digit token and remember which rows actually lost a month
    s_no_month = (
        s_orig
        .str.replace(MONTH_NAME_DIGIT_RE, "", regex=True)
        .str.replace(MONTH_NAME_RE,       "", regex=True)
    )
    month_removed = s_no_month.ne(s_orig)  # True where something changed

    # 3) then *only* for those rows, strip standalone 1–2 digit tokens
    def strip_digits_if_month_removed(orig, no_month, flag):
        if not flag:
            return no_month
        # remove any remaining 1–2 digit token
        return re.sub(r"\b\d{1,2}\b", "", no_month)

    s_final = [
        strip_digits_if_month_removed(o, nm, rm)
        for o, nm, rm in zip(s_orig, s_no_month, month_removed)
    ]
    s_final = pd.Series(s_final, index=df.index)

    # 4) collapse spaces
    cleaned = (
        s_final
        .str.replace(r"\s{2,}", " ", regex=True)
        .str.strip()
    )
    df[text_col] = cleaned

    # 5) remaining unique words
    remaining_unique = (
        cleaned
        .str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .unique()
        .shape[0]
    )

    word_diff = remaining_unique - original_unique

    return df, word_diff

def remove_long_codes(df: pd.DataFrame, text_col: str = "exam_type"):
    df = df.copy()
    s_orig = df[text_col].fillna("").astype(str)
    s = s_orig.copy()

    original_unique = (
        s_orig.str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .nunique()
    )

    s = s.str.replace(r'^\s*\d{5,}\b\W*', '', regex=True)
    s = s.str.replace(r'\b\d{5,}\b', '', regex=True)
    s = s.str.replace(r'\s{2,}', ' ', regex=True).str.strip()

    remaining_unique = (
        s.str.lower()
        .str.findall(r"\b\w+\b")
        .explode()
        .dropna()
        .nunique()
    )

    word_diff = remaining_unique - original_unique

    df[text_col] = s

    return df, word_diff