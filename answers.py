"""The 22 analysis questions, answered from whatever dataset is loaded.

No column name appears anywhere in this file. Every column a question needs is
found at run time from two things only:

  1. its type (text, number, date, multi-select, identifier), and
  2. the values inside it (country names, age bands, pay amounts, ...).

The value vocabularies below are data about the world (a list of country names,
a list of programming languages). They are not column names, and they are never
matched against a column's name except in the two cases where the values alone
cannot tell two columns apart; those cases are marked NAME HINT and the run
prints when one was used.

Typical use:

    import answers
    report = answers.answer_all("prof-dataset.xlsx")   # list of Answer
    print(answers.render(report))
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# --- Value vocabularies ----------------------------------------------------
# Written as "|"-separated strings so they stay readable and cheap to edit.

COUNTRIES = """
afghanistan|albania|algeria|andorra|angola|argentina|armenia|australia|austria|azerbaijan|
bahamas|bahrain|bangladesh|barbados|belarus|belgium|belize|benin|bhutan|bolivia|
bosnia and herzegovina|botswana|brazil|brunei|bulgaria|burkina faso|burundi|cambodia|cameroon|
canada|cape verde|central african republic|chad|chile|china|colombia|comoros|congo|costa rica|
croatia|cuba|cyprus|czech republic|czechia|denmark|djibouti|dominica|dominican republic|ecuador|
egypt|el salvador|equatorial guinea|eritrea|estonia|eswatini|ethiopia|fiji|finland|france|gabon|
gambia|georgia|germany|ghana|greece|grenada|guatemala|guinea|guyana|haiti|honduras|hungary|
iceland|india|indonesia|iran|iraq|ireland|israel|italy|ivory coast|cote d'ivoire|jamaica|japan|
jordan|kazakhstan|kenya|kiribati|kosovo|kuwait|kyrgyzstan|laos|latvia|lebanon|lesotho|liberia|
libya|liechtenstein|lithuania|luxembourg|madagascar|malawi|malaysia|maldives|mali|malta|
mauritania|mauritius|mexico|moldova|monaco|mongolia|montenegro|morocco|mozambique|myanmar|
namibia|nepal|netherlands|new zealand|nicaragua|niger|nigeria|north macedonia|norway|oman|
pakistan|palestine|panama|papua new guinea|paraguay|peru|philippines|poland|portugal|qatar|
romania|russia|russian federation|rwanda|saudi arabia|senegal|serbia|seychelles|sierra leone|
singapore|slovakia|slovenia|solomon islands|somalia|south africa|south korea|south sudan|spain|
sri lanka|sudan|suriname|sweden|switzerland|syria|taiwan|tajikistan|tanzania|thailand|timor-leste|
togo|tonga|trinidad and tobago|tunisia|turkey|turkiye|turkmenistan|uganda|ukraine|
united arab emirates|united kingdom|united kingdom of great britain and northern ireland|
united states|united states of america|uruguay|uzbekistan|vanuatu|venezuela|vietnam|yemen|
zambia|zimbabwe|usa|u.s.a.|u.s.|us|uk|great britain|england|scotland|wales|northern ireland|
hong kong|macau|puerto rico|greenland|bermuda|gibraltar|isle of man|jersey|guernsey
"""

LANGUAGES = """
javascript|python|html/css|sql|bash/shell|bash/shell (all shells)|typescript|java|c#|powershell|
c++|c|php|rust|go|kotlin|lua|assembly|ruby|swift|r|dart|gdscript|nix|perl|visual basic (.net)|
vba|groovy|matlab|elixir|zig|objective-c|micropython|haskell|lisp|scala|delphi|fortran|erlang|
julia|clojure|ada|ocaml|f#|gleam|prolog|mojo|cobol|sas|solidity|crystal|nim|racket|scheme|
smalltalk|tcl|apex|labview|scratch|v|webassembly|cuda|elixir|prolog
"""

DATABASES = """
postgresql|postgres|sqlite|mysql|redis|microsoft sql server|sql server|mariadb|mongodb|elasticsearch|
oracle|dynamodb|dynamo db|supabase|bigquery|duckdb|valkey|h2|cloud firestore|cosmos db|databricks sql|
firebase realtime database|snowflake|microsoft access|clickhouse|clickhouse cloud|influxdb|neo4j|
ibm db2|db2|cassandra|amazon redshift|redshift|pocketbase|cockroachdb|datomic|firebase|teradata|
vertica|sap hana|singlestore|timescale|sqlite3|microsoft sql server express
"""

FRAMEWORKS = """
node.js|nodejs|react|next.js|jquery|asp.net core|asp.net|fastapi|vue.js|vue|express|express.js|
angular|angularjs|wordpress|spring boot|flask|django|laravel|svelte|sveltekit|blazor|astro|nestjs|
ruby on rails|rails|htmx|nuxt.js|symfony|fastify|deno|axum|phoenix|hono|remix|preact|drupal|solidjs|
koa|ember.js|backbone.js|gatsby|quasar|electron|.net maui|flutter|react native|xamarin|swiftui|
jetpack compose|struts|hibernate|codeigniter|tornado|pyramid|aiohttp|actix|rocket|gin|echo|fiber
"""

IDES = """
visual studio code|vs code|vscode|notepad++|vim|visual studio|intellij idea|intellij|cursor|android studio|
neovim|pycharm|nano|zed|jupyter notebook/jupyterlab|jupyter|jupyterlab|xcode|sublime text|eclipse|rider|
vscodium|github codespaces|codespaces|webstorm|phpstorm|clion|emacs|windsurf|goland|rustrover|kiro|
netbeans|replit|rubymine|trae|atom|brackets|code::blocks|qt creator|spyder|thonny|rstudio|matlab
"""

CLOUD = """
docker / docker compose|docker|npm|pip|amazon web services (aws)|aws|amazon web services|vite|homebrew|
kubernetes|microsoft azure|azure|cloudflare|google cloud|google cloud platform|gcp|uv|make|pnpm|
terraform|nuget|yarn|cargo|apt|maven|cmake|gradle|webpack|podman|helm|winget|msbuild|ansible|
firebase|vercel|chocolatey|bun|composer|digitalocean|pacman|hetzner cloud|hetzner|conda|poetry|
supabase|ninja|nix|netlify|rancher|rubygems / bundler|ovhcloud|heroku|linode|openstack|ibm cloud|
oracle cloud|alibaba cloud|fly.io|render|railway|cloud run|lambda|s3|ec2|gitlab|github|azure devops|
aws lambda|google cloud run|azure functions
"""

JOB_WORDS = """
engineer|developer|programmer|architect|manager|analyst|scientist|student|administrator|consultant|
designer|technician|executive|professor|researcher|teacher|educator|instructor|founder|entrepreneur|
freelancer|contractor|specialist|coordinator|director|officer|lead|intern|retired|retiree|statistician|
accountant|nurse|doctor|physician|lawyer|marketer|editor|writer|artist|chef|driver|clerk|assistant|
supervisor|owner|president|partner|advisor|adviser|recruiter|salesperson|operator|machinist|electrician|
mechanic|pharmacist|therapist|surgeon|dentist|librarian|economist|geologist|biologist|chemist|
physicist|devops|sre|sysadmin|dba|qa|tester|evangelist|advocate|strategist|planner|buyer|auditor|
paralegal|technologist|practitioner|apprentice|trainee|graduate
"""

INDUSTRY_WORDS = """
software|development|services|consulting|banking|financial|finance|healthcare|health care|retail|
e-commerce|commerce|fintech|education|government|manufacturing|utilities|telecommunications|telecom|
research|media|advertising|transportation|supply chain|energy|insurance|hospitality|travel|
non-profit|nonprofit|agriculture|forestry|fishing|life sciences|biotechnology|mining|construction|
publishing|technology|pharma|pharmaceutical|automotive|aerospace|defence|defense|logistics|
real estate|legal|entertainment|gaming|charity|university|hospital|supermarket|agency|
broadcasting|marketing|wholesale|tourism|sports|arts|chemicals|electronics|military|public sector
"""

EDUCATION_WORDS = """
degree|bachelor|master|doctorate|phd|ph.d|associate|college|university|school|high school|
secondary|primary|elementary|gymnasium|diploma|certificate|certification|bootcamp|mba|matriculation|
apprenticeship|ged|baccalaureate|polytechnic
"""

EMPLOYMENT_WORDS = """
employed|unemployed|student|retired|self-employed|self employed|freelancer|freelance|
independent contractor|contractor|part-time|full-time|looking for work|not looking|homemaker|
disabled|volunteer|apprentice|intern|sole proprietor|business owner
"""

# Answers people give instead of an answer. They become empty cells, so no
# percentage is computed on them. "Prefer not to say" is NOT here: it is a real
# survey option and stays as a category.
PLACEHOLDERS = {
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "?", "unknown",
    "not specified", "not applicable", "unspecified", "missing", "#n/a", "no answer",
    "not known", "nan%", "undefined",
}

# Refusals that stay in the data as a category of their own.
REFUSALS = ("prefer not to say", "i don't know", "i don’t know", "don't know", "not sure")

# A number outside these bounds cannot be true for the role the column plays.
ROLE_BOUNDS = {
    "age": (0, 120),
    "work_experience": (0, 70),
    "coding_experience": (0, 70),
    "pay": (1, 100_000_000),
    "satisfaction": (0, 100),
}

BAND_RE = re.compile(r"^(\d{1,3})\s*[-–—]\s*(\d{1,3})")
BAND_OPEN_RE = re.compile(r"^(under|below|over|above)\s+\d{1,3}|^\d{1,3}\s*\+|^\d{1,3}\s*(years? )?or (older|more)")
WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#./'-]*")


def _vocab(text):
    """Turn a "|"-separated vocabulary string into a set of lowercase phrases."""
    return {item.strip().lower() for item in text.replace("\n", "|").split("|") if item.strip()}


COUNTRY_SET = _vocab(COUNTRIES)
LANGUAGE_SET = _vocab(LANGUAGES)
DATABASE_SET = _vocab(DATABASES)
FRAMEWORK_SET = _vocab(FRAMEWORKS)
IDE_SET = _vocab(IDES)
CLOUD_SET = _vocab(CLOUD)
JOB_SET = _vocab(JOB_WORDS)
INDUSTRY_SET = _vocab(INDUSTRY_WORDS)
EDUCATION_SET = _vocab(EDUCATION_WORDS)
EMPLOYMENT_SET = _vocab(EMPLOYMENT_WORDS)


# --- Reading and profiling a table -----------------------------------------

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}[/.]\d{1,2}[/.]\d{2,4}")
ID_RE = re.compile(r"^[a-z]{1,5}[-_ ]?\d{2,}([-_][a-z0-9]+)?$")


def load_table(path):
    """Read a CSV, TSV or Excel file into one dataframe. Nothing about its columns is assumed."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        book = pd.read_excel(path, sheet_name=None)
        sheet = next(iter(book))          # first sheet, whatever it is called
        return book[sheet]
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, sep=None, engine="python", encoding="latin-1", errors="replace")


def find_dataset(name, folders=(".", "sample_data", "data")):
    """Find a data file next to the code, or in sample_data/ or data/."""
    for folder in folders:
        path = Path(folder) / name
        if path.exists():
            return path
    return Path(name)


def _cells(series):
    """The cells of one column as text, trimmed, with placeholders removed."""
    text = series.dropna().astype(str).str.strip()
    return text[~text.str.lower().isin(PLACEHOLDERS)]


@dataclass
class ColumnProfile:
    """What one column holds: its type, how full it is, and its values."""

    name: str
    kind: str                  # empty | date | multi_select | identifier | numeric | categorical
    filled: int
    distinct: int
    unique_ratio: float
    numeric_share: float
    low: float | None = None
    median: float | None = None
    high: float | None = None
    cells: pd.Series | None = None
    lower: pd.Series | None = None

    @property
    def multi_share(self):
        if self.cells is None or self.filled == 0:
            return 0.0
        split = self.cells.str.count(r"[;|]")
        return float((split >= 1).mean())


def profile_columns(df):
    """Type every column from its values alone."""
    profiles = {}
    for name in df.columns:
        cells = _cells(df[name])
        filled = len(cells)
        lower = cells.str.lower()
        distinct = int(lower.nunique())
        numeric = pd.to_numeric(cells, errors="coerce") if filled else pd.Series(dtype=float)
        profile = ColumnProfile(
            name=str(name),
            kind="empty",
            filled=filled,
            distinct=distinct,
            unique_ratio=(distinct / filled) if filled else 0.0,
            numeric_share=float(numeric.notna().mean()) if filled else 0.0,
            cells=cells,
            lower=lower,
        )
        if filled == 0:
            profile.kind = "empty"
        elif DATE_RE.match(lower.iloc[0]) and lower.str.match(DATE_RE).mean() >= 0.9:
            profile.kind = "date"
        elif profile.multi_share >= 0.2:
            profile.kind = "multi_select"
        elif (lower.str.match(ID_RE).mean() >= 0.5
              or (profile.unique_ratio >= 0.98 and filled >= 50
                  and not (numeric.notna().any() and (numeric.dropna() % 1 != 0).any()))):
            profile.kind = "identifier"
        elif profile.numeric_share >= 0.9:
            profile.kind = "numeric"
            profile.low = float(numeric.min())
            profile.median = float(numeric.median())
            profile.high = float(numeric.max())
        else:
            profile.kind = "categorical"
        profiles[str(name)] = profile
    return profiles


# --- Matching values against a vocabulary ----------------------------------

_PATTERNS = {}


def _pattern(vocab_key, vocab):
    if vocab_key not in _PATTERNS:
        parts = sorted((re.escape(word) for word in vocab), key=len, reverse=True)
        _PATTERNS[vocab_key] = re.compile(
            r"(?<![a-z0-9])(?:" + "|".join(parts) + r")(?![a-z0-9])"
        )
    return _PATTERNS[vocab_key]


def _share_exact(lower, vocab):
    """Share of the column's values that are exactly one of the vocabulary words."""
    return float(lower.isin(vocab).mean()) if len(lower) else 0.0


def _share_words(lower, vocab, key):
    """Share of the column's values that contain one of the vocabulary words."""
    return float(lower.str.contains(_pattern(key, vocab)).mean()) if len(lower) else 0.0


def _within(profile, low, high):
    """Share of a numeric column's values that fall inside a range."""
    numbers = pd.to_numeric(profile.cells, errors="coerce").dropna()
    if numbers.empty:
        return 0.0
    return float(((numbers >= low) & (numbers <= high)).mean())


def _part_share(profile, vocab):
    """Share of the individual answers inside a multi-select column that are in a vocabulary."""
    hits = total = 0
    for cell in profile.lower:
        for part in {piece.strip() for piece in re.split(r"[;|]", cell)}:
            if part:
                total += 1
                hits += part in vocab
    return hits / total if total else 0.0


def _share_containing(lower, fragments):
    """Share of values that contain any of these plain text fragments."""
    if not len(lower):
        return 0.0
    hit = pd.Series(False, index=lower.index)
    for fragment in fragments:
        hit |= lower.str.contains(re.escape(fragment), regex=True)
    return float(hit.mean())


# --- Roles: which column plays which part ----------------------------------

ROLE_LABELS = {
    "identifier": "identifier",
    "age": "age",
    "country": "country",
    "education": "education level",
    "employment": "employment status",
    "role_title": "job role",
    "industry": "industry",
    "org_size": "organisation size",
    "satisfaction": "satisfaction score",
    "pay": "pay",
    "work_experience": "years of work experience",
    "coding_experience": "years of coding",
    "languages_used": "languages used",
    "languages_wanted": "languages wanted",
    "databases": "databases",
    "frameworks": "web frameworks",
    "ides": "editors and IDEs",
    "cloud": "cloud platforms and tooling",
    "ai_tools": "AI tool categories",
    "ai_daily": "AI hours per day",
    "ai_sentiment": "AI sentiment",
    "ai_trust": "AI trust",
    "ai_work_use": "AI work uses",
}

NAME_HINTS = {
    "age": ("age",),
    "work_experience": ("work", "exp", "employ"),
    "coding_experience": ("code", "cod", "program", "develop"),
    "languages_wanted": ("want", "wish", "desire", "learn", "interest"),
}


@dataclass
class Roles:
    """The column chosen for each role, and the evidence for that choice."""

    columns: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)

    def get(self, role):
        return self.columns.get(role)

    def kind(self, role):
        name = self.columns.get(role)
        return self.profiles[name].kind if name in self.profiles else ""

    def table(self):
        rows = []
        for role in ROLE_LABELS:
            name = self.columns.get(role)
            rows.append((ROLE_LABELS[role], name or "-", self.kind(role) or "-",
                         self.evidence.get(role, "no column matches")))
        return rows


def _best(candidates, minimum):
    """The highest scoring candidate above the minimum, or None."""
    scored = [c for c in candidates if c and c[1] >= minimum]
    return max(scored, key=lambda c: c[1]) if scored else None


def _has_hint(name, role):
    return any(hint in str(name).lower() for hint in NAME_HINTS.get(role, ()))


def detect_roles(profiles):
    """Choose one column per role. Types and values decide; names only break ties."""
    roles = Roles(profiles=profiles)
    taken = set()

    def take(role, choice):
        if choice:
            roles.columns[role] = choice[0]
            roles.evidence[role] = choice[2]
            taken.add(choice[0])

    def categorical():
        return [p for p in profiles.values()
                if p.kind == "categorical" and p.name not in taken]

    def numeric():
        return [p for p in profiles.values()
                if p.kind == "numeric" and p.name not in taken]

    def multi():
        return [p for p in profiles.values()
                if p.kind == "multi_select" and p.name not in taken]

    # Identifier: values are unique, so the column names rows and nothing else.
    for profile in profiles.values():
        if profile.kind == "identifier" and "identifier" not in roles.columns:
            take("identifier", (profile.name, 1.0, "every value is different"))

    # Multi-select roles: the values themselves say what the column lists.
    def item_columns():
        """Columns that hold lists of items: several in one cell, or one per cell."""
        return multi() + [p for p in categorical() if p.distinct >= 2]

    def multi_choice(vocab, key, label):
        return _best(
            [(p.name, _part_share(p, vocab),
              f"{_part_share(p, vocab):.0%} of its individual answers are {label}")
             for p in item_columns() if _part_share(p, vocab) >= 0.4], 0.4)

    language_columns = [p for p in item_columns() if _part_share(p, LANGUAGE_SET) >= 0.4]
    if len(language_columns) >= 2:
        wanted = next((p for p in language_columns if _has_hint(p.name, "languages_wanted")), None)
        wanted = wanted or min(language_columns, key=lambda p: _part_share(p, LANGUAGE_SET))
        for profile in sorted(language_columns, key=lambda p: p.name == wanted.name):
            role = "languages_wanted" if profile.name == wanted.name else "languages_used"
            take(role, (profile.name, _part_share(profile, LANGUAGE_SET),
                        f"{_part_share(profile, LANGUAGE_SET):.0%} of its individual answers are "
                        "programming languages"))
    elif language_columns:
        profile = language_columns[0]
        take("languages_used", (profile.name, _part_share(profile, LANGUAGE_SET),
                                f"{_part_share(profile, LANGUAGE_SET):.0%} of its individual "
                                "answers are programming languages"))

    for role, vocab, key, label in (
        ("databases", DATABASE_SET, "db", "database products"),
        ("frameworks", FRAMEWORK_SET, "fw", "web frameworks"),
        ("ides", IDE_SET, "ide", "editors or IDEs"),
        ("cloud", CLOUD_SET, "cl", "platforms or build tools"),
    ):
        take(role, multi_choice(vocab, key, label))

    # Country: values are names of countries.
    take("country", _best(
        [(p.name, _share_exact(p.lower, COUNTRY_SET),
          f"{_share_exact(p.lower, COUNTRY_SET):.0%} of its values are country names")
         for p in categorical()], 0.5))

    # Education: values talk about degrees and schooling.
    take("education", _best(
        [(p.name, _share_words(p.lower, EDUCATION_SET, "edu"),
          f"{_share_words(p.lower, EDUCATION_SET, 'edu'):.0%} of its values name a degree or a school")
         for p in categorical()], 0.5))

    # Employment: values talk about being employed, a student, retired.
    take("employment", _best(
        [(p.name, max(_share_exact(p.lower, EMPLOYMENT_SET),
                      _share_words(p.lower, EMPLOYMENT_SET, "emp")),
          f"{max(_share_exact(p.lower, EMPLOYMENT_SET), _share_words(p.lower, EMPLOYMENT_SET, 'emp')):.0%}"
          " of its values describe an employment status")
         for p in categorical()], 0.5))

    # Organisation size: values count employees.
    def size_share(p):
        return _share_containing(p.lower, ["employee", "just me", "less than", "more than"])
    take("org_size", _best(
        [(p.name, size_share(p), f"{size_share(p):.0%} of its values count employees")
         for p in categorical()], 0.4))

    # Job role: values name a job.
    take("role_title", _best(
        [(p.name, _share_words(p.lower, JOB_SET, "job"),
          f"{_share_words(p.lower, JOB_SET, 'job'):.0%} of its values name a job")
         for p in categorical()], 0.5))

    # Industry: values name a sector.
    take("industry", _best(
        [(p.name, _share_words(p.lower, INDUSTRY_SET, "ind"),
          f"{_share_words(p.lower, INDUSTRY_SET, 'ind'):.0%} of its values name a sector")
         for p in categorical()], 0.4))

    # Age: either age bands as text, or a number that can only be an age.
    def band_share(p):
        return float(p.cells.str.match(BAND_RE).mean()) + float(p.cells.str.match(BAND_OPEN_RE).mean())
    take("age", _best(
        [(p.name, band_share(p), f"{band_share(p):.0%} of its values are age bands")
         for p in categorical()], 0.5))
    if "age" not in roles.columns:
        take("age", _best(
            [(p.name, 0.6 + (0.1 if _has_hint(p.name, "age") else 0.0),
              f"numbers between {p.low:,.0f} and {p.high:,.0f}, median {p.median:,.0f}")
             for p in numeric() if _within(p, 0, 120) >= 0.95 and 10 <= p.median <= 90], 0.6))

    # Satisfaction: a small rating scale.
    take("satisfaction", _best(
        [(p.name, 1.0 - p.distinct / 200.0,
          f"a {p.low:,.0f}-to-{p.high:,.0f} rating scale, {p.distinct} distinct values")
         for p in numeric()
         if 0 <= p.low and p.high <= 10 and p.high - p.low <= 10 and p.distinct <= 30], 0.8))

    # Pay: money-sized numbers. Prefer the column with the fewest impossible values.
    def pay_quality(p):
        values = pd.to_numeric(p.cells, errors="coerce").dropna()
        absurd = float(((values > 10_000_000) | (values <= 0)).mean())
        return 1.0 - absurd
    take("pay", _best(
        [(p.name, pay_quality(p),
          f"median {p.median:,.0f}, {1 - pay_quality(p):.1%} impossible values")
         for p in numeric() if p.median >= 1000 and p.high >= 5000], 0.5))

    # Years of experience: small positive counts. Two columns can look identical
    # here, so a word in the name separates work years from coding years.
    years = [p for p in numeric()
             if _within(p, 0, 80) >= 0.95 and p.distinct >= 5 and p.median <= 60]
    for role in ("work_experience", "coding_experience"):
        hinted = [p for p in years if _has_hint(p.name, role)]
        pool = hinted or [p for p in years if p.name not in taken]
        choice = _best(
            [(p.name, 0.7 + (0.2 if _has_hint(p.name, role) else 0.0),
              f"years: median {p.median:,.0f}, {_within(p, 0, 80):.0%} of values inside 0-80"
              + ("" if hinted else " (chosen by elimination)"))
             for p in pool if p.name not in taken], 0.7)
        if role == "coding_experience" and "work_experience" not in roles.columns:
            role = "work_experience"
        take(role, choice)

    # AI attitude columns: hours per day, sentiment, trust.
    take("ai_daily", _best(
        [(p.name, _share_containing(p.lower, ["hour"]),
          f"{_share_containing(p.lower, ['hour']):.0%} of its values measure hours")
         for p in categorical()], 0.5))
    take("ai_sentiment", _best(
        [(p.name, max(_share_containing(p.lower, ["favorable"]),
                      _share_containing(p.lower, ["positive", "negative"])),
          f"{max(_share_containing(p.lower, ['favorable']), _share_containing(p.lower, ['positive', 'negative'])):.0%}"
          " of its values are positive/negative judgements")
         for p in categorical()], 0.4))
    take("ai_trust", _best(
        [(p.name, _share_containing(p.lower, ["trust"]),
          f"{_share_containing(p.lower, ['trust']):.0%} of its values mention trust")
         for p in categorical()], 0.5))

    # AI tool columns: answers that mention AI. Then the one column left whose
    # answers are task sentences rather than product names.
    def ai_share(p):
        return _share_words(p.lower, {"ai", "a.i."}, "ai")
    take("ai_tools", _best(
        [(p.name, ai_share(p), f"{ai_share(p):.0%} of its answers mention AI")
         for p in item_columns() if ai_share(p) >= 0.5], 0.5))

    def long_share(p):
        return float((p.cells.str.split().str.len() >= 4).mean())
    take("ai_work_use", _best(
        [(p.name, long_share(p), f"{long_share(p):.0%} of its answers are task descriptions")
         for p in multi()], 0.6))
    return roles


# --- Cleaning --------------------------------------------------------------


def _unify_case(series):
    """One spelling per value: the spelling that occurs most often."""
    text = series.astype("string").str.strip()
    pairs = pd.DataFrame({"orig": text, "low": text.str.lower()}).dropna()
    if pairs.empty:
        return text
    counts = pairs.groupby(["low", "orig"]).size().reset_index(name="n")
    winner = counts.sort_values("n").drop_duplicates("low", keep="last").set_index("low")["orig"]
    return text.str.lower().map(winner)


def clean_data(df, profiles, roles):
    """Make the table analysable: no placeholders, no stray spaces, no impossible
    numbers, no exact duplicate rows. Returns the cleaned table and a log."""
    work = df.copy()
    log = []

    placeholders = 0
    for name, profile in profiles.items():
        if profile.kind in ("numeric", "empty"):
            continue
        column = work[name]
        text = column.astype("string").str.strip()
        mask = text.str.lower().isin(PLACEHOLDERS)
        placeholders += int(mask.fillna(False).sum())
        work.loc[mask.fillna(False), name] = pd.NA
    if placeholders:
        log.append(f"placeholder answers (unknown, not specified, n/a, ...) emptied: {placeholders:,} cells")

    padded = 0
    for name, profile in profiles.items():
        if profile.kind in ("numeric", "empty"):
            continue
        column = work[name].astype("string")
        stripped = column.str.strip()
        padded += int((column != stripped).fillna(False).sum())
        work[name] = stripped
    if padded:
        log.append(f"stray spaces trimmed: {padded:,} cells")

    variants = 0
    for name, profile in profiles.items():
        if profile.kind != "categorical":
            continue
        column = work[name].astype("string")
        unified = _unify_case(column)
        variants += int((column.str.lower() != unified.str.lower()).fillna(False).sum())
        work[name] = unified
    if variants:
        log.append(f"spellings of the same answer merged (case): {variants:,} cells")

    converted = 0
    for name, profile in profiles.items():
        if profile.kind != "numeric":
            continue
        numbers = pd.to_numeric(work[name], errors="coerce")
        converted += int((work[name].notna() & numbers.isna()).sum())
        work[name] = numbers
    if converted:
        log.append(f"text in number columns read as empty: {converted:,} cells")

    removed = {}
    for role, (low, high) in ROLE_BOUNDS.items():
        name = roles.get(role)
        if not name:
            continue
        profile = profiles[name]
        if profile.kind != "numeric":
            continue
        numbers = work[name]
        bad = numbers.notna() & ((numbers < low) | (numbers > high))
        if bad.any():
            worst = numbers[bad].value_counts().head(3)
            shown = ", ".join(f"{value:,.0f}" for value in worst.index)
            log.append(f"{name} ({ROLE_LABELS[role]}): {int(bad.sum()):,} impossible values "
                       f"outside {low:,}-{high:,} set to empty ({shown})")
            removed[name] = (ROLE_LABELS[role], int(bad.sum()), shown)
            work.loc[bad, name] = pd.NA

    age = roles.get("age")
    if age and profiles[age].kind == "categorical":
        column = work[age].astype("string").str.lower()
        is_band = column.str.match(BAND_RE).fillna(False) | column.str.match(BAND_OPEN_RE).fillna(False)
        is_refusal = column.apply(lambda value: any(r in str(value) for r in REFUSALS))
        bad = column.notna() & ~is_band & ~is_refusal
        if bad.any():
            shown = ", ".join(work[age][bad].astype(str).str.strip().unique()[:4])
            log.append(f"{age} (age): {int(bad.sum()):,} values are not age bands, set to empty ({shown})")
            removed[age] = ("age", int(bad.sum()), shown)
            work.loc[bad, age] = pd.NA

    before = len(work)
    work = work.drop_duplicates(keep="first").reset_index(drop=True)
    dropped = before - len(work)
    if dropped:
        log.append(f"exact duplicate rows removed: {dropped:,} ({before:,} rows -> {len(work):,})")
    return work, log, removed


# --- Small formatting helpers ----------------------------------------------


def _num(value, digits=0):
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.{digits}f}"


def _whole(value):
    """Show 8.0 as 8, keep 8.5 as 8.5."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:,.0f}" if number == int(number) else f"{number:,.1f}"


def _pct(part, whole, digits=1):
    return f"{(100.0 * part / whole):.{digits}f}%" if whole else "-"


NUMBER_CELL = re.compile(r"^[-+]?[\d,.]+%?$|^$")


def _table(headers, rows, indent="      "):
    """A plain fixed-width table: text on the left, numbers on the right."""
    body = [[str(cell) for cell in row] for row in rows]
    widths = [max([len(str(headers[i]))] + [len(row[i]) for row in body])
              for i in range(len(headers))]
    numeric = [all(NUMBER_CELL.match(row[i]) for row in body) for i in range(len(headers))]
    lines = [indent + "  ".join(str(headers[i]).ljust(widths[i]) for i in range(len(headers)))]
    lines.append(indent + "  ".join("-" * widths[i] for i in range(len(headers))))
    for row in body:
        lines.append(indent + "  ".join(
            row[i].rjust(widths[i]) if numeric[i] else row[i].ljust(widths[i])
            for i in range(len(headers))))
    return "\n".join(lines)


def _clip(text, width=58):
    text = str(text)
    return text if len(text) <= width else text[: width - 1] + "…"


@dataclass
class Answer:
    """One question, its answer, the columns it used, and what it could not find."""

    number: int
    question: str
    lines: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    answered: bool = True

    def render(self):
        out = [f"Q{self.number} — {self.question}"]
        if not self.answered:
            out.append(f"      Not answered: this dataset has no column for "
                       f"{', '.join(self.missing)}. Skipped rather than guessed.")
            return "\n".join(out)
        out.extend(self.lines)
        if self.columns:
            out.append(f"      Columns used: {', '.join(self.columns)}")
        if self.missing:
            out.append(f"      No column for: {', '.join(self.missing)} (that part is skipped)")
        return "\n".join(out)

    def __str__(self):
        return self.render()


KEY_LABELS = {
    "age": "age", "country": "country", "education": "education level",
    "employment": "employment status", "job_role": "job role", "industry": "industry",
    "org_size": "organisation size", "satisfaction": "satisfaction score", "pay": "pay",
    "work_experience": "years of work experience", "coding_experience": "years of coding",
    "languages_used": "languages used", "languages_wanted": "languages wanted",
    "databases": "databases", "cloud": "cloud platforms", "frameworks": "web frameworks",
    "ides": "editors and IDEs", "ai_tools": "AI tool categories",
    "ai_daily": "AI hours per day", "ai_sentiment": "AI sentiment", "ai_trust": "AI trust",
    "ai_work_use": "AI work uses",
}


def _resolve(cols):
    """Split a question's keyword columns into the ones found and the ones missing."""
    found = {KEY_LABELS.get(label, label): name for label, name in cols.items() if name}
    missing = [KEY_LABELS.get(label, label) for label, name in cols.items() if not name]
    return found, missing


def _values(df, name):
    """One column's answers, as text, placeholders already gone."""
    return df[name].dropna().astype(str).str.strip()


def _numbers(df, name):
    return pd.to_numeric(df[name], errors="coerce").dropna()


def _top(series, n=5):
    """The n most common values with their count and share of answers."""
    counts = series.value_counts()
    total = int(counts.sum())
    return [(str(value), int(count), count / total if total else 0.0)
            for value, count in counts.head(n).items()], total, len(counts)


def _summary(series):
    numbers = pd.to_numeric(series, errors="coerce").dropna()
    if numbers.empty:
        return None
    return {
        "n": int(numbers.count()),
        "mean": float(numbers.mean()),
        "median": float(numbers.median()),
        "q1": float(numbers.quantile(0.25)),
        "q3": float(numbers.quantile(0.75)),
        "min": float(numbers.min()),
        "max": float(numbers.max()),
    }


def _multi_counts(series):
    """Count answers inside cells that hold several values separated by ; or |."""
    counts = Counter()
    respondents = 0
    for cell in series.dropna().astype(str):
        parts = {part.strip() for part in re.split(r"[;|]", cell) if part.strip()}
        if parts:
            respondents += 1
        for part in parts:
            counts[part] += 1
    return counts, respondents


def _bands(series, size=5):
    """Turn a numeric column into ordered bands, e.g. 0-2, 3-5, 6-10."""
    numbers = pd.to_numeric(series, errors="coerce")
    if numbers.dropna().empty:
        return None, None
    low, high = float(numbers.min()), float(numbers.max())
    step = max(1, int(round((high - low) / size)))
    edges = [low + step * i for i in range(size)]
    labels = [f"{edges[i]:,.0f}-{edges[i + 1] - 1:,.0f}" for i in range(len(edges) - 1)]
    labels.append(f"{edges[-1]:,.0f}+")
    cut = pd.cut(numbers, bins=edges + [float("inf")], labels=labels, include_lowest=True)
    return cut, labels


# --- One function per question ---------------------------------------------
# Every function takes the dataframe plus the columns it needs, by keyword. A
# keyword that is None means "this dataset has no such column", and the function
# says so instead of inventing one.


def _top_block(df, label, name, n=5, width=58):
    """A small 'most common answers' table for one column."""
    series = _values(df, name)
    top, total, distinct = _top(series, n)
    if not total:
        return [f"      {name} ({label}) — every cell is empty, nothing to count"]
    rows = [(f"{rank}. {_clip(value, width)}", f"{count:,}", _pct(count, total))
            for rank, (value, count, _share) in enumerate(top, 1)]
    return [f"      {name} ({label}) — {distinct:,} distinct answers, n={total:,}",
            _table(("answer", "count", "share"), rows)]


def q01_shape(df, raw=None, **cols):
    """Q1. How many responses and how many columns are there?"""
    loaded = raw if raw is not None else df
    rows, columns = loaded.shape
    complete = [name for name in df.columns if df[name].notna().all()]
    lines = [
        f"      Responses (rows) as loaded: {rows:,}",
        f"      Columns: {columns}",
        f"      Rows after cleaning: {len(df):,}  ({rows - len(df):,} duplicate rows removed)",
        f"      Columns with a value on every row: {len(complete)} of {columns}"
        + (f" ({', '.join(complete[:4])})" if complete else ""),
    ]
    return Answer(1, "How many responses and how many columns are there?", lines)


def q02_missing(df, **cols):
    """Q2. Which columns are empty, and how empty?"""
    rows, columns = df.shape
    gaps = [(name, int(df[name].isna().sum())) for name in df.columns]
    gaps.sort(key=lambda pair: -pair[1])
    filled = [(name, count) for name, count in gaps if count]
    total_empty = sum(count for _name, count in gaps)
    lines = [
        f"      Empty cells: {total_empty:,} of {rows * columns:,} "
        f"({_pct(total_empty, rows * columns)})",
        f"      Columns with at least one empty cell: {len(filled)} of {columns}",
        "",
        "      Emptiest columns",
        _table(("column", "empty", "% empty"),
               [(name, f"{count:,}", _pct(count, rows)) for name, count in filled[:5]]),
        "",
        "      Most complete columns",
        _table(("column", "empty", "% empty"),
               [(name, f"{count:,}", _pct(count, rows)) for name, count in gaps[-3:][::-1]]),
    ]
    return Answer(2, "Which columns are empty, and how empty?", lines)


def q03_duplicates(df, raw=None, identifier=None, **cols):
    """Q3. Are there duplicate rows?"""
    source = raw if raw is not None else df
    lines = []
    exact = int(source.duplicated().sum())
    groups = int((source.groupby(list(source.columns), dropna=False).size() > 1).sum())
    lines.append(f"      Rows that repeat another row exactly: {exact:,} "
                 f"in {groups:,} repeated groups")
    if exact:
        lines.append(f"      Removing them leaves {len(source) - exact:,} rows")
    if identifier and identifier in source.columns:
        others = [name for name in source.columns if name != identifier]
        near = int(source.duplicated(subset=others).sum())
        lines += [
            f"      Rows that match another row on every column except {identifier}: {near:,}",
            "      Careful: most of those are not copies. They are rows that answered the",
            "      same few questions and left the rest empty, so they agree by being blank.",
            "      Dropping them would delete real respondents, so they are kept.",
        ]
    return Answer(3, "Are there duplicate rows?", lines,
                  [identifier] if identifier else [])


def q04_text_hygiene(df, raw=None, **cols):
    """Q4. Which columns have messy text: stray spaces or inconsistent capitals?"""
    source = raw if raw is not None else df
    padded, variants = [], []
    for name in source.columns:
        text = source[name].dropna().astype(str)
        if not len(text):
            continue
        stripped = text.str.strip()
        spare = int((text != stripped).sum())
        if spare:
            padded.append((name, spare))
        excess = int(stripped.nunique() - stripped.str.lower().nunique())
        if excess:
            variants.append((name, stripped.nunique(), stripped.str.lower().nunique(), excess))
    padded.sort(key=lambda pair: -pair[1])
    variants.sort(key=lambda row: -row[3])
    lines = [
        f"      Columns with stray spaces: {len(padded)} "
        f"({sum(count for _n, count in padded):,} cells)",
    ]
    if padded:
        lines.append(_table(("column", "cells"),
                            [(name, f"{count:,}") for name, count in padded[:6]]))
    lines += [
        "",
        f"      Columns that use the same answer in different capitals: {len(variants)}",
    ]
    if variants:
        lines.append(_table(("column", "distinct", "ignoring case", "extra"),
                            [(name, f"{raw_n:,}", f"{low_n:,}", f"{extra:,}")
                             for name, raw_n, low_n, extra in variants[:6]]))
    return Answer(4, "Which columns have messy text (stray spaces, inconsistent capitals)?", lines)


def q05_impossible_values(df, removed=None, log=None, **cols):
    """Q5. Are there impossible or placeholder values in the columns we calculate with?"""
    removed = removed or {}
    lines = []
    if removed:
        rows = [(name, label, f"{count:,}", examples)
                for name, (label, count, examples) in removed.items()]
        total = sum(count for _label, count, _ex in removed.values())
        lines.append(f"      Impossible values found and emptied: {total:,} cells")
        lines.append(_table(("column", "role", "cells", "worst values"), rows))
    else:
        lines.append("      No impossible values found in the columns this analysis uses.")
    placeholders = [line for line in (log or []) if line.startswith("placeholder answers")]
    if placeholders:
        lines.append(f"      {placeholders[0].capitalize()}")
    lines.append("      Values that are answers, not errors, are kept as a category "
                 "(for example 'prefer not to say').")
    return Answer(5, "Are there impossible or placeholder values in the numeric columns?",
                  lines, list(removed))


def q06_top_categories(df, **cols):
    """Q6. Which age band and which country are most common?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(6, "Which age band and which country are most common?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        lines += _top_block(df, label, name)
    return Answer(6, "Which age band and which country are most common?", lines,
                  list(present.values()), missing)


def q07_education_employment(df, **cols):
    """Q7. Which education levels and employment statuses are most common?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(7, "Which education levels and employment statuses are most common?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        lines += _top_block(df, label, name)
    return Answer(7, "Which education levels and employment statuses are most common?", lines,
                  list(present.values()), missing)


def q08_roles_industries(df, **cols):
    """Q8. Which job roles and industries are most represented?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(8, "Which job roles and industries are most represented?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        lines += _top_block(df, label, name)
    return Answer(8, "Which job roles and industries are most represented?", lines,
                  list(present.values()), missing)


def q09_experience(df, **cols):
    """Q9. How is experience distributed, and how does coding compare with work?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(9, "How is experience distributed, and how does coding compare with work?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        stats = _summary(df[name])
        if not stats:
            lines.append(f"      {name} ({label}) — no numbers to summarise")
            continue
        lines.append(f"      {name} ({label}) — n={stats['n']:,} answers, "
                     f"median {_num(stats['median'])} years, mean {_num(stats['mean'], 1)}")
        lines.append(f"          quartiles {_num(stats['q1'])} to {_num(stats['q3'])}, "
                     f"smallest {_num(stats['min'])}, largest {_num(stats['max'])}")
        bands, _labels = _bands(df[name])
        if bands is not None:
            counts = bands.value_counts().sort_index()
            top = counts.sort_values(ascending=False).head(3)
            text = ", ".join(f"{label_} {count:,}" for label_, count in top.items())
            lines.append(f"          most common bands: {text}")
    work, code = cols.get("work_experience"), cols.get("coding_experience")
    if work and code and work in df.columns and code in df.columns:
        pair = df[[work, code]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) > 5:
            gap = pair[code] - pair[work]
            lines += [
                "",
                f"      On the {len(pair):,} rows that answered both:",
                f"          coding years are higher than work years on {_pct((gap > 0).sum(), len(pair))}"
                f" of rows, by a median of {_num(gap.median())} years",
                f"          correlation between the two: {pair[work].corr(pair[code]):.2f}",
            ]
    return Answer(9, "How is experience distributed, and how does coding compare with work?",
                  lines, list(present.values()), missing)


def q10_org_size(df, org_size=None, **cols):
    """Q10. What organisation sizes are represented, and which is most common?"""
    if not org_size:
        return Answer(10, "What organisation sizes are represented, and which is most common?",
                      missing=["organisation size"], answered=False)
    series = _values(df, org_size)
    top, total, distinct = _top(series, 5)
    if not total:
        return Answer(10, "What organisation sizes are represented, and which is most common?",
                      [f"      {org_size} is empty on every row"], [org_size])
    rows = [(f"{rank}. {_clip(value, 52)}", f"{count:,}", _pct(count, total))
            for rank, (value, count, _share) in enumerate(top, 1)]
    biggest = top[0][2] if top else 0
    lines = [
        f"      {org_size} — {distinct:,} sizes, n={total:,}",
        _table(("size", "count", "share"), rows),
        f"      The largest single size holds {biggest:.1%} of answers"
        + (", so no size dominates." if biggest < 0.3 else "."),
    ]
    return Answer(10, "What organisation sizes are represented, and which is most common?",
                  lines, [org_size])


def q11_satisfaction(df, satisfaction=None, **cols):
    """Q11. How is satisfaction distributed?"""
    if not satisfaction:
        return Answer(11, "How is satisfaction distributed?",
                      missing=["satisfaction score"], answered=False)
    numbers = _numbers(df, satisfaction)
    if numbers.empty:
        return Answer(11, "How is satisfaction distributed?",
                      [f"      {satisfaction} holds no numbers"], [satisfaction])
    low, high = float(numbers.min()), float(numbers.max())
    top, total, _distinct = _top(_values(df, satisfaction), 5)
    rows = [(f"{rank}. {_whole(value)}", f"{count:,}", _pct(count, total))
            for rank, (value, count, _share) in enumerate(top, 1)]
    lines = [
        f"      {satisfaction} — n={int(numbers.count()):,} answers, "
        f"scale {low:,.0f} to {high:,.0f}",
        f"      mean {numbers.mean():.2f}, median {numbers.median():.0f}",
        _table(("score", "count", "share"), rows),
        f"      {_pct((numbers >= high * 0.8).sum(), len(numbers))} score "
        f"{high * 0.8:,.0f} or more, {_pct((numbers <= high * 0.4).sum(), len(numbers))} "
        f"score {high * 0.4:,.0f} or less",
    ]
    return Answer(11, "How is satisfaction distributed?", lines, [satisfaction])


def _min_group(df):
    """Groups smaller than this are not compared: 40 rows in a big table, fewer in a small one."""
    return max(5, min(40, len(df) // 50))


def _group_medians(df, group, value, minimum=None):
    """Median of `value` for each group of `group`, keeping groups with enough rows."""
    minimum = minimum or _min_group(df)
    frame = pd.DataFrame({"group": df[group],
                          "value": pd.to_numeric(df[value], errors="coerce")}).dropna()
    if frame.empty:
        return None
    stats = frame.groupby("group", observed=False)["value"].agg(["size", "median", "mean"])
    stats = stats[stats["size"] >= minimum].sort_values("median", ascending=False)
    return stats


def q12_pay(df, pay=None, **cols):
    """Q12. What are the median and mean yearly pay?"""
    if not pay:
        return Answer(12, "What are the median and mean yearly pay?",
                      missing=["pay"], answered=False)
    numbers = _numbers(df, pay)
    if numbers.empty:
        return Answer(12, "What are the median and mean yearly pay?",
                      [f"      {pay} holds no numbers"], [pay])
    stats = _summary(df[pay])
    upper = stats["q3"] + 1.5 * (stats["q3"] - stats["q1"])
    capped = numbers.clip(upper=upper)
    above = int((numbers > upper).sum())
    ratio = stats["mean"] / stats["median"] if stats["median"] else 0
    lines = [
        f"      {pay} — n={stats['n']:,} answers",
        f"      median {_num(stats['median'])}   mean {_num(stats['mean'])}",
        f"      quartiles {_num(stats['q1'])} to {_num(stats['q3'])}, "
        f"smallest {_num(stats['min'])}, largest {_num(stats['max'])}",
    ]
    if ratio >= 1.15:
        lines.append(f"      the mean is {ratio:.2f}x the median: a few very large values "
                     "pull it up, so the median is the fair number to compare groups with.")
    else:
        lines.append(f"      the mean is {ratio:.2f}x the median, so the two agree closely.")
    if above:
        lines.append(f"      with the {above:,} values above {_num(upper)} held at that level, "
                     f"the mean becomes {_num(capped.mean())} and the median stays "
                     f"{_num(stats['median'])}.")
    return Answer(12, "What are the median and mean yearly pay?", lines, [pay])


def q13_pay_by_group(df, pay=None, **cols):
    """Q13. Does pay change with country, role or experience?"""
    present, missing = _resolve(cols)
    if not pay:
        return Answer(13, "Does pay change with country, role or experience?",
                      missing=["pay"], answered=False)
    if not present:
        return Answer(13, "Does pay change with country, role or experience?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        group = df[name]
        note = ""
        if pd.api.types.is_numeric_dtype(group) and group.dropna().nunique() > 12:
            group, _labels = _bands(df[name])
            note = " (in bands)"
        stats = _group_medians(df.assign(**{"__group": group}), "__group", pay)
        if stats is None or stats.empty:
            lines.append(f"      {label}: no group is big enough to compare")
            continue
        rows = [(f"{_clip(index, 40)}", f"{int(row['size']):,}", _num(row["median"]))
                for index, row in stats.iterrows()]
        if len(rows) > 7:
            rows = rows[:5] + [("...", "", "")] + rows[-2:]
        lines += [
            f"      Median pay by {label}{note} (groups with {_min_group(df)}+ answers)",
            _table(("group", "n", "median pay"), rows),
        ]
    return Answer(13, "Does pay change with country, role or experience?", lines,
                  [pay] + list(present.values()), missing)


def _multi_block(df, label, name, n=6):
    counts, respondents = _multi_counts(df[name])
    if not counts:
        return [f"      {name} ({label}) — no answers"]
    top = counts.most_common(n)
    rows = [(f"{rank}. {_clip(value, 52)}", f"{count:,}", _pct(count, respondents))
            for rank, (value, count) in enumerate(top, 1)]
    return [f"      {name} ({label}) — {len(counts):,} different answers across "
            f"{respondents:,} respondents, {sum(counts.values()):,} mentions",
            _table(("answer", "mentions", "share of respondents"), rows)]


def q14_languages(df, **cols):
    """Q14. Which programming languages are used most, and which are wanted most?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(14, "Which programming languages are used most, and which are wanted most?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        lines += _multi_block(df, label, name)
        lines.append("")
    used, wanted = cols.get("languages_used"), cols.get("languages_wanted")
    if used and wanted:
        used_counts, used_n = _multi_counts(df[used])
        wanted_counts, wanted_n = _multi_counts(df[wanted])
        gaps = []
        for language in set(used_counts) | set(wanted_counts):
            gaps.append((language,
                         _pct(used_counts.get(language, 0), used_n),
                         _pct(wanted_counts.get(language, 0), wanted_n),
                         wanted_counts.get(language, 0) / wanted_n
                         - used_counts.get(language, 0) / used_n))
        gaps.sort(key=lambda row: -row[3])
        lines.append("      Biggest gaps, wanted share minus used share")
        lines.append(_table(("language", "used", "wanted", "gap"),
                            [(f"{_clip(row[0], 26)}", row[1], row[2], f"{row[3] * 100:+.1f} pts")
                             for row in gaps[:5]]))
    return Answer(14, "Which programming languages are used most, and which are wanted most?",
                  lines, list(present.values()), missing)


def q15_stack(df, **cols):
    """Q15. Which databases, cloud platforms, frameworks and editors are used most?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(15, "Which databases, cloud platforms, frameworks and editors are used most?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        lines += _multi_block(df, label, name, n=5)
        lines.append("")
    return Answer(15, "Which databases, cloud platforms, frameworks and editors are used most?",
                  lines[:-1], list(present.values()), missing)


def q16_ai_tools(df, ai_tools=None, **cols):
    """Q16. Which kinds of AI tools do people use most?"""
    if not ai_tools:
        return Answer(16, "Which kinds of AI tools do people use most?",
                      missing=["AI tool categories"], answered=False)
    lines = _multi_block(df, "AI tool categories", ai_tools, n=6)
    return Answer(16, "Which kinds of AI tools do people use most?", lines, [ai_tools])


def q17_ai_daily(df, ai_daily=None, **cols):
    """Q17. How many people use AI daily, and for how long?"""
    if not ai_daily:
        return Answer(17, "How many people use AI daily, and for how long?",
                      missing=["AI hours per day"], answered=False)
    series = _values(df, ai_daily)
    top, total, distinct = _top(series, 6)
    rows = [(f"{rank}. {_clip(value, 46)}", f"{count:,}", _pct(count, total))
            for rank, (value, count, _share) in enumerate(top, 1)]
    not_daily = int(series.str.lower().str.contains("not every day").sum())
    lines = [
        f"      {ai_daily} — {distinct} answers, n={total:,}",
        _table(("answer", "count", "share"), rows),
        f"      every answer except the 'not every day' one is a daily habit: "
        f"{_pct(total - not_daily, total)} of the {total:,} people who answered",
    ]
    return Answer(17, "How many people use AI daily, and for how long?", lines, [ai_daily])


def q18_ai_attitude(df, **cols):
    """Q18. What is the sentiment towards AI, and how much is it trusted?"""
    present, missing = _resolve(cols)
    if not present:
        return Answer(18, "What is the sentiment towards AI, and how much is it trusted?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        series = _values(df, name)
        top, total, distinct = _top(series, 6)
        rows = [(f"{rank}. {_clip(value, 54)}", f"{count:,}", _pct(count, total))
                for rank, (value, count, _share) in enumerate(top, 1)]
        lines += [f"      {name} ({label}) — {distinct} answers, n={total:,}",
                  _table(("answer", "count", "share"), rows)]
        lower = series.str.lower()
        positive = int(lower.str.contains("favorable").sum() + lower.str.contains("positive").sum()
                       - lower.str.contains("unfavorable|negative").sum())
        if positive:
            lines.append(f"      positive answers: {_pct(positive, total)}")
        lines.append("")
    return Answer(18, "What is the sentiment towards AI, and how much is it trusted?",
                  lines[:-1], list(present.values()), missing)


def q19_ai_work_use(df, ai_work_use=None, **cols):
    """Q19. What work tasks is AI used for most?"""
    if not ai_work_use:
        return Answer(19, "What work tasks is AI used for most?",
                      missing=["AI work uses"], answered=False)
    lines = _multi_block(df, "AI work uses", ai_work_use, n=6)
    return Answer(19, "What work tasks is AI used for most?", lines, [ai_work_use])


def q20_satisfaction_by_group(df, satisfaction=None, work_experience=None, **cols):
    """Q20. Is satisfaction related to experience, employment status or country?"""
    present, missing = _resolve(cols)
    if not satisfaction:
        return Answer(20, "Is satisfaction related to experience, employment status or country?",
                      missing=["satisfaction score"], answered=False)
    if not present:
        return Answer(20, "Is satisfaction related to experience, employment status or country?",
                      missing=missing, answered=False)
    lines = []
    for label, name in present.items():
        group = df[name]
        note = ""
        if pd.api.types.is_numeric_dtype(group) and group.dropna().nunique() > 12:
            group, _labels = _bands(df[name])
            note = " (in bands)"
        stats = _group_medians(df.assign(**{"__group": group}), "__group", satisfaction)
        if stats is None or stats.empty:
            lines.append(f"      {label}: no group is big enough to compare")
            continue
        stats = stats.sort_values("mean", ascending=False)
        rows = [(f"{_clip(index, 40)}", f"{int(row['size']):,}", f"{row['mean']:.2f}")
                for index, row in stats.iterrows()]
        if len(rows) > 7:
            rows = rows[:5] + [("...", "", "")] + rows[-2:]
        spread = stats["mean"].max() - stats["mean"].min()
        lines += [f"      Satisfaction by {label}{note} (groups with {_min_group(df)}+ answers)",
                  _table(("group", "n", "mean score"), rows),
                  f"      the gap between the highest and lowest group is {spread:.2f} points"]
    if work_experience:
        pair = pd.DataFrame({"score": pd.to_numeric(df[satisfaction], errors="coerce"),
                             "years": pd.to_numeric(df[work_experience], errors="coerce")}).dropna()
        if len(pair) > 5:
            lines.append(f"      correlation between satisfaction and "
                         f"{work_experience}: {pair['score'].corr(pair['years']):.2f}")
    return Answer(20, "Is satisfaction related to experience, employment status or country?",
                  lines, [satisfaction] + list(present.values()), missing)


def q21_attitude_by_group(df, **cols):
    """Q21. Do trust in AI and sentiment towards it differ by employment status or role?"""
    attitude = {KEY_LABELS[label]: name for label, name in cols.items()
                if label in ("ai_trust", "ai_sentiment") and name}
    groups = {KEY_LABELS.get(label, label): name for label, name in cols.items()
              if label in ("employment", "job_role") and name}
    missing = [KEY_LABELS.get(label, label) for label, name in cols.items() if not name]
    if not attitude or not groups:
        return Answer(21, "Does trust in AI or sentiment towards it differ by employment "
                          "status or role?", missing=missing, answered=False)
    lines = []
    for group_label, group_name in groups.items():
        for answer_label, answer_name in attitude.items():
            frame = pd.DataFrame({"group": df[group_name],
                                  "answer": df[answer_name]}).dropna()
            if frame.empty:
                continue
            counts = frame.groupby("group").size()
            frame = frame[frame["group"].isin(counts[counts >= _min_group(df)].index)]
            if frame.empty:
                continue
            share = pd.crosstab(frame["group"], frame["answer"], normalize="index") * 100
            keep = share.mean().sort_values(ascending=False).head(2).index
            share = share[keep].round(1)
            if len(share) > 8:
                share = share.loc[counts[share.index].sort_values(ascending=False).index[:8]]
                share = share.sort_index()
            rows = [(f"{_clip(index, 34)}", f"{int(counts[index]):,}",
                     f"{row.iloc[0]:.1f}%", f"{row.iloc[1]:.1f}%")
                    for index, row in share.iterrows()]
            lines += [
                f"      {answer_label} by {group_label} (% of each group, "
                f"groups with {_min_group(df)}+ answers)",
                _table((f"{group_label}", "n", _clip(keep[0], 26), _clip(keep[1], 26)), rows),
                "",
            ]
    return Answer(21, "Does trust in AI or sentiment towards it differ by employment status "
                      "or role?", lines[:-1] if lines else lines,
                  list(attitude.values()) + list(groups.values()), missing)


def q22_findings(df, roles, removed=None):
    """Q22. What are the three most important findings?"""
    rows, columns = df.shape
    empty = int(df.isna().sum().sum())
    findings = []
    findings.append(
        f"1. Empty cells are the biggest problem, not odd numbers: {_pct(empty, rows * columns)} "
        f"of all cells are empty and {int((df.isna().sum() > 0).sum())} of {columns} columns "
        "have gaps, so every number below needs the n it was computed on.")
    pay = roles.get("pay")
    if pay:
        stats = _summary(df[pay])
        if stats and stats["median"]:
            ratio = stats["mean"] / stats["median"]
            if ratio >= 1.15:
                findings.append(
                    f"2. {pay} is skewed to the right: median {_num(stats['median'])} but "
                    f"mean {_num(stats['mean'])}, {ratio:.2f}x higher. The median is the fair "
                    "number for comparing groups.")
            else:
                findings.append(
                    f"2. {pay}: median {_num(stats['median'])} and mean {_num(stats['mean'])} "
                    f"agree closely ({ratio:.2f}x), so either number describes this dataset.")
    ai = roles.get("ai_tools")
    if ai:
        counts, respondents = _multi_counts(df[ai])
        if counts:
            name, count = counts.most_common(1)[0]
            findings.append(
                f"{len(findings) + 1}. AI use is now the norm: the top answer is "
                f"'{_clip(name, 50)}' at {_pct(count, respondents)} of respondents.")
    satisfaction = roles.get("satisfaction")
    if satisfaction:
        numbers = _numbers(df, satisfaction)
        if not numbers.empty:
            findings.append(
                f"{len(findings) + 1}. Satisfaction averages {numbers.mean():.2f} with a "
                f"median of {numbers.median():.0f} on a "
                f"{numbers.min():,.0f}-to-{numbers.max():,.0f} scale (n={int(numbers.count()):,}).")
    findings = findings[:3]
    return Answer(22, "What are the three most important findings?",
                  ["      " + finding for finding in findings],
                  [name for name in (pay, satisfaction, ai) if name])


# --- Running all 22 --------------------------------------------------------


@dataclass
class Result:
    """Everything one run produced: the roles it found, the cleaned table, the answers."""

    raw: pd.DataFrame
    profiles: dict
    roles: Roles
    clean: pd.DataFrame
    log: list
    answers: list

    def by_number(self, number):
        return next(answer for answer in self.answers if answer.number == number)

    def answered(self):
        return [answer for answer in self.answers if answer.answered]

    def render(self):
        rows, columns = self.raw.shape
        out = [
            f"Dataset: {rows:,} rows x {columns} columns",
            "",
            "Columns found for each role (chosen from types and values, not names)",
            _table(("role", "column", "type", "why"),
                   self.roles.table(), indent="  "),
            "",
            "Cleaning",
        ]
        out += [f"  - {line}" for line in self.log] or ["  - nothing needed cleaning"]
        out += [f"  -> {len(self.clean):,} rows kept", ""]
        out.append("=" * 78)
        for answer in self.answers:
            out.append(answer.render())
            out.append("")
        found = len(self.answered())
        out.append(f"{found} of {len(self.answers)} questions answered from this dataset; "
                   f"{len(self.answers) - found} had no column to work from.")
        return "\n".join(out)


def answer_all(source):
    """Run every question against a file path or a dataframe. Returns a Result."""
    raw = load_table(source) if isinstance(source, (str, Path)) else source
    profiles = profile_columns(raw)
    roles = detect_roles(profiles)
    clean, log, removed = clean_data(raw, profiles, roles)
    answers = [
        q01_shape(clean, raw=raw),
        q02_missing(clean),
        q03_duplicates(clean, raw=raw, identifier=roles.get("identifier")),
        q04_text_hygiene(clean, raw=raw),
        q05_impossible_values(clean, removed=removed, log=log),
        q06_top_categories(clean, age=roles.get("age"), country=roles.get("country")),
        q07_education_employment(clean, education=roles.get("education"),
                                 employment=roles.get("employment")),
        q08_roles_industries(clean, job_role=roles.get("role_title"),
                             industry=roles.get("industry")),
        q09_experience(clean, work_experience=roles.get("work_experience"),
                       coding_experience=roles.get("coding_experience")),
        q10_org_size(clean, org_size=roles.get("org_size")),
        q11_satisfaction(clean, satisfaction=roles.get("satisfaction")),
        q12_pay(clean, pay=roles.get("pay")),
        q13_pay_by_group(clean, pay=roles.get("pay"), country=roles.get("country"),
                         job_role=roles.get("role_title"),
                         work_experience=roles.get("work_experience")),
        q14_languages(clean, languages_used=roles.get("languages_used"),
                      languages_wanted=roles.get("languages_wanted")),
        q15_stack(clean, databases=roles.get("databases"),
                  cloud=roles.get("cloud"),
                  frameworks=roles.get("frameworks"),
                  ides=roles.get("ides")),
        q16_ai_tools(clean, ai_tools=roles.get("ai_tools")),
        q17_ai_daily(clean, ai_daily=roles.get("ai_daily")),
        q18_ai_attitude(clean, ai_sentiment=roles.get("ai_sentiment"),
                        ai_trust=roles.get("ai_trust")),
        q19_ai_work_use(clean, ai_work_use=roles.get("ai_work_use")),
        q20_satisfaction_by_group(clean, satisfaction=roles.get("satisfaction"),
                                  employment=roles.get("employment"),
                                  country=roles.get("country"),
                                  work_experience=roles.get("work_experience")),
        q21_attitude_by_group(clean, ai_trust=roles.get("ai_trust"),
                              ai_sentiment=roles.get("ai_sentiment"),
                              employment=roles.get("employment"),
                              job_role=roles.get("role_title")),
        q22_findings(clean, roles, removed),
    ]
    return Result(raw=raw, profiles=profiles, roles=roles, clean=clean,
                  log=log, answers=answers)


def render(result):
    """The whole run as one printable report."""
    return result.render()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        source = Path(argv[0])
    else:
        here = Path(__file__).resolve().parent
        candidates = [here / "prof-dataset.xlsx", here / "sample_survey.csv",
                      Path("prof-dataset.xlsx"), Path("sample_survey.csv")]
        source = next((path for path in candidates if path.exists()), None)
        if source is None:
            print("Usage: python answers.py <dataset.csv|dataset.xlsx>")
            return 1
    print(render(answer_all(source)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
