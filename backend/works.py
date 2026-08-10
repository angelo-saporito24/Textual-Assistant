"""works.py — registry of readable works for the multi-work reader.

Keyed by a short slug that is used both in the API (`/api/work?id=<slug>`) and as
the data filename stem (`data/<slug>.json`, `data/<slug>_en.json`).  Every entry
is a Perseus canonical text; the Greek and English editions share the same
Stephanus milestone structure, so one parser (parse_ion.parse_tei) handles both.

The first wave is Plato only, chosen from the SPhilBerta embedding graph: the
works closest to the Ion *and* most central overall (Phaedrus, Meno, Apology,
Symposium, Republic), so the Ion's existing cross-work links become navigable
immediately.  Aristotle works (Bekker numbering, different div structure) are a
later wave and are intentionally not listed yet.
"""

GRC_EDITION = "perseus-grc2"
ENG_EDITION = "perseus-eng2"

# slug -> metadata.  `order` controls display order in the picker.
WORKS = {
    "ion":       {"cts": "tlg0059.tlg027", "author": "Plato", "title": "Ion",       "order": 0},
    "meno":      {"cts": "tlg0059.tlg024", "author": "Plato", "title": "Meno",      "order": 1},
    "apology":   {"cts": "tlg0059.tlg002", "author": "Plato", "title": "Apology",   "order": 2},
    "symposium": {"cts": "tlg0059.tlg011", "author": "Plato", "title": "Symposium", "order": 3},
    "phaedrus":  {"cts": "tlg0059.tlg012", "author": "Plato", "title": "Phaedrus",  "order": 4},
    "republic":  {"cts": "tlg0059.tlg030", "author": "Plato", "title": "Republic",  "order": 5},
    "phaedo":    {"cts": "tlg0059.tlg004", "author": "Plato", "title": "Phaedo",    "order": 6},
    "sophist":   {"cts": "tlg0059.tlg007", "author": "Plato", "title": "Sophist",   "order": 7},
    "timaeus":   {"cts": "tlg0059.tlg031", "author": "Plato", "title": "Timaeus",   "order": 8},
    # Aristotle — Bekker-cited treatises (already in the LDA + embedding index)
    "nicomachean_ethics": {"cts": "tlg0086.tlg010", "author": "Aristotle", "title": "Nicomachean Ethics", "scheme": "bekker", "order": 9},
    "metaphysics":        {"cts": "tlg0086.tlg025", "author": "Aristotle", "title": "Metaphysics",         "scheme": "bekker", "order": 10},
    "poetics":            {"cts": "tlg0086.tlg034", "author": "Aristotle", "title": "Poetics",             "scheme": "bekker", "order": 11},
    # Works with hand-annotated gold treebanks, so lemma accuracy is measurable
    # on them (see validate_gold.py).  Euthyphro is perseus-grc1 — which is also
    # the edition AGDT annotated, so the gold aligns to our text almost exactly.
    "euthyphro":          {"cts": "tlg0059.tlg001", "author": "Plato",     "title": "Euthyphro",
                           "grc_edition": "perseus-grc1", "order": 12},
    "politics":           {"cts": "tlg0086.tlg035", "author": "Aristotle", "title": "Politics",
                           "scheme": "bekker", "order": 13},
    # Verse — line-structured TEI (<l n=>) cited book.line.  The Greek is anchored
    # per line but the facing Loeb prose only anchors ~every 5th line, so the Greek
    # is grouped to the translation's anchors (see parse_ion.verse_anchors).
    # Both epics are also complete in the AGDT gold treebank: 232k hand-annotated
    # tokens, an order of magnitude more than all the prose gold combined.
    "iliad":              {"cts": "tlg0012.tlg001", "author": "Homer", "title": "Iliad",
                           "scheme": "verse", "eng_edition": "perseus-eng3",
                           "prior": "verse", "order": 14},
    "odyssey":            {"cts": "tlg0012.tlg002", "author": "Homer", "title": "Odyssey",
                           "scheme": "verse", "eng_edition": "perseus-eng3",
                           "prior": "verse", "order": 15},
    # --- expansion: the rest of the Platonic corpus available in canonical-greekLit
    # (all Stephanus prose with a perseus-eng2 facing translation) plus the three
    # further Aristotle treatises that actually have Greek TEI there.  Physics,
    # De Anima, the Categories, the Analytics and De Caelo are NOT in
    # canonical-greekLit at all — those need First1KGreek.
    "crito":                {"cts": "tlg0059.tlg003", "author": "Plato", "title": "Crito", "order": 16},
    "cratylus":             {"cts": "tlg0059.tlg005", "author": "Plato", "title": "Cratylus", "order": 17},
    "theaetetus":           {"cts": "tlg0059.tlg006", "author": "Plato", "title": "Theaetetus", "order": 18},
    "statesman":            {"cts": "tlg0059.tlg008", "author": "Plato", "title": "Statesman", "order": 19},
    "parmenides":           {"cts": "tlg0059.tlg009", "author": "Plato", "title": "Parmenides", "order": 20},
    "philebus":             {"cts": "tlg0059.tlg010", "author": "Plato", "title": "Philebus", "order": 21},
    "alcibiades1":          {"cts": "tlg0059.tlg013", "author": "Plato", "title": "Alcibiades I", "order": 22},
    "alcibiades2":          {"cts": "tlg0059.tlg014", "author": "Plato", "title": "Alcibiades II", "order": 23},
    "hipparchus":           {"cts": "tlg0059.tlg015", "author": "Plato", "title": "Hipparchus", "order": 24},
    "lovers":               {"cts": "tlg0059.tlg016", "author": "Plato", "title": "Rival Lovers", "order": 25},
    "theages":              {"cts": "tlg0059.tlg017", "author": "Plato", "title": "Theages", "order": 26},
    "charmides":            {"cts": "tlg0059.tlg018", "author": "Plato", "title": "Charmides", "order": 27},
    "laches":               {"cts": "tlg0059.tlg019", "author": "Plato", "title": "Laches", "order": 28},
    "lysis":                {"cts": "tlg0059.tlg020", "author": "Plato", "title": "Lysis", "order": 29},
    "euthydemus":           {"cts": "tlg0059.tlg021", "author": "Plato", "title": "Euthydemus", "order": 30},
    "protagoras":           {"cts": "tlg0059.tlg022", "author": "Plato", "title": "Protagoras", "order": 31},
    "gorgias":              {"cts": "tlg0059.tlg023", "author": "Plato", "title": "Gorgias", "order": 32},
    "hippias_major":        {"cts": "tlg0059.tlg025", "author": "Plato", "title": "Hippias Major", "order": 33},
    "hippias_minor":        {"cts": "tlg0059.tlg026", "author": "Plato", "title": "Hippias Minor", "order": 34},
    "menexenus":            {"cts": "tlg0059.tlg028", "author": "Plato", "title": "Menexenus", "order": 35},
    "clitophon":            {"cts": "tlg0059.tlg029", "author": "Plato", "title": "Clitophon", "order": 36},
    "critias":              {"cts": "tlg0059.tlg032", "author": "Plato", "title": "Critias", "order": 37},
    "minos":                {"cts": "tlg0059.tlg033", "author": "Plato", "title": "Minos", "order": 38},
    "laws":                 {"cts": "tlg0059.tlg034", "author": "Plato", "title": "Laws", "order": 39},
    "epinomis":             {"cts": "tlg0059.tlg035", "author": "Plato", "title": "Epinomis", "order": 40},
    "letters":              {"cts": "tlg0059.tlg036", "author": "Plato", "title": "Letters", "order": 41},
    "eudemian_ethics":      {"cts": "tlg0086.tlg009", "author": "Aristotle", "title": "Eudemian Ethics", "scheme": "bekker", "order": 42},
    "oeconomica":           {"cts": "tlg0086.tlg029", "author": "Aristotle", "title": "Oeconomica", "scheme": "bekker", "order": 43},
    "rhetoric":             {"cts": "tlg0086.tlg038", "author": "Aristotle", "title": "Rhetoric", "scheme": "bekker", "order": 44},
}

_RAW = ("https://raw.githubusercontent.com/PerseusDL/canonical-greekLit/master/"
        "data/{auth}/{work}/{cts}.{edition}.xml")


def raw_url(cts: str, edition: str) -> str:
    """Perseus GitHub raw URL for a given CTS id + edition (grc/eng)."""
    auth, work = cts.split(".")
    return _RAW.format(auth=auth, work=work, cts=cts, edition=edition)


def ordered_slugs():
    return [s for s, _ in sorted(WORKS.items(), key=lambda kv: kv[1]["order"])]
