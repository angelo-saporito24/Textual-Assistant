"""
build_glosses.py — Build data/glosses.json: {lemma: [english gloss words]}.

Source: gcelano/LSJ_GreekUnicode (Unicode-headword conversion of the Perseus
LSJ; CC BY-NC-SA).  For each LSJ entry we take the headword (Unicode, matches
Morpheus lemmas) and the words inside <tr> translation tags, stopword-filtered.
This map lets the reader align a Greek word to its English counterpart by lemma.
"""
import os, re, json, sys, tempfile, urllib.request
from pathlib import Path
from collections import defaultdict

BASE = "https://raw.githubusercontent.com/gcelano/LSJ_GreekUnicode/master/grc.lsj.perseus-eng{}.xml"
OUT = Path(sys.argv[1] if len(sys.argv) > 1
           else Path(__file__).resolve().parent / "data" / "glosses.json")

STOP = set("""a an the of to and or but in on at by for with as that this these those it its
he she they them his her their we us you your i me my one be is are was were been being am
not no nor so if than then from into out up down over under again about which who whom whose
what when where esp cf etc v pl sg abs med pass aor impf fut pf gen dat acc nom voc sc viz
eg ie ibid al sim prob perh freq comp Sup dim""".split())

GREEK = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
ENTRY = re.compile(r'<entryFree\b[^>]*\bkey="([^"]*)"[^>]*>(.*?)</entryFree>', re.S)
TR = re.compile(r'<tr\b[^>]*>(.*?)</tr>', re.S)
TAG = re.compile(r'<[^>]+>')

def clean_headword(k):
    k = re.sub(r'\d+$', '', k).strip().strip(',').strip()
    return k if GREEK.search(k) else None

def gloss_words(body):
    out = []
    for tr in TR.findall(body):
        txt = TAG.sub(' ', tr)
        for w in re.split(r"[^A-Za-z']+", txt):
            w = w.strip("'").lower()
            if len(w) >= 2 and w not in STOP and w.isalpha():
                out.append(w)
    return out

def main():
    glosses = defaultdict(set)
    log = open(os.path.join(tempfile.gettempdir(), "gloss_build.log"), "w")
    def say(m):
        log.write(m + "\n"); log.flush()
    say("starting gloss build")
    for n in range(1, 28):
        url = BASE.format(n)
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                xml = r.read().decode("utf-8", "replace")
        except Exception as e:
            say(f"eng{n}: FETCH FAILED {e}")
            continue
        cnt = 0
        for key, body in ENTRY.findall(xml):
            hw = clean_headword(key)
            if not hw:
                continue
            gw = gloss_words(body)
            if gw:
                glosses[hw].update(gw[:25])
                cnt += 1
        say(f"eng{n}: {len(xml)//1024}KB, +{cnt} entries, total lemmas={len(glosses)}")
        del xml
    # serialize (cap words per lemma, sort for determinism)
    final = {k: sorted(v)[:25] for k, v in glosses.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(final, ensure_ascii=False), encoding="utf-8")
    say(f"DONE: {len(final)} lemmas → {OUT} ({OUT.stat().st_size//1024}KB)")

if __name__ == "__main__":
    main()
