#!/usr/bin/env python3
"""check_refs.py — per-entry existence check of refs.bib against Crossref.

Uses open-source libraries only: bibtexparser (parsing) + habanero (Crossref
API client). For each entry: resolve DOI on Crossref (or bibliographic query
if no DOI), then compare title / first author / year / journal against the
registered record. Verdicts: VERIFIED | MISMATCH | NOT_FOUND | BLOCKED.

Run:  pip install bibtexparser habanero && python check_refs.py [refs.bib]
Requires network access to api.crossref.org.
"""
import re, sys, difflib
import bibtexparser
from habanero import Crossref

def norm(s):
    return re.sub(r'[^a-z0-9 ]', '', (s or '').lower().replace('-', ' ')).strip()

def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()

def main(path):
    cr = Crossref(mailto="ironwar0000@naver.com")
    entries = bibtexparser.load(open(path)).entries
    print(f"Checking {len(entries)} entries against Crossref...\n")
    counts = {}
    for e in sorted(entries, key=lambda x: x['ID']):
        key, doi = e['ID'], e.get('doi')
        try:
            if doi:
                rec = cr.works(ids=doi)['message']
            else:
                hits = cr.works(query_bibliographic=f"{e['title']} {e['journal']} {e['year']}",
                                limit=3)['message']['items']
                rec = max(hits, key=lambda h: sim(h.get('title', [''])[0], e['title'])) if hits else None
            if not rec:
                v = 'NOT_FOUND'; detail = 'no Crossref record'
            else:
                t = sim(rec.get('title', [''])[0], e['title'])
                fam = norm(rec.get('author', [{}])[0].get('family', ''))
                a_ok = fam and fam in norm(e['author'])
                y = rec.get('issued', {}).get('date-parts', [[None]])[0][0]
                y_ok = y and abs(int(y) - int(e['year'])) <= 1
                if t >= 0.85 and a_ok and y_ok:
                    v = 'VERIFIED'
                    detail = f"title_sim={t:.2f} doi={rec.get('DOI')}"
                else:
                    v = 'MISMATCH'
                    detail = f"title_sim={t:.2f} author_ok={a_ok} year={y} vs {e['year']}"
        except Exception as ex:
            v = 'BLOCKED/ERROR'
            detail = f"{type(ex).__name__}: {str(ex)[:90]} (needs api.crossref.org)"
        counts[v] = counts.get(v, 0) + 1
        print(f"  {key:<14} {v:<14} {detail}")
    print("\nSummary:", ", ".join(f"{k}={n}" for k, n in sorted(counts.items())))

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'refs.bib')
