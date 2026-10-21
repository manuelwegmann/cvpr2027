"""Audit what the Merlin label values 0 / 1 / -1 actually mean, against the report text.

    python rsqr_eval/audit_labels.py --out runs/paper/label_audit.csv

`data/README.md` in the CT-CLIP checkout documents the label CSV as
"disease identifications from zero-shot evaluation ... based on positive/negative prompt
matching from the report findings: missing -1, negative 0, positive 1". Two things about
that need checking rather than believing, because the whole evaluation rests on them:

1. The labels are **machine-derived from report text**, not radiologist annotations. That
   is a silver standard and has to be reported as one.
2. "-1 = missing" is the claim that decides whether -1 can be folded into the negative
   class. If it is true, treating -1 as negative buys a much larger and more representative
   evaluation set. If it is false, doing so injects false negatives.

So for each condition this script asks, per label value, how often the report even mentions
the finding, and how often that mention sits behind a negation. The expected signature if
the README is right: label 1 -> mentioned, not negated; label 0 -> mentioned, negated;
label -1 -> not mentioned. Departures from that are the finding.

Keyword matching is deliberately crude and is a LOWER BOUND on contamination: it can only
detect a -1 scan whose report uses one of the listed surface forms, and the labeler is
demonstrably semantic (cardiomegaly is labelled 1 from "The heart is enlarged", where the
word never appears). Under-counting is the safe direction for the conclusion this feeds.
"""

import argparse
import re
import sys

import numpy as np
import pandas as pd

# Surface forms per condition. Only the conditions that enter the analysis are listed —
# the point is to characterise the label process where it matters, not to build a
# report-labelling system.
KEYWORDS = {
    "anasarca":                      r"anasarca|body wall edema|subcutaneous edema",
    "pleural_effusion":              r"pleural effusion",
    "atelectasis":                   r"atelecta",
    "hiatal_hernia":                 r"hiatal hernia",
    "ascites":                       r"ascites",
    "renal_cyst":                    r"renal cyst|cyst[^.]{0,30}kidney|kidney[^.]{0,30}cyst",
    "pancreatic_atrophy":            r"pancrea[^.]{0,40}atroph|atroph[^.]{0,40}pancrea",
    "cardiomegaly":                  r"cardiomegal|heart is enlarged|enlarged heart|heart size|cardiac enlargement",
    "submucosal_edema":              r"submucosal edema|bowel wall (edema|thickening)",
    "fracture":                      r"fracture",
    "gallstones":                    r"gallstone|cholelithias",
    "surgically_absent_gallbladder": r"cholecystectomy|status post chole|gallbladder[^.]{0,30}absent|absent[^.]{0,20}gallbladder",
    "splenomegaly":                  r"splenomegal|spleen is enlarged|enlarged spleen",
    "prostatomegaly":                r"prostatomegal|prostate is enlarged|enlarged prostate|prostatic enlargement",
    "renal_hypodensities":           r"hypodens[^.]{0,40}(kidney|renal)|(kidney|renal)[^.]{0,40}hypodens",
}

# Negation cue searched in the window preceding a keyword hit. Sentence-level, not a real
# NegEx implementation; see the module docstring on why approximate is acceptable here.
NEGATION = re.compile(r"\b(no|without|negative for|absence of|not|unremarkable|normal)\b", re.I)
NEG_WINDOW = 80


def audit(reports: pd.Series, labels: pd.DataFrame, conditions=None) -> pd.DataFrame:
    rows = []
    for cond, kw in KEYWORDS.items():
        if cond not in labels.columns:
            continue
        if conditions is not None and cond not in conditions:
            continue
        pat = re.compile(kw, re.I)
        for value in (1, 0, -1):
            ids = labels.index[labels[cond] == value].intersection(reports.index)
            if len(ids) == 0:
                continue
            text = reports.loc[ids]
            hit = text.str.contains(pat)
            negated = 0
            for t in text[hit]:
                for m in pat.finditer(t):
                    if NEGATION.search(t[max(0, m.start() - NEG_WINDOW):m.start()]):
                        negated += 1
                        break
            n_hit = int(hit.sum())
            rows.append(dict(
                condition=cond, label=value, n=len(ids),
                mentioned=n_hit, frac_mentioned=n_hit / len(ids),
                frac_mentioned_negated=(negated / n_hit) if n_hit else np.nan,
            ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctclip-repo", default="/home/nlr950/Dir/CT-CLIP")
    ap.add_argument("--reports", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reports_file = args.reports or f"{args.ctclip_repo}/data/reports_final.xlsx"
    labels_file = args.labels or f"{args.ctclip_repo}/data/zero_shot_findings_disease_cls.csv"

    r = pd.read_excel(reports_file)[["study id", "Findings"]]
    r["study id"] = r["study id"].astype(str)
    reports = r.set_index("study id")["Findings"].astype(str).str.replace(r"\s+", " ", regex=True)

    lab = pd.read_csv(labels_file)
    id_col = next(c for c in ["study id", "VolumeName", "StudyInstanceUID"] if c in lab.columns)
    lab[id_col] = lab[id_col].astype(str)
    lab = lab.set_index(id_col)

    joined = reports.index.intersection(lab.index)
    print(f"[audit] reports={len(reports)} labels={len(lab)} joined={len(joined)}")

    df = audit(reports, lab)
    df.to_csv(args.out, index=False)
    print(f"[audit] wrote {args.out} ({len(df)} rows)\n")

    print(f"{'condition':32s}{'label':>6}{'n':>8}{'mentioned':>11}{'of those, negated':>19}")
    for cond in df.condition.unique():
        for _, row in df[df.condition == cond].iterrows():
            neg = "-" if np.isnan(row.frac_mentioned_negated) else f"{row.frac_mentioned_negated:.1%}"
            print(f"{row.condition if row.label == 1 else '':32s}{row.label:6.0f}"
                  f"{row.n:8.0f}{row.frac_mentioned:10.1%}{neg:>19}")

    # The number that decides the -1 policy: a -1 scan whose report affirmatively states the
    # finding is a positive that folding -1 into the negative class would mislabel.
    m1 = df[df.label == -1].copy()
    m1["affirmative"] = m1.frac_mentioned * (1 - m1.frac_mentioned_negated.fillna(0))
    m1 = m1.sort_values("affirmative", ascending=False)
    print("\n[audit] lower bound on affirmative findings hidden inside label -1:")
    for _, row in m1.iterrows():
        print(f"    {row.condition:32s}{row.affirmative:7.1%}  "
              f"({row.affirmative * row.n:,.0f} of {row.n:,.0f} scans)")


if __name__ == "__main__":
    sys.exit(main())
