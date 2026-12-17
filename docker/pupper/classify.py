"""Classify Debian packages by their copyright files into licence classes, for the Pupper's licence lists
(docker/pupper/licences.sh): recorded for third-party licence auditing (see NOTICE); informational only.

The classes are: a,
permissive (BSD-2/3, MIT, Expat, ISC, Zlib, Apache-2.0, PSF, BSL-1.0, public domain, MPL-2.0 at file level); b, LGPL,
for dynamically linked libraries; c, everything else, case by case (GPL, a licence with an exception, a copyright file
that is not machine-readable); d, documentation (GFDL, CC-BY-SA, a man page).

stdin: one package name per line. stdout, tab-separated: package, version, class, the main licence, and the other
stanzas' licences that are not class a ("review: ..."), or the reason a file cannot be read mechanically.

A DEP-5 file covers every file of the source package, build scripts and tests included, so the package's class is
its `Files: *` stanza's licence (the first stanza if none is `*`); the other stanzas' GPL files are listed for review,
since most never reach the binary package. An expression's alternatives (`or`) take the best class, its conjuncts
(`and`, `,`) the worst. A copyright file that is not DEP-5, or a licence name not known here, is class c: review.
"""
import re
import subprocess
import sys
from pathlib import Path

A = re.compile(r"^(bsd|0bsd|mit|expat|x11|isc|zlib|apache|psf|python|bsl|boost|public[- ]domain|pd\b|cc0|mpl-2|unicode|"
               r"icu|ftl|libpng|ijg|unlicense|curl|openssl|ssleay|permissive|wtfpl|hpnd|bzip2|ntp|tcl|sgi|libtiff|fsfap|"
               r"fsful|fsfullr|other-bsd|ofl|bitstream|afl|zpl|w3c|ruby|beerware|lgpl-?\S* or (bsd|mit|expat|apache)|"
               r"stereo_calib_permissive|ncsa|info-zip|imagemagick|libtool|gpl[-0-9.+]* with (gcc|runtime|"
               r"linux-syscall-note|autoconf|bison|libtool|font|gcc-runtime)[- ]?\S* exception)")
B = re.compile(r"^lgpl")
DOCS = re.compile(r"^(gfdl|cc-by|man-page|docs?$)")


def cls_of(expr: str) -> str:
    e = expr.strip().lower()
    alts = [a.strip() for a in re.split(r"\s+or\s+", e) if a.strip()]
    if len(alts) > 1:
        return min(cls_of_conj(a) for a in alts)
    return cls_of_conj(e)


def cls_of_conj(e: str) -> str:
    parts = [p.strip() for p in re.split(r"\s+and\s+|,\s*", e) if p.strip()]
    return max((cls_of_one(p) for p in parts), default="c")


def cls_of_one(p: str) -> str:
    if A.match(p):
        return "a"
    if B.match(p) and "exception" not in p:
        return "b"
    if DOCS.match(p):
        return "d"  # documentation (GFDL, CC-BY-SA, a man page): not linked; reported, never gating
    return "c"


def stanzas(text: str) -> list[dict]:
    out, cur, key = [], {}, None
    for line in text.splitlines():
        if not line.strip():
            if cur:
                out.append(cur)
            cur, key = {}, None
        elif line[0] in " \t":
            continue
        elif ":" in line:
            key, _, val = line.partition(":")
            cur[key.strip().lower()] = val.strip()
    if cur:
        out.append(cur)
    return out


def classify(pkg: str) -> str:
    q = subprocess.run(["dpkg-query", "-W", "-f=${Version}\t${source:Package}", pkg], capture_output=True, text=True)
    ver, _, src = q.stdout.partition("\t")
    f = Path(f"/usr/share/doc/{pkg}/copyright")
    if not f.exists() and src and Path(f"/usr/share/doc/{src}/copyright").exists():
        f = Path(f"/usr/share/doc/{src}/copyright")
    if not f.exists():
        return f"{pkg}\t{ver}\tc\t(no copyright file)\t"
    text = f.read_text(errors="replace")
    if not re.search(r"^Format:.*copyright-format", text, re.M | re.I):
        names = sorted(set(m.group(0).strip() for m in re.finditer(
            r"\b(L?GPL|GNU (Lesser )?General Public License|BSD|MIT|Apache|ISC|zlib|MPL|public domain)[^\n.;]{0,20}",
            text)))[:4]
        return f"{pkg}\t{ver}\tc\t(not machine-readable)\t{'; '.join(names)}"
    st = [s for s in stanzas(text) if "files" in s and "license" in s]
    if not st:
        return f"{pkg}\t{ver}\tc\t(no Files stanza)\t"
    main = next((s for s in st if (s["files"].split() or [""])[0] == "*"), st[0])  # patterns may start a line down
    review = sorted({s["license"] for s in st if s is not main and cls_of(s["license"]) == "c"})
    return f"{pkg}\t{ver}\t{cls_of(main['license'])}\t{main['license']}\t{'; '.join(review)}"


for line in sys.stdin:
    if line.split():
        print(classify(line.split()[0]))
