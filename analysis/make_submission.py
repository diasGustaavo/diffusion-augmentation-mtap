"""Build the flat Editorial Manager package (no subfolders, bibliography inlined in citation order).

Run manuscript/r2/build.sh first. Output: submission/ with artigo_mtap.tex, its inputs under unique flat
names, figures, sn-jnl.cls, and the .bib for reference.
"""
import re
import shutil
import subprocess
from pathlib import Path

SRC = Path(__file__).parent / 'manuscript' / 'r2'
OUT = Path(__file__).parent / 'submission'
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()


def flat(rel):
    p = Path(rel)
    return p.name if p.parent == Path('.') else f"{p.parent.name.replace('generated_', '')}_{p.name}"


def convert(text):
    def inp(m):
        rel = m.group(1) if m.group(1).endswith('.tex') else m.group(1) + '.tex'
        (OUT / flat(rel)).write_text(convert((SRC / rel).read_text()))
        return '\\input{' + flat(rel) + '}'
    text = re.sub(r'\\input\{([^}]+)\}', inp, text)

    def fig(m):
        rel = m.group(2)
        shutil.copy(SRC / rel, OUT / flat(rel))
        return m.group(1) + '{' + flat(rel) + '}'
    return re.sub(r'(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}', fig, text)


main = convert((SRC / 'artigo_mtap.tex').read_text())
bbl = (SRC / 'artigo_mtap.bbl').read_text()
assert main.count('\\bibliography{artigo_mtap}') == 1
main = main.replace('\\bibliography{artigo_mtap}', '% References in order of first citation (generated with BibTeX from artigo_mtap.bib).\n' + bbl)
(OUT / 'artigo_mtap.tex').write_text(main)
for name in ('sn-jnl.cls', 'artigo_mtap.bib'):
    shutil.copy(SRC / name, OUT / name)
for _ in range(3):
    subprocess.run(['pdflatex', '-interaction=nonstopmode', 'artigo_mtap.tex'], cwd=OUT, stdout=subprocess.DEVNULL)
log = (OUT / 'artigo_mtap.log').read_text(errors='ignore')
print('files:', len(list(OUT.iterdir())), '| undefined:', log.count('undefined'), '| errors:', len(re.findall(r'^!', log, flags=re.M)))
for junk in ('aux', 'log', 'out', 'toc'):
    for f in OUT.glob(f'*.{junk}'):
        f.unlink()
