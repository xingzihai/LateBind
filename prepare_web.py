"""Split export.py's self-contained page into a local, no-server web app."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    web = ROOT / 'web'
    web.mkdir(exist_ok=True)
    page = (ROOT / 'LateBind-Poetry-V4.html').read_text(encoding='utf-8')
    match = re.search(r'<script type="application/octet-stream" id="blob">([A-Za-z0-9+/=]+)</script>', page)
    if not match:
        raise ValueError('Missing embedded model in the standalone HTML')
    data = match.group(1)
    step = 5_000_000
    tags = ['<script>const packedWeights = [];</script>']
    for i in range(0, len(data), step):
        name = f'weights-{i // step:02d}.js'
        src = f'packedWeights.push("{data[i:i+step]}");\n'
        (web / name).write_text(src, encoding='ascii')
        tags.append(f'<script src="{name}"></script>')
    page = page[:match.start()] + '\n'.join(tags) + page[match.end():]
    page = page.replace("script-src 'unsafe-inline'", "script-src 'self' 'unsafe-inline'")
    page = page.replace("document.getElementById('blob').textContent.trim()", "packedWeights.join('')")
    page = page.replace(' unpack();fill(', f""" if (packedWeights.length !== {len(tags)-1}) {{
  el('msg').textContent='没有读到完整模型。请下载并解压整个 web 文件夹，再打开 index.html。';
  el('go').textContent='缺少权重文件';return;
 }}
 unpack();packedWeights.length=0;fill(""")
    (web / 'index.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    main()
