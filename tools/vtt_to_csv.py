"""Turn a YouTube .vtt/.srt subtitle file into the yt-dict sentence CSV.

Usage: python3 vtt_to_csv.py subtitles.vtt out.csv
Columns: i, start_ms, end_ms, text  (same sentence rules as index.html)
"""
import csv
import html
import re
import sys

TERM = re.compile(r'[.!?…]["\'”’)\]]*\s*$')
SOFT = re.compile(r'[,;:]["\'”’)\]]*\s*$')
PIECE = re.compile(r'[^.!?…,;:]+[.!?…,;:]+["\'”’)\]]*\s*|[^.!?…,;:]+$')


def to_sec(t):
    parts = t.replace(',', '.').split(':')
    s = 0.0
    for p in parts:
        s = s * 60 + float(p)
    return s


def parse(raw):
    raw = raw.replace('\r', '').replace(' ', ' ').strip()
    segs, prev_last = [], ''
    for blk in re.split(r'\n\s*\n', raw):
        lines = blk.split('\n')
        k = next((i for i, l in enumerate(lines) if '-->' in l), -1)
        if k < 0:
            continue
        a, b = lines[k].split('-->')
        text = [html.unescape(re.sub(r'<[^>]+>', '', l)).replace(' ', ' ').strip() for l in lines[k + 1:]]
        text = [t for t in text if t]
        if text and text[0] == prev_last:  # rolling auto-captions
            text = text[1:]
        if not text:
            continue
        prev_last = text[-1]
        segs.append({'s': to_sec(a.strip()), 'e': to_sec(b.strip().split()[0]), 't': ' '.join(text)})
    out = []
    for x in segs:
        t = re.sub(r'\[[^\]]*\]|\([^)]*music[^)]*\)|♪', ' ', x['t'], flags=re.I)
        t = re.sub(r'\s+', ' ', t).strip()
        if t:
            out.append({**x, 't': t})
    for i, x in enumerate(out):
        if x['e'] <= x['s']:
            x['e'] = out[i + 1]['s'] if i + 1 < len(out) else x['s'] + 4
    return out


def sentences(segs):
    words = sum(len(x['t'].split(' ')) for x in segs)
    marks = sum(len(re.findall(r'[.!?…]', x['t'])) for x in segs)
    if marks < words / 45:  # no punctuation (auto captions): one caption line = one sentence
        return [dict(x) for x in segs]
    out, c = [], None
    for x in segs:
        end = max(x['e'], x['s'] + 0.3)
        L, o = len(x['t']), 0
        for p in PIECE.findall(x['t']):
            t0 = x['s'] + (end - x['s']) * o / L
            t1 = x['s'] + (end - x['s']) * (o + len(p)) / L
            o += len(p)
            if c is None:
                c = {'s': t0, 't': ''}
            c['t'] += (' ' if c['t'] else '') + p.strip()
            if TERM.search(p) or (SOFT.search(p) and len(c['t'].split(' ')) >= 18):
                c['e'] = t1
                out.append(c)
                c = None
        if c and len(c['t'].split(' ')) >= 28:
            c['e'] = end
            out.append(c)
            c = None
    if c:
        c['e'] = segs[-1]['e']
        out.append(c)
    return [x for x in out if x['t'].strip()]


def main():
    segs = parse(open(sys.argv[1], encoding='utf-8').read())
    sents = sentences(segs)
    with open(sys.argv[2], 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['i', 'start_ms', 'end_ms', 'text'])
        for i, s in enumerate(sents, 1):
            w.writerow([i, round(max(0, s['s'] - 0.15) * 1000), round((s['e'] + 0.2) * 1000), s['t']])
    print(len(sents), 'sentences')


if __name__ == '__main__':
    main()
