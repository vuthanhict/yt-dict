"""Build yt-dict sentences with word-level timing.

Timing comes from YouTube's speech-recognition track (json3, one start time per word).
Text comes from a punctuated caption file when there is one (--text), otherwise from the
recognised words, corrected and punctuated by an AI pass (--ai).

  python3 build_sentences.py --asr asr.en.json3 [--text captions.vtt] [--ai ai.json] out.csv
  python3 build_sentences.py --asr asr.en.json3 --dump words.txt     # numbered words for the AI pass
  python3 build_sentences.py --asr ... [--text ...] [--ai ai.json]   # no out.csv: print sentences with word numbers

ai.json (all keys optional, indices are word numbers from --dump):
  {"fix": {"41": "Nikolai"},          # replace a word
   "punct": {"12": ".", "30": "?"},   # punctuation to put after a word
   "breaks": [12, 30, 55],            # sentence ends after these words (overrides the rules)
   "add_breaks": [7],                 # extra sentence ends on top of the rules
   "no_breaks": [19],                 # remove a rule break after this word (join two sentences)
   "drop": [0, 1]}                    # words to ignore (fillers, music tags)
With --text, indices in add_breaks/no_breaks are caption-word numbers from --dump.
"""
import argparse
import csv
import difflib
import html
import json
import re

END = re.compile(r'[.!?…]["\'”’)\]]*$')
SOFT = re.compile(r'[,;:—–-]["\'”’)\]]*$')
MAX_WORDS = 22


def norm(w):
    w = w.lower().replace('’', "'").replace('‘', "'")
    return re.sub(r"[^\w']+", '', w).strip("'")


# ---------- sources ----------
def read_asr(path):
    d = json.load(open(path, encoding='utf-8'))
    words = []
    for ev in d.get('events', []):
        t0 = ev.get('tStartMs', 0)
        for sg in ev.get('segs', []) or []:
            w = (sg.get('utf8') or '').strip()
            if not w or w.startswith('['):
                continue
            words.append({'w': w, 's': (t0 + sg.get('tOffsetMs', 0)) / 1000})
    words.sort(key=lambda x: x['s'])
    for i, x in enumerate(words):
        nxt = words[i + 1]['s'] if i + 1 < len(words) else x['s'] + 1.0
        x['e'] = min(nxt, x['s'] + max(0.25, 0.065 * len(x['w']) + 0.12))
    return words


def read_text(path):
    raw = open(path, encoding='utf-8').read().replace('\r', '')
    if '-->' not in raw:
        return raw.split()
    lines, prev = [], ''
    for blk in re.split(r'\n\s*\n', raw):
        L = blk.split('\n')
        k = next((i for i, l in enumerate(L) if '-->' in l), -1)
        if k < 0:
            continue
        t = [html.unescape(re.sub(r'<[^>]+>', '', l)).replace(' ', ' ').strip() for l in L[k + 1:]]
        t = [x for x in t if x]
        if t and t[0] == prev:
            t = t[1:]
        if t:
            prev = t[-1]
            lines += t
    text = ' '.join(lines)
    text = re.sub(r'\[[^\]]*\]|♪', ' ', text)
    return text.split()


def has_punct(tokens):
    marks = sum(1 for t in tokens if END.search(t))
    return marks >= len(tokens) / 40


# ---------- alignment ----------
def align(tokens, words):
    """Give every display token a start/end from the recognised words."""
    a = [norm(t) for t in tokens]
    b = [norm(w['w']) for w in words]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    times = [None] * len(tokens)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            w = words[blk.b + k]
            times[blk.a + k] = [w['s'], w['e']]
    # fill gaps by spreading unmatched tokens between their matched neighbours
    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else (times[j][0] - 0.4 * (j - i) if j < len(times) else 0)
        right = times[j][0] if j < len(times) else left + 0.4 * (j - i)
        # unmatched words sit right after the last matched word (a long gap is a pause, not slow speech)
        step = min(0.4, max(0.0, right - left) / (j - i))
        if i == 0 and j < len(times):
            left = right - step * (j - i)
        for k in range(i, j):
            times[k] = [left + step * (k - i), left + step * (k - i + 1)]
        i = j
    matched = sum(blk.size for blk in sm.get_matching_blocks())
    return times, matched / max(1, len(tokens))


# ---------- segmentation ----------
def split_rules(tokens, times):
    groups, cur = [], []
    for i, t in enumerate(tokens):
        cur.append(i)
        nxt_gap = times[i + 1][0] - times[i][1] if i + 1 < len(tokens) else 0
        if END.search(t) or (nxt_gap > 1.2 and len(cur) >= 3):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    # dialogue tags ("he said.") and lowercase starts belong to the sentence before
    merged = []
    for g in groups:
        first = tokens[g[0]].lstrip('“"\'‘(')
        if merged and first[:1].islower() and len(merged[-1]) + len(g) <= MAX_WORDS + 8:
            merged[-1] += g
        else:
            merged.append(g)
    # long sentences: split at the longest pause, preferring commas
    out = []
    stack = merged[::-1]
    while stack:
        g = stack.pop()
        if len(g) <= MAX_WORDS:
            out.append(g)
            continue
        best, score = None, 0
        for k in range(3, len(g) - 3):
            i = g[k - 1]
            gap = times[g[k]][0] - times[i][1]
            sc = gap + (0.5 if SOFT.search(tokens[i]) or END.search(tokens[i]) else 0)
            if sc > score:
                best, score = k, sc
        if best is None or score < 0.25:
            out.append(g)
            continue
        stack += [g[best:], g[:best]]
    return out


def build(tokens, times, breaks=None, add=(), remove=()):
    groups = []
    if breaks is not None:
        cur = []
        for i in range(len(tokens)):
            cur.append(i)
            if i in breaks:
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
    else:
        groups = split_rules(tokens, times)
        if add or remove:
            ends = {g[-1] for g in groups} | set(add)
            ends -= set(remove)
            groups, cur = [], []
            for i in range(len(tokens)):
                cur.append(i)
                if i in ends:
                    groups.append(cur)
                    cur = []
            if cur:
                groups.append(cur)
    sents = []
    for n, g in enumerate(groups):
        s = times[g[0]][0] - 0.15
        e = times[g[-1]][1] + 0.3
        if sents:
            s = max(s, sents[-1]['last'] + 0.02)
        if n + 1 < len(groups):
            e = min(e, times[groups[n + 1][0]][0] - 0.03)
        e = max(e, s + 0.4)
        sents.append({'s': max(0, s), 'e': e, 'last': times[g[-1]][1], 'a': g[0], 'b': g[-1],
                      't': ' '.join(tokens[i] for i in g)})
    return sents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--asr', required=True)
    ap.add_argument('--text')
    ap.add_argument('--ai')
    ap.add_argument('--dump')
    ap.add_argument('out', nargs='?')
    a = ap.parse_args()
    words = read_asr(a.asr)
    if a.dump and a.text:
        tokens = read_text(a.text)
        times, _ = align(tokens, words)
        ends = {g[-1] for g in split_rules(tokens, times)}
        with open(a.dump, 'w', encoding='utf-8') as f:
            for i, t in enumerate(tokens):
                f.write(f'{i}\t{times[i][0]:.2f}\t{t}{"  ||" if i in ends else ""}\n')
        print(len(tokens), 'caption words ->', a.dump, '(|| = current sentence end)')
        return
    if a.dump:
        with open(a.dump, 'w', encoding='utf-8') as f:
            for i, w in enumerate(words):
                f.write(f'{i}\t{w["s"]:.2f}\t{w["w"]}\n')
        print(len(words), 'words ->', a.dump)
        return
    ai = json.load(open(a.ai, encoding='utf-8')) if a.ai else {}
    text = read_text(a.text) if a.text else None
    if text and has_punct(text):
        tokens, mode = text, 'caption text + word timing'
        times, cover = align(tokens, words)
    else:
        drop = set(ai.get('drop', []))
        keep = [i for i in range(len(words)) if i not in drop]
        fix, punct = ai.get('fix', {}), ai.get('punct', {})
        tokens = [fix.get(str(i), words[i]['w']) + punct.get(str(i), '') for i in keep]
        times = [[words[i]['s'], words[i]['e']] for i in keep]
        cover, mode = 1.0, 'AI-corrected speech recognition' if ai else 'speech recognition only'
        br = ai.get('breaks')
        if br is not None:
            pos = {orig: k for k, orig in enumerate(keep)}
            ai['_breaks'] = {pos[b] for b in br if b in pos}
    sents = build(tokens, times, ai.get('_breaks'), ai.get('add_breaks', []), ai.get('no_breaks', []))
    if mode != 'caption text + word timing':  # recognised words have no capitals of their own
        for x in sents:
            x['t'] = x['t'][:1].upper() + x['t'][1:]
    if not a.out:
        for x in sents:
            print(f"{x['a']}-{x['b']} ({x['b'] - x['a'] + 1}w {x['s']:.1f}s): {x['t']}")
        return
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['i', 'start_ms', 'end_ms', 'text'])
        for i, x in enumerate(sents, 1):
            w.writerow([i, round(x['s'] * 1000), round(x['e'] * 1000), x['t']])
    lens = [len(x['t'].split()) for x in sents]
    print(f'{mode}: {len(sents)} sentences, words matched {cover:.0%}, '
          f'avg {sum(lens)/len(lens):.1f} words, max {max(lens)}')


if __name__ == '__main__':
    main()
