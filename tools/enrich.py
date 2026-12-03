"""Enrich yt-dict sentences for study: word timing (karaoke), IPA, weak forms,
sentence stress, connected speech (linking, flap t, glides, t/d elision) and AI notes.

  python3 enrich.py --asr asr.en.json3 [--text captions.vtt] [--ai ai.json] [--notes notes.json] out.csv

notes.json (written by the AI pass, keys are sentence numbers from 1):
  {"ipa": {"gogol": "ˈɡoʊɡəl"},                       # IPA for names / words missing from CMUdict
   "s": {"7": {"n": [["a good person", "một người tốt"]], "p": "I want to + V: tôi muốn ..."}}}

CSV columns: i, start_ms, end_ms, text, words, ipa, vi, notes
  words = JSON [[start_ms, end_ms, "text", "ipa", stress, link], ...]
    stress: 0 weak/function word, 1 stressed, 2 main stress of the phrase
    link (to the next word): "" none, "l" consonant→vowel, "f" flap t, "j"/"w" glide, "e" t/d may drop
  vi is left empty: the Apps Script fills it with Google Translate on first read.

gloss.json (AI pass, keys are lower-case word forms as they appear in the video):
  {"considered": ["consider", "v", "cân nhắc, suy nghĩ kỹ", "to think carefully about something"]}
Each entry is stored once, in notes.g of the first sentence that uses the form, with the
dictionary IPA of the headword added: notes.g[form] = [lemma, pos, vi, en, ipa].
"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_sentences as bs  # noqa: E402

import cmudict  # pip install cmudict

CMU = cmudict.dict()
V = {'AA': 'ɑː', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔː', 'AW': 'aʊ', 'AY': 'aɪ', 'EH': 'e', 'ER': 'ɝ',
     'EY': 'eɪ', 'IH': 'ɪ', 'IY': 'iː', 'OW': 'oʊ', 'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'uː'}
C = {'B': 'b', 'CH': 'tʃ', 'D': 'd', 'DH': 'ð', 'F': 'f', 'G': 'ɡ', 'HH': 'h', 'JH': 'dʒ', 'K': 'k',
     'L': 'l', 'M': 'm', 'N': 'n', 'NG': 'ŋ', 'P': 'p', 'R': 'r', 'S': 's', 'SH': 'ʃ', 'T': 't',
     'TH': 'θ', 'V': 'v', 'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʒ'}
ONSET2 = {'PL', 'PR', 'BL', 'BR', 'TR', 'DR', 'KL', 'KR', 'GL', 'GR', 'FL', 'FR', 'THR', 'SHR',
          'SP', 'ST', 'SK', 'SM', 'SN', 'SL', 'SW', 'TW', 'KW', 'DW', 'PY', 'KY', 'BY', 'FY', 'MY', 'HHY'}

FUNCTION = set('''a an the and or but nor so yet to of in on at for from with by as into onto upon about
than then if because while when where though although that which who whom whose what this these those
there here i me my mine you your yours he him his she her hers it its we us our ours they them their
theirs myself yourself himself herself itself ourselves themselves one ones some any each every all
both am is are was were be been being have has had do does did will would shall should can could may
might must just very also too up out off over down not no such it's i'm we're you're they're he's
she's that's what's there's i've we've you've i'd we'd you'd he'd she'd i'll we'll you'll'''.split())
CONTENT_OVERRIDE = {"don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "isn't",
                    "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't", "shouldn't", "not", "no",
                    "never", "always", "only", "all"}
WEAK = {'a': 'ə', 'an': 'ən', 'the': 'ðə', 'and': 'ən', 'to': 'tə', 'of': 'əv', 'for': 'fɚ',
        'from': 'frəm', 'at': 'ət', 'can': 'kən', 'was': 'wəz', 'were': 'wɚ', 'have': 'həv',
        'has': 'həz', 'had': 'həd', 'are': 'ɚ', 'as': 'əz', 'some': 'səm', 'them': 'ðəm',
        'her': 'hɚ', 'but': 'bət', 'or': 'ɚ', 'your': 'jɚ', 'you': 'jə', 'than': 'ðən',
        'could': 'kəd', 'would': 'wəd', 'should': 'ʃəd', 'must': 'məst', 'do': 'də', 'does': 'dəz'}


def key(tok):
    return bs.norm(tok)


def phones(word, extra):
    k = key(word)
    if k in extra:
        return None, extra[k]
    p = CMU.get(k) or CMU.get(k.replace("'", ''))
    if not p and k.endswith("'s"):  # possessive: base + s/z/ɪz
        base, bfix = phones(word[:-2], extra)
        if bfix:
            return None, bfix + ('ɪz' if bfix[-1] in 'szʃʒ' else 's' if bfix[-1] in 'ptkfθ' else 'z')
        if base:
            last = base[-1]
            add = ['IH0', 'Z'] if last in ('S', 'Z', 'SH', 'ZH', 'CH', 'JH') else \
                  ['S'] if last in ('P', 'T', 'K', 'F', 'TH') else ['Z']
            return base + add, None
    if not p and '-' in word:
        parts = [CMU.get(bs.norm(x)) for x in word.split('-')]
        if all(parts):
            return sum((x[0] for x in parts), []), None
    return (p[0] if p else None), None


def to_ipa(ph):
    """ARPAbet -> IPA with a primary-stress mark for words of 2+ syllables."""
    syl = sum(1 for x in ph if x[-1].isdigit())
    out, cons = [], []
    for x in ph:
        base, st = (x[:-1], x[-1]) if x[-1].isdigit() else (x, None)
        if st is None:
            cons.append(base)
            continue
        v = V[base]
        if base == 'AH' and st == '0':
            v = 'ə'
        if base == 'ER' and st == '0':
            v = 'ɚ'
        if base in ('IH', 'IY') and st == '0' and x is ph[-1]:
            v = 'i'
        # stress mark goes before the onset of this syllable
        on = 0
        if cons:
            on = 1
            if len(cons) >= 2 and ''.join(cons[-2:]) in ONSET2:
                on = 2
            if len(cons) >= 3 and ''.join(cons[-3:]) in ('STR', 'SPR', 'SKR', 'SPL'):
                on = 3
            if not out:
                on = len(cons)
        coda, onset = cons[:len(cons) - on], cons[len(cons) - on:]
        out += [C[c] for c in coda]
        if st == '1' and syl > 1:
            out.append('ˈ')
        elif st == '2' and syl > 2:
            out.append('ˌ')
        out += [C[c] for c in onset] + [v]
        cons = []
    out += [C[c] for c in cons]
    return ''.join(out)


VOWEL_START = re.compile(r'^[ˈˌ]?[aeiouæɑɔəɛɪʊʌɝɚ]')


def analyse(tokens, times, a, b, extra):
    words = []
    for i in range(a, b + 1):
        t = tokens[i]
        k = key(t)
        ph, fixed = phones(t, extra)
        func = k in FUNCTION and k not in CONTENT_OVERRIDE
        ipa = fixed or (to_ipa(ph) if ph else '')
        if func and k in WEAK:
            ipa = WEAK[k]
            if k == 'the' and i < b:
                nph, nfix = phones(tokens[i + 1], extra)
                nipa = nfix or (to_ipa(nph) if nph else '')
                if VOWEL_START.match(nipa):
                    ipa = 'ði'
        words.append({'s': times[i][0], 'e': times[i][1], 't': t, 'k': k, 'ph': ph, 'ipa': ipa,
                      'st': 0 if func or not k else 1, 'link': ''})
    # main stress: last stressed word of each phrase (phrase ends at , . ? ! ; :)
    last = None
    for n, w in enumerate(words):
        if w['st']:
            last = n
        if re.search(r'[,.?!;:…—]["”’)\]]*$', w['t']) or n == len(words) - 1:
            if last is not None:
                words[last]['st'] = 2
            last = None
    # connected speech between neighbours in the same phrase, spoken without a pause
    for n in range(len(words) - 1):
        w, x = words[n], words[n + 1]
        if re.search(r'[,.?!;:…—"”]$', w['t']) or not w['ipa'] or not x['ipa']:
            continue
        if x['s'] - w['e'] > 0.25:
            continue
        end = w['ipa'].rstrip('ˈˌ')
        nxt_vowel = bool(VOWEL_START.match(x['ipa'])) and not x['ipa'].startswith(('j', 'w'))
        if nxt_vowel:
            if end.endswith('t') and len(end) > 1 and end[-2] in 'aeiouæɑɔəɛɪʊʌɝɚːr':
                w['link'] = 'f'
            elif end[-1] in 'iɪ' or end.endswith(('eɪ', 'aɪ', 'ɔɪ', 'iː')):
                w['link'] = 'j'
            elif end.endswith(('uː', 'oʊ', 'aʊ', 'ʊ')):
                w['link'] = 'w'
            elif end[-1] not in 'aeiouæɑɔəɛɪʊʌɝɚː':
                w['link'] = 'l'
        elif end[-1:] in 'td' and len(end) > 1 and end[-2] in 'snlfkpʃtʃ' and not nxt_vowel \
                and x['ipa'][:1] not in 'hj':
            w['link'] = 'e'
    return words


def sentence_ipa(words):
    out = []
    for n, w in enumerate(words):
        ipa = w['ipa'] or '…'
        if w['link'] == 'f':
            ipa = ipa[:-1] + 'ɾ'
        if w['link'] == 'e':
            ipa = ipa[:-1] + '(' + ipa[-1] + ')'
        out.append(ipa)
        if n < len(words) - 1:
            out.append({'l': '‿', 'f': '‿', 'j': '‿ʲ', 'w': '‿ʷ'}.get(w['link'], ' '))
    return '/' + ''.join(out) + '/'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--asr', required=True)
    ap.add_argument('--text')
    ap.add_argument('--ai')
    ap.add_argument('--notes')
    ap.add_argument('--gloss')
    ap.add_argument('out')
    a = ap.parse_args()
    words = bs.read_asr(a.asr)
    ai = json.load(open(a.ai, encoding='utf-8')) if a.ai else {}
    notes = json.load(open(a.notes, encoding='utf-8')) if a.notes else {}
    extra = {bs.norm(k): v for k, v in notes.get('ipa', {}).items()}
    gloss = {bs.norm(k): v for k, v in json.load(open(a.gloss, encoding='utf-8')).items()} if a.gloss else {}
    placed, nog = set(), set()
    text = bs.read_text(a.text) if a.text else None
    if text and bs.has_punct(text):
        tokens = text
        times, cover = bs.align(tokens, words)
        breaks = None
    else:
        drop = set(ai.get('drop', []))
        keep = [i for i in range(len(words)) if i not in drop]
        fix, punct = ai.get('fix', {}), ai.get('punct', {})
        tokens = [fix.get(str(i), words[i]['w']) + punct.get(str(i), '') for i in keep]
        times = [[words[i]['s'], words[i]['e']] for i in keep]
        cover = 1.0
        pos = {o: k for k, o in enumerate(keep)}
        breaks = {pos[x] for x in ai['breaks'] if x in pos} if 'breaks' in ai else None
    sents = bs.build(tokens, times, breaks, ai.get('add_breaks', []), ai.get('no_breaks', []))
    missing = set()
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['i', 'start_ms', 'end_ms', 'text', 'words', 'ipa', 'vi', 'notes'])
        for n, s in enumerate(sents, 1):
            ws = analyse(tokens, times, s['a'], s['b'], extra)
            missing |= {w['k'] for w in ws if not w['ipa'] and w['k']}
            text = s['t'] if (text and bs.has_punct(text)) else s['t'][:1].upper() + s['t'][1:]
            wj = [[round(w['s'] * 1000), round(w['e'] * 1000), w['t'], w['ipa'], w['st'], w['link']] for w in ws]
            nt = dict(notes.get('s', {}).get(str(n)) or {})
            g = {}
            for w in ws:
                k = w['k']
                if not k or k in placed:
                    continue
                if k in gloss:
                    lemma, pos, vi, en = gloss[k][:4]
                    lph, lfix = phones(lemma, extra)
                    g[k] = [lemma, pos, vi, en, lfix or (to_ipa(lph) if lph else w['ipa'])]
                    placed.add(k)
                elif gloss:
                    nog.add(k)
            if g:
                nt['g'] = g
            wr.writerow([n, round(s['s'] * 1000), round(s['e'] * 1000), text,
                         json.dumps(wj, ensure_ascii=False, separators=(',', ':')),
                         sentence_ipa(ws), '', json.dumps(nt, ensure_ascii=False) if nt else ''])
    print(f'{len(sents)} sentences, words matched {cover:.0%}; no IPA for: {", ".join(sorted(missing)) or "none"}')
    if gloss:
        print(f'glossary: {len(placed)} word forms placed; without entry: {len(nog)} (function words, names)')


if __name__ == '__main__':
    main()
