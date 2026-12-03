"""Enrich yt-dict sentences for study: word timing (karaoke), IPA in Oxford Learner's style
for American (US) and British (UK) English, weak forms, sentence stress, connected speech
and AI notes / glossary.

  python3 enrich.py --asr asr.en.json3 [--text captions.vtt] [--ai ai.json] \
                    [--notes notes.json] [--gloss gloss.json] out.csv

Pronunciation sources
  US: CMU Pronouncing Dictionary (pip install cmudict), converted to Oxford US symbols:
      /iː ɪ i e æ ɑː ɔː ʊ uː ʌ ɜːr ər ə eɪ aɪ ɔɪ aʊ oʊ ɪr er ʊr ɑːr ɔːr/, flap /t̬/.
  UK: Britfone (MIT licence, tools/data), Received Pronunciation, Oxford UK symbols:
      /iː ɪ i e æ ɑː ɒ ɔː ʊ uː ʌ ɜː ə eɪ aɪ ɔɪ aʊ əʊ ɪə eə ʊə/, non-rhotic, linking r.

notes.json (AI pass, keys are sentence numbers from 1):
  {"ipa": {"gogol": "ˈɡoʊɡəl"},                 # US IPA for words missing from CMUdict
   "ipa_uk": {"gogol": "ˈɡəʊɡəl"},              # UK IPA for words missing from Britfone
   "ipa_at": {"3:9": ["riːd", "riːd"]},         # [US, UK] for word 9 (from 0) of sentence 3
   "s": {"7": {"n": [["a good person", "một người tốt"]], "p": "I want to + V: ..."}}}

gloss.json (AI pass, keys are lower-case word forms as they appear in the video):
  {"considered": ["consider", "v", "cân nhắc, suy nghĩ kỹ", "to think carefully about something"]}
  Stored once, in notes.g of the first sentence that uses the form:
  notes.g[form] = [lemma, pos, vi, en, ipa_us, ipa_uk]

CSV columns: i, start_ms, end_ms, text, words, ipa, vi, notes
  words = JSON [[start_ms, end_ms, "text", ipa_us, stress, link_us, ipa_uk, link_uk], ...]
    stress: 0 weak/function word, 1 stressed, 2 main stress of the phrase
    link (to the next word): "" none, "l" consonant→vowel, "f" flap t (US), "r" linking r (UK),
                             "j"/"w" glide, "e" final t/d may drop
  ipa = the US sentence transcription (the page builds both accents from words)
  vi is left empty: the Apps Script fills it with Google Translate on first read.
"""
import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_sentences as bs  # noqa: E402

import cmudict  # pip install cmudict

CMU = cmudict.dict()

# ---------------- lexicons ----------------
BRIT = {}
for line in open(os.path.join(HERE, 'data', 'britfone.main.3.0.1.csv'), encoding='utf-8'):
    if ', ' not in line:
        continue
    w, p = line.rstrip('\n').split(', ', 1)
    k = bs.norm(re.sub(r'\(\d+\)$', '', w).lower())
    BRIT.setdefault(k, []).append(p.split())

UK_SYM = {'ɐ': 'ʌ', 'ɛ': 'e', 'ɛə': 'eə', 'ɹ': 'r', 'g': 'ɡ'}
UK_VOWELS = {'iː', 'ɪ', 'i', 'e', 'æ', 'ɑː', 'ɒ', 'ɔː', 'ʊ', 'uː', 'u', 'ʌ', 'ɜː', 'ə',
             'eɪ', 'aɪ', 'ɔɪ', 'aʊ', 'əʊ', 'ɪə', 'eə', 'ʊə'}

US_V = {'AA': 'ɑː', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔː', 'AW': 'aʊ', 'AY': 'aɪ', 'EH': 'e', 'ER': 'ɜːr',
        'EY': 'eɪ', 'IH': 'ɪ', 'IY': 'iː', 'OW': 'oʊ', 'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'uː'}
US_R = {'IH': 'ɪr', 'IY': 'ɪr', 'EH': 'er', 'EY': 'er', 'AE': 'er', 'UH': 'ʊr', 'UW': 'ʊr',
        'AA': 'ɑːr', 'AO': 'ɔːr', 'OW': 'ɔːr'}
C = {'B': 'b', 'CH': 'tʃ', 'D': 'd', 'DH': 'ð', 'F': 'f', 'G': 'ɡ', 'HH': 'h', 'JH': 'dʒ', 'K': 'k',
     'L': 'l', 'M': 'm', 'N': 'n', 'NG': 'ŋ', 'P': 'p', 'R': 'r', 'S': 's', 'SH': 'ʃ', 'T': 't',
     'TH': 'θ', 'V': 'v', 'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʒ'}
ONSETS = {'pl', 'pr', 'bl', 'br', 'tr', 'dr', 'kl', 'kr', 'ɡl', 'ɡr', 'fl', 'fr', 'θr', 'ʃr', 'sp',
          'st', 'sk', 'sm', 'sn', 'sl', 'sw', 'tw', 'kw', 'dw', 'pj', 'kj', 'bj', 'fj', 'mj', 'hj',
          'nj', 'vj', 'ɡj', 'spr', 'str', 'skr', 'spl', 'skw'}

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
WEAK_COMMON = {'a': 'ə', 'an': 'ən', 'the': 'ðə', 'and': 'ən', 'to': 'tə', 'of': 'əv', 'from': 'frəm',
               'at': 'ət', 'can': 'kən', 'was': 'wəz', 'have': 'həv', 'has': 'həz', 'had': 'həd',
               'as': 'əz', 'some': 'səm', 'them': 'ðəm', 'but': 'bət', 'you': 'jə', 'than': 'ðən',
               'could': 'kəd', 'would': 'wəd', 'should': 'ʃəd', 'must': 'məst', 'do': 'də', 'does': 'dəz'}
WEAK = {'us': dict(WEAK_COMMON, **{'for': 'fər', 'her': 'hər', 'are': 'ər', 'or': 'ər', 'your': 'jər', 'were': 'wər'}),
        'uk': dict(WEAK_COMMON, **{'for': 'fə', 'her': 'hə', 'are': 'ə', 'or': 'ə', 'your': 'jə', 'were': 'wə'})}
CONTRACT = {"i'm": ('aɪm', 'aɪm'), "it's": ('ɪts', 'ɪts'), "that's": ('ðæts', 'ðæts'),
            "what's": ('wʌts', 'wɒts'), "we'd": ('wiːd', 'wiːd'), "we're": ('wɪr', 'wɪə'),
            "you're": ('jʊr', 'jɔː'), "they're": ('ðer', 'ðeə'), "there's": ('ðerz', 'ðeəz'),
            "he's": ('hiːz', 'hiːz'), "she's": ('ʃiːz', 'ʃiːz'), "i've": ('aɪv', 'aɪv'),
            "i'll": ('aɪl', 'aɪl'), "we'll": ('wiːl', 'wiːl'), "you'll": ('juːl', 'juːl'),
            "let's": ('lets', 'lets'), "don't": ('doʊnt', 'dəʊnt'), "can't": ('kænt', 'kɑːnt'),
            "didn't": ('ˈdɪdnt', 'ˈdɪdnt'), "wouldn't": ('ˈwʊdnt', 'ˈwʊdnt'), "won't": ('woʊnt', 'wəʊnt')}


# ---------------- syllables and stress marks ----------------
def render(syms):
    """syms: list of (symbol, stress) where stress is None for consonants, '0'/'1'/'2' for vowels."""
    nsyl = sum(1 for _, st in syms if st is not None)
    seen1, out, cons = False, [], []
    for sym, st in syms:
        if st is None:
            cons.append(sym)
            continue
        on = 0
        if cons:
            on = len(cons) if not out else 1
            if out:
                for n in (3, 2):
                    if len(cons) >= n and ''.join(cons[-n:]) in ONSETS:
                        on = n
                        break
        out += cons[:len(cons) - on]
        if st == '1' and nsyl > 1:
            out.append('ˈ')
            seen1 = True
        elif st == '2' and nsyl > 2 and not seen1 and sym not in ('ɪ', 'i', 'ə'):
            out.append('ˌ')
        out += cons[len(cons) - on:] + [sym]
        cons = []
    return ''.join(out + cons)


def cmu_variant(k):
    vs = CMU.get(k) or CMU.get(k.replace("'", ''))
    if not vs:
        return None
    return min(vs, key=lambda p: (p.count('ER0'), vs.index(p)))  # every → /ˈevri/, different → /ˈdɪfrənt/


def us_syms(ph):
    syms, i = [], 0
    while i < len(ph):
        x = ph[i]
        base, st = (x[:-1], x[-1]) if x[-1].isdigit() else (x, None)
        if st is None:
            syms.append((C[base], None))
            i += 1
            continue
        nxt = ph[i + 1] if i + 1 < len(ph) else None
        after = ph[i + 2] if i + 2 < len(ph) else None
        if base == 'ER':
            v = 'ɜːr' if st != '0' else 'ər'
        elif nxt == 'R' and base in US_R and not (after and after[-1].isdigit()):
            v = US_R[base]          # care /ker/, near /nɪr/, start /stɑːrt/; story keeps /ˈstɔːri/
            i += 1
        elif base == 'AH' and st == '0':
            v = 'ə'
        elif base == 'IY' and st == '0':
            v = 'i'
        else:
            v = US_V[base]
        syms.append((v, st))
        i += 1
    # flap t between a vowel and an unstressed vowel inside the word: little /ˈlɪt̬l/, water /ˈwɔːt̬ər/
    for j in range(1, len(syms) - 1):
        nn = syms[j + 2][0] if j + 2 < len(syms) else ''
        if syms[j] == ('t', None) and syms[j - 1][1] is not None and syms[j + 1][1] == '0' \
                and not (syms[j + 1][0] == 'ə' and nn == 'n'):
            syms[j] = ('t̬', None)
    return syms


def uk_syms(tokens):
    syms = []
    for t in tokens:
        st = None
        if t[0] in 'ˈˌ':
            st, t = ('1' if t[0] == 'ˈ' else '2'), t[1:]
        t = UK_SYM.get(t, t)
        if t in UK_VOWELS and st is None:
            st = '0'
        if t == 'iː' and st == '0':
            t = 'i'                      # easier /ˈiːziə/
        syms.append((t, st))
    return syms


SUFFIX = [("'s", 'poss'), ('s', 'pl'), ('ing', 'ing'), ('ed', 'ed')]


def brit(k):
    vs = BRIT[k]
    strong = [v for v in vs if any(t[0] in 'ˈˌ' for t in v)]
    return (strong or vs)[0]             # "that" → /ðæt/ rather than the weak /ðət/


def uk_lookup(k):
    if k in BRIT:
        return uk_syms(brit(k))
    for suf, kind in SUFFIX:
        if not k.endswith(suf) or len(k) <= len(suf) + 1:
            continue
        stem = k[:-len(suf)]
        for c in (stem, stem + 'e', stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else None):
            if not c or c not in BRIT:
                continue
            syms = uk_syms(brit(c))
            last = syms[-1][0]
            if kind == 'ing':
                if last in ('ə', 'ɑː', 'ɔː', 'ɜː', 'ɪə', 'eə', 'ʊə') and c.endswith(('r', 're')):
                    syms.append(('r', None))          # shiver → shivering /ˈʃɪvərɪŋ/
                return syms + [('ɪ', '0'), ('ŋ', None)]
            if kind == 'ed':
                if last in ('t', 'd'):
                    return syms + [('ɪ', '0'), ('d', None)]
                return syms + [('t' if last in ('p', 'k', 'f', 'θ', 's', 'ʃ', 'tʃ') else 'd', None)]
            if last in ('s', 'z', 'ʃ', 'ʒ', 'tʃ', 'dʒ'):
                return syms + [('ɪ', '0'), ('z', None)]
            return syms + [('s' if last in ('p', 't', 'k', 'f', 'θ') else 'z', None)]
    return None


def heteronym(k, tokens, i):
    """Pick the pronunciation that fits the sentence for common heteronyms."""
    prev = bs.norm(tokens[i - 1]) if i > 0 else ''
    prev2 = bs.norm(tokens[i - 2]) if i > 1 else ''
    if k == 'read':
        past = prev in ('had', 'has', 'have', 'was', 'were', 'been', 'is', 'are', "i've", "we've") or \
            prev2 in ('had', 'has', 'have')
        return ('red', 'red') if past else ('riːd', 'riːd')
    return None


def pron(k, tokens, i, ex_us, ex_uk):
    """Dictionary (strong) IPA for a word form: (us, uk)."""
    h = heteronym(k, tokens, i) if tokens is not None else None
    if h:
        return h
    if k in CONTRACT and k not in ex_us:
        return CONTRACT[k]
    us = ex_us.get(k)
    if not us:
        ph = cmu_variant(k)
        if not ph and k.endswith("'s"):
            base = cmu_variant(k[:-2])
            if base:
                last = base[-1]
                ph = base + (['IH0', 'Z'] if last in ('S', 'Z', 'SH', 'ZH', 'CH', 'JH') else
                             ['S'] if last in ('P', 'T', 'K', 'F', 'TH') else ['Z'])
        us = render(us_syms(ph)) if ph else ''
    uk = ex_uk.get(k)
    if not uk and k.endswith("'s") and ex_uk.get(k[:-2]):
        b = ex_uk[k[:-2]]
        uk = b + ('ɪz' if b[-1] in 'szʃʒ' else 's' if b[-1] in 'ptkfθ' else 'z')
    if not uk:
        sy = uk_lookup(k)
        uk = render(sy) if sy else ''
    return us, uk


VOWEL_START = re.compile(r'^[ˈˌ]?[aeiouæɑɒɔəɛɪʊʌɜɝɚ]')
R_FINAL_UK = ('ə', 'ɑː', 'ɔː', 'ɜː', 'ɪə', 'eə', 'ʊə')


def link(w, x, ipa_w, ipa_x, accent):
    if re.search(r'[,.?!;:…—"”]$', w['t']) or not ipa_w or not ipa_x:
        return ''
    if x['s'] - w['e'] > 0.25:
        return ''
    end = ipa_w.rstrip('ˈˌ')
    nv = bool(VOWEL_START.match(ipa_x)) and not ipa_x.startswith(('j', 'w'))
    if nv:
        if accent == 'us' and end.endswith('t') and len(end) > 1 and end[-2] in 'aeiouæɑɔəɛɪʊʌɜːr':
            return 'f'
        if accent == 'uk' and end.endswith(R_FINAL_UK) and re.search(r"r(e|e's|')?$", w['k']):
            return 'r'
        if end.endswith(('eɪ', 'aɪ', 'ɔɪ', 'iː', 'i', 'ɪ')):
            return 'j'
        if end.endswith(('uː', 'oʊ', 'əʊ', 'aʊ', 'ʊ', 'u')):
            return 'w'
        if end[-1] not in 'aeiouæɑɒɔəɛɪʊʌɜː':
            return 'l'
        return ''
    if end[-1:] in 'td' and len(end) > 1 and end[-2] in 'snlfkpʃ' and ipa_x[:1] not in 'hj':
        return 'e'
    return ''


def analyse(tokens, times, a, b, ex_us, ex_uk, at):
    words = []
    for i in range(a, b + 1):
        t = tokens[i]
        k = bs.norm(t)
        func = k in FUNCTION and k not in CONTENT_OVERRIDE
        us, uk = pron(k, tokens, i, ex_us, ex_uk) if k else ('', '')
        if func and k in WEAK['us']:
            us, uk = WEAK['us'][k], WEAK['uk'][k]
        words.append({'s': times[i][0], 'e': times[i][1], 't': t, 'k': k, 'us': us, 'uk': uk,
                      'st': 0 if func or not k else 1})
    for n, w in enumerate(words):        # per-sentence overrides from the AI pass
        o = at.get(n)
        if o:
            w['us'], w['uk'] = o[0], o[1]
    for n, w in enumerate(words[:-1]):   # "the" before a vowel sound
        if w['k'] == 'the' and w['st'] == 0 and VOWEL_START.match(words[n + 1]['us'] or 'x'):
            w['us'] = w['uk'] = 'ði'
    last = None
    for n, w in enumerate(words):
        if w['st']:
            last = n
        if re.search(r'[,.?!;:…—]["”’)\]]*$', w['t']) or n == len(words) - 1:
            if last is not None:
                words[last]['st'] = 2
            last = None
    for n, w in enumerate(words):
        x = words[n + 1] if n + 1 < len(words) else None
        w['lus'] = link(w, x, w['us'], x['us'], 'us') if x else ''
        w['luk'] = link(w, x, w['uk'], x['uk'], 'uk') if x else ''
    return words


def sentence_ipa(words, accent='us'):
    out = []
    for n, w in enumerate(words):
        ipa, lk = (w['us'], w['lus']) if accent == 'us' else (w['uk'], w['luk'])
        ipa = ipa or '…'
        if lk == 'f':
            ipa = ipa[:-1] + 't̬'
        elif lk == 'e':
            ipa = ipa[:-1] + '(' + ipa[-1] + ')'
        elif lk == 'r':
            ipa = ipa + 'r'
        out.append(ipa)
        if n < len(words) - 1:
            out.append({'l': '‿', 'f': '‿', 'r': '‿', 'j': '‿ʲ', 'w': '‿ʷ'}.get(lk, ' '))
    return '/' + ''.join(out) + '/'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--asr', required=True)
    ap.add_argument('--text')
    ap.add_argument('--ai')
    ap.add_argument('--notes')
    ap.add_argument('--gloss')
    ap.add_argument('--show', type=int, nargs='*', help='print US/UK IPA for these sentence numbers')
    ap.add_argument('out')
    a = ap.parse_args()
    words = bs.read_asr(a.asr)
    ai = json.load(open(a.ai, encoding='utf-8')) if a.ai else {}
    notes = json.load(open(a.notes, encoding='utf-8')) if a.notes else {}
    ex_us = {bs.norm(k): v for k, v in notes.get('ipa', {}).items()}
    ex_uk = {bs.norm(k): v for k, v in notes.get('ipa_uk', {}).items()}
    at_all = {}
    for key, v in notes.get('ipa_at', {}).items():
        sn, wn = key.split(':')
        at_all.setdefault(int(sn), {})[int(wn)] = v
    gloss = {bs.norm(k): v for k, v in json.load(open(a.gloss, encoding='utf-8')).items()} if a.gloss else {}
    text = bs.read_text(a.text) if a.text else None
    caption_mode = bool(text and bs.has_punct(text))
    if caption_mode:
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
    miss_us, miss_uk, placed, nog = set(), set(), set(), set()
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['i', 'start_ms', 'end_ms', 'text', 'words', 'ipa', 'vi', 'notes'])
        for n, s in enumerate(sents, 1):
            ws = analyse(tokens, times, s['a'], s['b'], ex_us, ex_uk, at_all.get(n, {}))
            miss_us |= {w['k'] for w in ws if not w['us'] and w['k']}
            miss_uk |= {w['k'] for w in ws if not w['uk'] and w['k']}
            if a.show and n in a.show:
                print(f'{n} US {sentence_ipa(ws, "us")}\n{n} UK {sentence_ipa(ws, "uk")}')
            t = s['t'] if caption_mode else s['t'][:1].upper() + s['t'][1:]
            wj = [[round(w['s'] * 1000), round(w['e'] * 1000), w['t'], w['us'], w['st'], w['lus'], w['uk'], w['luk']]
                  for w in ws]
            nt = dict(notes.get('s', {}).get(str(n)) or {})
            g = {}
            for w in ws:
                k = w['k']
                if not k or k in placed:
                    continue
                if k in gloss:
                    lemma, pos_, vi, en = gloss[k][:4]
                    lus, luk = pron(bs.norm(lemma), None, 0, ex_us, ex_uk)
                    g[k] = [lemma, pos_, vi, en, lus or w['us'], luk or w['uk']]
                    placed.add(k)
                elif gloss:
                    nog.add(k)
            if g:
                nt['g'] = g
            wr.writerow([n, round(s['s'] * 1000), round(s['e'] * 1000), t,
                         json.dumps(wj, ensure_ascii=False, separators=(',', ':')),
                         sentence_ipa(ws, 'us'), '', json.dumps(nt, ensure_ascii=False) if nt else ''])
    print(f'{len(sents)} sentences, words matched {cover:.0%}')
    print(f'no US IPA for: {", ".join(sorted(miss_us)) or "none"}')
    print(f'no UK IPA for: {", ".join(sorted(miss_uk)) or "none"}')
    if gloss:
        print(f'glossary: {len(placed)} word forms placed; without entry: {len(nog)} (function words, names)')


if __name__ == '__main__':
    main()
