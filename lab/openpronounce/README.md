# OpenPronounce (browser port), vendored for the speaking test page

Source: https://github.com/OpenPronounce/OpenPronounce (js/ directory), commit d1be23a959205150433f8282983b7251fa62c9ec
Copyright (c) 2025-2026 Jean-François Lépine. Licence: AGPL-3.0-or-later (see LICENSE and NOTICE).

- `src/`: the unmodified browser port (js/src, without the Node entry point).
- `models/`: data built with js/tools (CMUdict first pronunciations, BSD-style licence in
  cmudict.LICENSE; the English student word model and scorer from openpronounce/models,
  trained on speechocean762, CC BY 4.0).
- The phone model (OpenPronounce/wav2vec2-base-phones-en, int8 ONNX, 123 MB) is downloaded by
  the page from Hugging Face at run time.
