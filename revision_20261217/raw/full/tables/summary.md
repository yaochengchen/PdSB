# PdSB independent validation

Positive delta means a lower mean gap for PdSB. Holm family includes ten graph/K tests.
TTS ratios use baseline / PdSB. Conditional bounds hold measured median batch times fixed.
Frozen budgets come from the archive. Joint one-hot uses the original one-hot budgets.
Zero hits imply an unbounded upper estimate. Report hits and uncertainty with all ratios.

## Gap at 100,000 steps and R=1000

- K=3 pdsb_pct: 0.034983%
- K=3 old_pct: 0.073107%
- K=3 new_pct: 0.072840%
- K=4 pdsb_pct: 0.031936%
- K=4 old_pct: 0.168556%
- K=4 new_pct: 0.168989%

## Frozen budget, 0.1% target

- K=3, R=100, pdsb, amortized 3.023x [1.8, 5.055], full batches 1.647x
- K=3, R=100, pdsb_fused, amortized 19.54x [11.7, 32.58], full batches 13.02x
- K=3, R=1000, pdsb, amortized 2.677x [2.271, 3.155], full batches 1.483x
- K=3, R=1000, pdsb_fused, amortized 35.7x [30.35, 41.98], full batches 22.6x
- K=4, R=100, pdsb, amortized 108.3x [35.28, 330.5], full batches 9.184x
- K=4, R=100, pdsb_fused, amortized 991.5x [326.2, 2994], full batches 70.12x
- K=4, R=1000, pdsb, amortized 85.17x [61.43, 118], full batches 4.38x
- K=4, R=1000, pdsb_fused, amortized 1193x [862.9, 1650], full batches 51.52x
