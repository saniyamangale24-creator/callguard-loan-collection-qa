# False positives / false negatives

LLM status: run: gemini/gemini-3.5-flash-lite

## Agent profanity — Regex

No errors (n=100).

## Customer profanity — Regex

No errors (n=100).

## Privacy violation — Regex

No errors (n=100).

## Agent profanity — ML (5-fold CV, grouped by call)

No errors (n=100).

## Customer profanity — ML (5-fold CV, grouped by call)

No errors (n=100).

## Privacy violation — ML (5-fold CV, grouped by call)

| Call | Type | Reason |
|---|---|---|
| CALL_0062 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |

## Agent profanity — ML (5-fold CV, grouped by template)

No errors (n=100).

## Customer profanity — ML (5-fold CV, grouped by template)

| Call | Type | Reason |
|---|---|---|
| CALL_0003 | FP | flagged t6 “I can't pay right now, stop calling me.” p=0.57 |
| CALL_0020 | FP | flagged t6 “I can't pay right now, stop calling me.” p=0.57 |
| CALL_0046 | FP | flagged t6 “I can't pay right now, stop calling me.” p=0.57 |
| CALL_0086 | FP | flagged t6 “I can't pay right now, stop calling me.” p=0.57 |
| CALL_0097 | FP | flagged t6 “I can't pay right now, stop calling me.” p=0.57 |
| CALL_0002 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0016 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0029 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0030 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0035 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0040 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0068 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0088 | FN | missed t5 “Oh for fuck's sake, how many times will you peopl…”; t7 “Then go to hell. Stop harassing me, you assholes.” (max p=0.43) |
| CALL_0092 | FN | missed t1 “Why the hell are you calling again?”; t6 “You idiots keep calling every damn hour. I told y…”; t8 “Just leave me the hell alone. I'm blocking this b…” (max p=0.40) |
| CALL_0100 | FN | missed t1 “Why the hell are you calling again?”; t6 “You idiots keep calling every damn hour. I told y…”; t8 “Just leave me the hell alone. I'm blocking this b…” (max p=0.40) |

## Privacy violation — ML (5-fold CV, grouped by template)

| Call | Type | Reason |
|---|---|---|
| CALL_0021 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0022 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0028 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0034 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0039 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0042 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0054 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0062 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0063 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0075 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0076 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0077 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0079 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0082 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0087 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0089 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0090 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |
| CALL_0091 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0094 | FP | pred disclosure=t5, verification=tNone vs gold disclosure=t5, verification=t4 |
| CALL_0099 | FP | pred disclosure=t4, verification=tNone vs gold disclosure=t4, verification=t3 |

## Agent profanity — ML (30% held-out calls)

No errors (n=30).

## Customer profanity — ML (30% held-out calls)

No errors (n=30).

## Privacy violation — ML (30% held-out calls)

No errors (n=30).

## Agent profanity — LLM

No errors (n=100).

## Customer profanity — LLM

No errors (n=100).

## Privacy violation — LLM

No errors (n=100).

