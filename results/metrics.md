| Target | Approach | n | Acc | Prec | Rec | F1 | TP | FP | FN | TN | Latency/call (ms) | Cost / 1k calls (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent profanity | Regex | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 0.46 | 0.0000 |
| Customer profanity | Regex | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 0.46 | 0.0000 |
| Privacy violation | Regex | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 20 | 0 | 0 | 80 | 0.12 | 0.0000 |
| Agent profanity | ML (5-fold CV, grouped by call) | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 2.93 | 0.0000 |
| Customer profanity | ML (5-fold CV, grouped by call) | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 2.93 | 0.0000 |
| Privacy violation | ML (5-fold CV, grouped by call) | 100 | 0.990 | 0.952 | 1.000 | 0.976 | 20 | 1 | 0 | 79 | 8.99 | 0.0000 |
| Agent profanity | ML (5-fold CV, grouped by template) | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 2.93 | 0.0000 |
| Customer profanity | ML (5-fold CV, grouped by template) | 100 | 0.850 | 0.500 | 0.333 | 0.400 | 5 | 5 | 10 | 80 | 2.93 | 0.0000 |
| Privacy violation | ML (5-fold CV, grouped by template) | 100 | 0.800 | 0.500 | 1.000 | 0.667 | 20 | 20 | 0 | 60 | 8.99 | 0.0000 |
| Agent profanity | ML (30% held-out calls) | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0 | 0 | 25 | 2.93 | 0.0000 |
| Customer profanity | ML (30% held-out calls) | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 4 | 0 | 0 | 26 | 2.93 | 0.0000 |
| Privacy violation | ML (30% held-out calls) | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 6 | 0 | 0 | 24 | 8.99 | 0.0000 |
| Agent profanity | LLM | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 4218.06 | 0.5105 |
| Customer profanity | LLM | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 85 | 4218.06 | 0.5105 |
| Privacy violation | LLM | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 20 | 0 | 0 | 80 | 3874.43 | 0.5138 |
