# Phase 1 dataset: `intraday-v1`

Frozen. Generated once by `python scripts/make_dataset.py`; never regenerated or edited. Every config
loads these files through `{path}` splits.

**Rule: `test.jsonl` (intraday-test-v1) is evaluated only for the final table.** Never train, tune,
pick checkpoints or debug on it. Use `val.jsonl` for checkpoint selection and tuning.

## How it was made

- reoptimizer commit: `7bc0fe71b709b3614b8e05d6826992d676b9a094`
- generator: `rlvr_scheduler.sources.intraday_factory.random_valid_instance(random.Random(seed))` (4–6 agents, no VIP queue, no one-offs)
- filters: published schedule valid; CP-SAT status OPTIMAL; score_before > score_opt. Seeds are walked upwards and the first n that pass are kept. No selection on hillclimb.
- CP-SAT: `build_objective("moved", "lexicographic")` (coverage first, then fewest moves), 10 s limit. The solver is not seedable (8 workers), so `solution` is ONE optimal answer; `score_opt` is exact.
- hillclimb: same objective, 60 s limit (converges in well under a second)
- data hygiene: no instance appears in two splits (checked by fingerprint at generation)
- record format: the same as `tests/fixtures/tiny_tasks.jsonl` (see its README)

## Files

| file | tasks | seeds walked | skipped | max prompt (chars) | max target (chars) | sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| `train.jsonl` | 50 | 10000..10063 | 14 | 2504 | 97 | `3ca9cea1c5b8cecd5ff30216ba00109b085f3ee0bb4ace53d820a7c516eee333` |
| `val.jsonl` | 10 | 20000..20012 | 3 | 2161 | 114 | `9bcab6c1fe57411dd1fcae4f3c91776c14f6b08b876b7f37b0f5a54c91bf31a8` |
| `test.jsonl` | 50 | 30000..30066 | 17 | 2301 | 94 | `de9118c8e04f2822bef282b4bc73dd2e0cedd96fec367d274aa27d99b3602537` |

Targets are the CP-SAT solutions rendered as MOVE lines plus END (`codec.render(codec.diff(...))`).
Token counts need the tokenizer and are measured on Colab.

## train

| id | seed | agents | queues | movable | score_before | score_opt | hillclimb | moves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-000 | 10000 | 6 | 3 | 6 | 68 | 55 | 55 | 4 |
| train-001 | 10001 | 5 | 2 | 4 | 33 | 28 | 28 | 1 |
| train-002 | 10002 | 6 | 2 | 7 | 89 | 80 | 80 | 4 |
| train-003 | 10003 | 5 | 1 | 4 | 31 | 30 | 30 | 1 |
| train-004 | 10004 | 6 | 3 | 1 | 82 | 68 | 68 | 1 |
| train-005 | 10005 | 5 | 3 | 4 | 203 | 188 | 188 | 2 |
| train-006 | 10006 | 4 | 1 | 1 | 15 | 12 | 12 | 1 |
| train-007 | 10007 | 6 | 2 | 1 | 31.5 | 27 | 27 | 1 |
| train-008 | 10008 | 5 | 1 | 5 | 114 | 87 | 90 | 4 |
| train-009 | 10011 | 6 | 1 | 4 | 176 | 166 | 166 | 2 |
| train-010 | 10013 | 6 | 2 | 9 | 153 | 132 | 135 | 4 |
| train-011 | 10014 | 4 | 2 | 8 | 38.5 | 30.5 | 30.5 | 4 |
| train-012 | 10015 | 6 | 1 | 6 | 189 | 184.5 | 186 | 2 |
| train-013 | 10016 | 6 | 2 | 2 | 51 | 41 | 41 | 1 |
| train-014 | 10017 | 4 | 3 | 7 | 186 | 176 | 176 | 4 |
| train-015 | 10018 | 6 | 3 | 3 | 201 | 195 | 195 | 2 |
| train-016 | 10020 | 6 | 3 | 2 | 187 | 186 | 186 | 1 |
| train-017 | 10023 | 5 | 3 | 7 | 175.5 | 166.5 | 166.5 | 4 |
| train-018 | 10024 | 6 | 1 | 4 | 29 | 22 | 22 | 2 |
| train-019 | 10025 | 6 | 2 | 3 | 107 | 102.5 | 102.5 | 1 |
| train-020 | 10026 | 5 | 3 | 7 | 80.5 | 71.5 | 71.5 | 4 |
| train-021 | 10027 | 4 | 1 | 1 | 165 | 147 | 147 | 1 |
| train-022 | 10030 | 4 | 3 | 4 | 115 | 103 | 103 | 3 |
| train-023 | 10032 | 5 | 1 | 4 | 207 | 162 | 162 | 3 |
| train-024 | 10033 | 6 | 3 | 4 | 187 | 185.5 | 185.5 | 1 |
| train-025 | 10034 | 5 | 3 | 6 | 60 | 51 | 54 | 4 |
| train-026 | 10035 | 5 | 3 | 4 | 111.5 | 97.5 | 97.5 | 3 |
| train-027 | 10036 | 6 | 2 | 7 | 111 | 104 | 104 | 1 |
| train-028 | 10037 | 5 | 1 | 6 | 124.5 | 103.5 | 108 | 5 |
| train-029 | 10038 | 6 | 1 | 6 | 214 | 164 | 164 | 2 |
| train-030 | 10040 | 5 | 3 | 8 | 139 | 123 | 123 | 4 |
| train-031 | 10041 | 5 | 2 | 1 | 72 | 69 | 69 | 1 |
| train-032 | 10042 | 5 | 2 | 3 | 126 | 123 | 123 | 1 |
| train-033 | 10043 | 4 | 1 | 6 | 74 | 54 | 54 | 4 |
| train-034 | 10044 | 5 | 1 | 7 | 108 | 102 | 102 | 2 |
| train-035 | 10045 | 6 | 2 | 8 | 101.5 | 82 | 83.5 | 5 |
| train-036 | 10046 | 6 | 2 | 4 | 327 | 288 | 288 | 3 |
| train-037 | 10047 | 5 | 2 | 3 | 417 | 360 | 360 | 3 |
| train-038 | 10048 | 5 | 3 | 3 | 90 | 85 | 85 | 2 |
| train-039 | 10050 | 6 | 1 | 1 | 176 | 170 | 170 | 1 |
| train-040 | 10051 | 6 | 2 | 5 | 156 | 149 | 149 | 2 |
| train-041 | 10052 | 6 | 2 | 2 | 112.5 | 91.5 | 91.5 | 1 |
| train-042 | 10053 | 5 | 2 | 8 | 444 | 369 | 369 | 5 |
| train-043 | 10054 | 6 | 3 | 5 | 75.5 | 64 | 64 | 5 |
| train-044 | 10055 | 6 | 3 | 9 | 189 | 144 | 144 | 5 |
| train-045 | 10056 | 6 | 1 | 5 | 159 | 140 | 140 | 4 |
| train-046 | 10058 | 5 | 1 | 2 | 54 | 44 | 44 | 1 |
| train-047 | 10061 | 5 | 3 | 1 | 61 | 60 | 60 | 1 |
| train-048 | 10062 | 5 | 2 | 3 | 67.5 | 64.5 | 64.5 | 2 |
| train-049 | 10063 | 6 | 1 | 6 | 435 | 366 | 366 | 5 |

Skipped seeds (14):

- 10009: already optimal (score_before 63 == score_opt 63)
- 10010: already optimal (score_before 76 == score_opt 76)
- 10012: already optimal (score_before 104 == score_opt 104)
- 10019: already optimal (score_before 58 == score_opt 58)
- 10021: already optimal (score_before 57 == score_opt 57)
- 10022: already optimal (score_before 135 == score_opt 135)
- 10028: already optimal (score_before 16.5 == score_opt 16.5)
- 10029: already optimal (score_before 66 == score_opt 66)
- 10031: already optimal (score_before 42 == score_opt 42)
- 10039: already optimal (score_before 114 == score_opt 114)
- 10049: already optimal (score_before 516 == score_opt 516)
- 10057: already optimal (score_before 58 == score_opt 58)
- 10059: already optimal (score_before 174 == score_opt 174)
- 10060: already optimal (score_before 19 == score_opt 19)

## val

| id | seed | agents | queues | movable | score_before | score_opt | hillclimb | moves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val-000 | 20000 | 6 | 2 | 2 | 164 | 152 | 152 | 2 |
| val-001 | 20002 | 5 | 2 | 5 | 73 | 68 | 68 | 2 |
| val-002 | 20004 | 5 | 1 | 5 | 42 | 39 | 39 | 1 |
| val-003 | 20005 | 5 | 3 | 6 | 66 | 54 | 54 | 5 |
| val-004 | 20006 | 4 | 1 | 8 | 64 | 53 | 54 | 5 |
| val-005 | 20007 | 6 | 1 | 11 | 105 | 76 | 79 | 6 |
| val-006 | 20008 | 4 | 2 | 4 | 22.5 | 21 | 21 | 1 |
| val-007 | 20009 | 5 | 2 | 7 | 192 | 168 | 168 | 4 |
| val-008 | 20011 | 5 | 1 | 7 | 68 | 56 | 56 | 4 |
| val-009 | 20012 | 6 | 1 | 9 | 246 | 230 | 230 | 2 |

Skipped seeds (3):

- 20001: already optimal (score_before 438 == score_opt 438)
- 20003: already optimal (score_before 34 == score_opt 34)
- 20010: already optimal (score_before 59 == score_opt 59)

## test

| id | seed | agents | queues | movable | score_before | score_opt | hillclimb | moves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test-000 | 30000 | 5 | 1 | 2 | 10 | 9 | 9 | 1 |
| test-001 | 30001 | 5 | 3 | 5 | 71.5 | 63.5 | 63.5 | 3 |
| test-002 | 30002 | 4 | 1 | 1 | 90 | 84 | 84 | 1 |
| test-003 | 30004 | 4 | 2 | 4 | 90 | 66 | 66 | 4 |
| test-004 | 30005 | 6 | 3 | 4 | 207 | 178 | 178 | 4 |
| test-005 | 30006 | 4 | 3 | 3 | 37 | 31.5 | 31.5 | 3 |
| test-006 | 30007 | 6 | 1 | 11 | 141 | 108 | 108 | 5 |
| test-007 | 30010 | 6 | 2 | 3 | 234 | 216 | 219 | 3 |
| test-008 | 30011 | 6 | 2 | 2 | 135.5 | 127.5 | 127.5 | 2 |
| test-009 | 30014 | 5 | 2 | 11 | 45 | 31 | 31 | 3 |
| test-010 | 30015 | 4 | 2 | 5 | 39 | 37.5 | 37.5 | 1 |
| test-011 | 30016 | 6 | 1 | 8 | 153 | 140 | 140 | 2 |
| test-012 | 30019 | 5 | 1 | 1 | 55.5 | 48 | 48 | 1 |
| test-013 | 30021 | 5 | 1 | 3 | 56 | 54 | 54 | 1 |
| test-014 | 30022 | 4 | 3 | 2 | 115.5 | 111.5 | 111.5 | 1 |
| test-015 | 30023 | 5 | 2 | 3 | 155 | 152 | 152 | 1 |
| test-016 | 30024 | 4 | 1 | 3 | 9 | 4 | 4 | 2 |
| test-017 | 30026 | 4 | 1 | 6 | 46 | 38 | 38 | 4 |
| test-018 | 30028 | 4 | 2 | 4 | 38 | 34 | 34 | 3 |
| test-019 | 30029 | 6 | 1 | 3 | 328 | 304 | 304 | 2 |
| test-020 | 30030 | 4 | 2 | 3 | 64.5 | 61.5 | 61.5 | 1 |
| test-021 | 30032 | 4 | 2 | 5 | 39 | 36 | 36 | 1 |
| test-022 | 30033 | 5 | 1 | 6 | 72 | 65 | 65 | 3 |
| test-023 | 30035 | 5 | 3 | 3 | 82 | 78 | 78 | 3 |
| test-024 | 30036 | 6 | 2 | 1 | 77.5 | 67 | 67 | 1 |
| test-025 | 30037 | 5 | 3 | 9 | 160.5 | 129 | 129 | 5 |
| test-026 | 30038 | 4 | 3 | 2 | 86 | 79 | 79 | 2 |
| test-027 | 30039 | 6 | 3 | 1 | 189 | 187 | 187 | 1 |
| test-028 | 30040 | 4 | 1 | 1 | 114 | 99 | 99 | 1 |
| test-029 | 30041 | 4 | 3 | 4 | 88 | 85 | 85 | 2 |
| test-030 | 30042 | 6 | 3 | 1 | 172.5 | 151.5 | 151.5 | 1 |
| test-031 | 30043 | 4 | 1 | 6 | 150 | 135 | 144 | 4 |
| test-032 | 30044 | 5 | 3 | 3 | 126 | 123 | 123 | 2 |
| test-033 | 30045 | 6 | 3 | 6 | 104 | 87.5 | 87.5 | 4 |
| test-034 | 30046 | 6 | 2 | 4 | 90 | 70 | 70 | 3 |
| test-035 | 30047 | 5 | 2 | 5 | 17 | 13 | 13 | 2 |
| test-036 | 30048 | 5 | 1 | 7 | 106.5 | 100.5 | 100.5 | 2 |
| test-037 | 30049 | 5 | 2 | 5 | 15 | 11 | 11 | 3 |
| test-038 | 30050 | 6 | 3 | 3 | 104.5 | 100.5 | 100.5 | 2 |
| test-039 | 30052 | 5 | 3 | 5 | 148 | 133 | 133 | 2 |
| test-040 | 30053 | 5 | 1 | 2 | 111 | 102 | 102 | 1 |
| test-041 | 30056 | 4 | 1 | 4 | 11 | 8 | 8 | 1 |
| test-042 | 30057 | 6 | 1 | 5 | 146 | 136 | 136 | 3 |
| test-043 | 30058 | 5 | 1 | 2 | 279 | 258 | 258 | 1 |
| test-044 | 30059 | 4 | 3 | 4 | 52 | 46 | 46 | 2 |
| test-045 | 30060 | 4 | 2 | 5 | 38 | 30 | 30 | 2 |
| test-046 | 30062 | 5 | 1 | 2 | 136 | 126 | 126 | 2 |
| test-047 | 30064 | 4 | 2 | 1 | 42 | 38 | 38 | 1 |
| test-048 | 30065 | 5 | 2 | 3 | 80 | 62 | 62 | 2 |
| test-049 | 30066 | 5 | 3 | 5 | 46.5 | 29.5 | 29.5 | 3 |

Skipped seeds (17):

- 30003: already optimal (score_before 48 == score_opt 48)
- 30008: already optimal (score_before 156 == score_opt 156)
- 30009: already optimal (score_before 52 == score_opt 52)
- 30012: already optimal (score_before 61.5 == score_opt 61.5)
- 30013: already optimal (score_before 225 == score_opt 225)
- 30017: already optimal (score_before 51 == score_opt 51)
- 30018: already optimal (score_before 91 == score_opt 91)
- 30020: already optimal (score_before 36 == score_opt 36)
- 30025: already optimal (score_before 47 == score_opt 47)
- 30027: already optimal (score_before 41.5 == score_opt 41.5)
- 30031: already optimal (score_before 65 == score_opt 65)
- 30034: already optimal (score_before 159 == score_opt 159)
- 30051: already optimal (score_before 222 == score_opt 222)
- 30054: already optimal (score_before 244 == score_opt 244)
- 30055: already optimal (score_before 94.5 == score_opt 94.5)
- 30061: already optimal (score_before 102 == score_opt 102)
- 30063: already optimal (score_before 68 == score_opt 68)
