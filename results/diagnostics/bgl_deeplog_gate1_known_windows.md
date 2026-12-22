**DIAGNOSTIC (gate 1, windows without `<UNK>`): not a main result; never copy into results/tables/.**

dataset: bgl | windows: n_unk == 0 in val and test | threshold: flag_rate on normal-only val, no labels; comparison picked by the tie rule

group: val 3902 windows; test 4600 windows with 9 anomalies (whole test split: 805 anomalies)

P, R (group) and FN count only the group; R (all test) = TP / 805.

## AU-PR within the group

Chance level (anomaly share of the group): 0.0020

| score | run | AU-PR |
|---|---|---|
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.0161 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.0188 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.0357 |
| min_prob | all 3 runs | 0.0235 ± 0.0106 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.0093 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.0157 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.0171 |
| count_outside_topg | all 3 runs | 0.0140 ± 0.0041 |

## Summary over runs: min_prob

| val target | rule | val flag | test flag | TP | FP | FN | P (group) | R (group) | R (all test) |
|---|---|---|---|---|---|---|---|---|---|
| 0.01 | > | 0.0103 ± 0.0000 | 0.0093 ± 0.0087 | 1.0 | 42.0 | 8.0 | 0.0234 ± 0.0238 | 0.1111 ± 0.1111 | 0.0012 ± 0.0012 |
| 0.02 | > | 0.0202 ± 0.0000 | 0.0144 ± 0.0097 | 1.7 | 64.7 | 7.3 | 0.0323 ± 0.0231 | 0.1852 ± 0.0642 | 0.0021 ± 0.0007 |
| 0.05 | > (1/3), >= (2/3) | 0.0523 ± 0.0059 | 0.0247 ± 0.0067 | 1.7 | 112.0 | 7.3 | 0.0148 ± 0.0047 | 0.1852 ± 0.0642 | 0.0021 ± 0.0007 |
| 0.1 | > | 0.1000 ± 0.0003 | 0.1053 ± 0.0158 | 2.0 | 482.3 | 7.0 | 0.0042 ± 0.0006 | 0.2222 ± 0.0000 | 0.0025 ± 0.0000 |
| 0.15 | > (2/3), >= (1/3) | 0.1447 ± 0.0154 | 0.1133 ± 0.0194 | 4.3 | 517.0 | 4.7 | 0.0087 ± 0.0084 | 0.4815 ± 0.4491 | 0.0054 ± 0.0050 |
| 0.2 | > (1/3), >= (2/3) | 0.2125 ± 0.0122 | 0.1671 ± 0.0083 | 6.7 | 762.0 | 2.3 | 0.0089 ± 0.0055 | 0.7407 ± 0.4491 | 0.0083 ± 0.0050 |
| 0.3 | > (2/3), >= (1/3) | 0.3009 ± 0.0013 | 0.2055 ± 0.0286 | 9.0 | 936.3 | 0.0 | 0.0096 ± 0.0012 | 1.0000 ± 0.0000 | 0.0112 ± 0.0000 |
| 0.5 | > (2/3), >= (1/3) | 0.4991 ± 0.0183 | 0.2584 ± 0.0058 | 9.0 | 1179.7 | 0.0 | 0.0076 ± 0.0002 | 1.0000 ± 0.0000 | 0.0112 ± 0.0000 |

## Summary over runs: count_outside_topg

| val target | rule | val flag | test flag | TP | FP | FN | P (group) | R (group) | R (all test) |
|---|---|---|---|---|---|---|---|---|---|
| 0.01 | > | 0.0099 ± 0.0006 | 0.0109 ± 0.0020 | 1.0 | 49.0 | 8.0 | 0.0215 ± 0.0202 | 0.1111 ± 0.1111 | 0.0012 ± 0.0012 |
| 0.02 | > (1/3), >= (2/3) | 0.0202 ± 0.0028 | 0.0180 ± 0.0057 | 1.7 | 81.0 | 7.3 | 0.0227 ± 0.0120 | 0.1852 ± 0.0642 | 0.0021 ± 0.0007 |
| 0.05 | > (1/3), >= (2/3) | 0.0529 ± 0.0025 | 0.0367 ± 0.0178 | 2.0 | 166.7 | 7.0 | 0.0136 ± 0.0054 | 0.2222 ± 0.0000 | 0.0025 ± 0.0000 |
| 0.1 | > (2/3), >= (1/3) | 0.0990 ± 0.0158 | 0.0478 ± 0.0192 | 2.0 | 218.0 | 7.0 | 0.0100 ± 0.0033 | 0.2222 ± 0.0000 | 0.0025 ± 0.0000 |
| 0.15 | > | 0.1139 ± 0.0164 | 0.0543 ± 0.0305 | 2.0 | 248.0 | 7.0 | 0.0095 ± 0.0040 | 0.2222 ± 0.0000 | 0.0025 ± 0.0000 |
| 0.2 | > | 0.1139 ± 0.0164 | 0.0543 ± 0.0305 | 2.0 | 248.0 | 7.0 | 0.0095 ± 0.0040 | 0.2222 ± 0.0000 | 0.0025 ± 0.0000 |
| 0.3 | > | 0.1139 ± 0.0164 | 0.0543 ± 0.0305 | 2.0 | 248.0 | 7.0 | 0.0095 ± 0.0040 | 0.2222 ± 0.0000 | 0.0025 ± 0.0000 |
| 0.5 | >= | 0.6289 ± 0.0090 | 0.2071 ± 0.0214 | 9.0 | 943.7 | 0.0 | 0.0095 ± 0.0009 | 1.0000 ± 0.0000 | 0.0112 ± 0.0000 |

## Per run

| score | run | val target | rule | val flag | test flag | TP | FP | FN | P (group) | R (group) | R (all test) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.01 | > | 0.0103 | 0.0041 | 0 | 19 | 9 | 0.0000 | 0.0000 | 0.0000 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.02 | > | 0.0202 | 0.0104 | 1 | 47 | 8 | 0.0208 | 0.1111 | 0.0012 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.05 | >= | 0.0523 | 0.0200 | 1 | 91 | 8 | 0.0109 | 0.1111 | 0.0012 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.1 | > | 0.1002 | 0.1235 | 2 | 566 | 7 | 0.0035 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.15 | >= | 0.1566 | 0.1352 | 2 | 620 | 7 | 0.0032 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.2 | >= | 0.2191 | 0.1765 | 2 | 810 | 7 | 0.0025 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.3 | > | 0.3001 | 0.2385 | 9 | 1088 | 0 | 0.0082 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed0 | 0.5 | > | 0.4836 | 0.2613 | 9 | 1193 | 0 | 0.0075 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.01 | > | 0.0103 | 0.0193 | 2 | 87 | 7 | 0.0225 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.02 | > | 0.0202 | 0.0254 | 2 | 115 | 7 | 0.0171 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.05 | > | 0.0464 | 0.0324 | 2 | 147 | 7 | 0.0134 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.1 | > | 0.0997 | 0.0974 | 2 | 446 | 7 | 0.0045 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.15 | > | 0.1274 | 0.1063 | 9 | 480 | 0 | 0.0184 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.2 | > | 0.1984 | 0.1607 | 9 | 730 | 0 | 0.0122 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.3 | > | 0.3001 | 0.1913 | 9 | 871 | 0 | 0.0102 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed1 | 0.5 | >= | 0.5192 | 0.2517 | 9 | 1149 | 0 | 0.0078 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.01 | > | 0.0103 | 0.0046 | 1 | 20 | 8 | 0.0476 | 0.1111 | 0.0012 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.02 | > | 0.0202 | 0.0074 | 2 | 32 | 7 | 0.0588 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.05 | >= | 0.0582 | 0.0217 | 2 | 98 | 7 | 0.0200 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.1 | > | 0.1002 | 0.0950 | 2 | 435 | 7 | 0.0046 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.15 | > | 0.1502 | 0.0985 | 2 | 451 | 7 | 0.0044 | 0.2222 | 0.0025 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.2 | >= | 0.2199 | 0.1641 | 9 | 746 | 0 | 0.0119 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.3 | >= | 0.3024 | 0.1867 | 9 | 850 | 0 | 0.0105 | 1.0000 | 0.0112 |
| min_prob | 2026-12-22_bgl_deeplog_noend_seed2 | 0.5 | > | 0.4944 | 0.2622 | 9 | 1197 | 0 | 0.0075 | 1.0000 | 0.0112 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.01 | > | 0.0092 | 0.0128 | 0 | 59 | 9 | 0.0000 | 0.0000 | 0.0000 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.02 | >= | 0.0226 | 0.0246 | 1 | 112 | 8 | 0.0088 | 0.1111 | 0.0012 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.05 | >= | 0.0543 | 0.0570 | 2 | 260 | 7 | 0.0076 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.1 | > | 0.0846 | 0.0700 | 2 | 320 | 7 | 0.0062 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.15 | > | 0.1292 | 0.0896 | 2 | 410 | 7 | 0.0049 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.2 | > | 0.1292 | 0.0896 | 2 | 410 | 7 | 0.0049 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.3 | > | 0.1292 | 0.0896 | 2 | 410 | 7 | 0.0049 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed0 | 0.5 | >= | 0.6328 | 0.2317 | 9 | 1057 | 0 | 0.0084 | 1.0000 | 0.0112 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.01 | > | 0.0103 | 0.0109 | 2 | 48 | 7 | 0.0400 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.02 | > | 0.0172 | 0.0150 | 2 | 67 | 7 | 0.0290 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.05 | > | 0.0500 | 0.0291 | 2 | 132 | 7 | 0.0149 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.1 | > | 0.0966 | 0.0372 | 2 | 169 | 7 | 0.0117 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.15 | > | 0.0966 | 0.0372 | 2 | 169 | 7 | 0.0117 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.2 | > | 0.0966 | 0.0372 | 2 | 169 | 7 | 0.0117 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.3 | > | 0.0966 | 0.0372 | 2 | 169 | 7 | 0.0117 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed1 | 0.5 | >= | 0.6187 | 0.1959 | 9 | 892 | 0 | 0.0100 | 1.0000 | 0.0112 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.01 | > | 0.0103 | 0.0089 | 1 | 40 | 8 | 0.0244 | 0.1111 | 0.0012 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.02 | >= | 0.0210 | 0.0143 | 2 | 64 | 7 | 0.0303 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.05 | >= | 0.0543 | 0.0239 | 2 | 108 | 7 | 0.0182 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.1 | >= | 0.1158 | 0.0363 | 2 | 165 | 7 | 0.0120 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.15 | > | 0.1158 | 0.0363 | 2 | 165 | 7 | 0.0120 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.2 | > | 0.1158 | 0.0363 | 2 | 165 | 7 | 0.0120 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.3 | > | 0.1158 | 0.0363 | 2 | 165 | 7 | 0.0120 | 0.2222 | 0.0025 |
| count_outside_topg | 2026-12-22_bgl_deeplog_noend_outside_topg_seed2 | 0.5 | >= | 0.6353 | 0.1937 | 9 | 882 | 0 | 0.0101 | 1.0000 | 0.0112 |
