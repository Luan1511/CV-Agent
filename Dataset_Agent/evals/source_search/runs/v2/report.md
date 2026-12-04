# RQ2 — chất lượng tìm nguồn (top-5)

12 yêu cầu · 193 nguồn đã chấm · 0 chấm bởi người, 193 chấm sơ bộ tự động (cần duyệt lại).

| Hệ thống | P@5 strict | P@5 lenient | nDCG@5 | Tỉ lệ không dùng được | Success@5 |
|---|---|---|---|---|---|
| baseline | 0.15 | 0.38 | 0.23 | 0.62 | 0.42 |
| search_prior | 0.18 | 0.60 | 0.33 | 0.40 | 0.42 |
| no_probe | 0.62 | 0.95 | 0.96 | 0.00 | 0.75 |
| full | 0.63 | 0.93 | 0.97 | 0.00 | 0.75 |
| full_no_ref | 0.55 | 0.93 | 0.92 | 0.00 | 0.75 |

## Theo yêu cầu (P@5 strict: baseline → full)

| Yêu cầu | Nhóm | baseline | no_probe | full | full_no_ref |
|---|---|---|---|---|---|
| r01 | common | 0.0 | 0.8 | 0.8 | 0.4 |
| r02 | common | 0.0 | 0.6 | 0.6 | 0.4 |
| r03 | common | 0.2 | 1.0 | 1.0 | 1.0 |
| r04 | common | 0.0 | 0.4 | 0.6 | 0.2 |
| r05 | common | 0.2 | 1.0 | 1.0 | 1.0 |
| r06 | common | 0.2 | 1.0 | 1.0 | 1.0 |
| r07 | classification | 0.0 | 1.0 | 1.0 | 1.0 |
| r08 | classification | 1.0 | 1.0 | 1.0 | 1.0 |
| r09 | local | 0.2 | 0.6 | 0.6 | 0.6 |
| r10 | local | 0.0 | 0.0 | 0.0 | 0.0 |
| r11 | local | 0.0 | 0.0 | 0.0 | 0.0 |
| r12 | local | 0.0 | 0.0 | 0.0 | 0.0 |
