# Retrieval Error Analysis (Missed at Top-3)

## Mode: `bm25` (4 misses)

- **q01**: Lái xe ô tô vượt đèn đỏ bị phạt bao nhiêu tiền và bị trừ bao nhiêu điểm bằng lái?
  - Expected: `nd168_2024 Điều ['6']`
  - Top-3 retrieved: `Luật 36/2024/QH15 - Điều 47, NĐ 168/2024/NĐ-CP - Điều 36, NĐ 168/2024/NĐ-CP - Điều 21, Khoản 4`

- **q02**: Đi xe máy vượt đèn đỏ phạt mấy triệu và trừ bao nhiêu điểm GPLX?
  - Expected: `nd168_2024 Điều ['7']`
  - Top-3 retrieved: `Luật 36/2024/QH15 - Điều 27, Khoản 3, Luật 36/2024/QH15 - Điều 11, Khoản 4, NĐ 168/2024/NĐ-CP - Điều 36`

- **q06**: Đi xe máy không đội mũ bảo hiểm hoặc cài quai không đúng quy cách bị phạt bao nhiêu tiền?
  - Expected: `nd168_2024 Điều ['7']`
  - Top-3 retrieved: `NĐ 168/2024/NĐ-CP - Điều 9, Khoản 4, Luật 36/2024/QH15 - Điều 33, Khoản 2, NĐ 168/2024/NĐ-CP - Điều 12, Khoản 5`

- **q11**: Mở cửa xe ô tô không bảo đảm an toàn gây tai nạn giao thông bị phạt bao nhiêu tiền?
  - Expected: `nd168_2024 Điều ['6']`
  - Top-3 retrieved: `NĐ 168/2024/NĐ-CP - Điều 8, Khoản 8, Luật 36/2024/QH15 - Điều 19, NĐ 168/2024/NĐ-CP - Điều 21, Khoản 11`

## Mode: `dense` (0 misses)

- No misses at Top-3.

## Mode: `hybrid` (0 misses)

- No misses at Top-3.
