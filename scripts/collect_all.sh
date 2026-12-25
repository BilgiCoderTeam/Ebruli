#!/bin/bash
# 1. aşama verisi (~40 bin örnek). Yarıda kesilirse yeniden çalıştırın: var olanı atlar. Disk 10 GB'ın altına inerse durur.
set -uo pipefail; cd "$(dirname "$0")/.."
ebruli collect text_tr -n 4000
ebruli collect commons -n 3000
ebruli collect itu_short -n 3000
ebruli collect itu_long -n 4000
ebruli collect pd12m_tr -n 26000
ebruli report
