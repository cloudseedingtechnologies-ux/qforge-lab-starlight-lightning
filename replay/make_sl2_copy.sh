#!/bin/sh
# The lane module creates directories/env vars under a hard-coded TMP_ROOT at import time. Make a copy that points TMP_ROOT somewhere you choose.
# usage: sh replay/make_sl2_copy.sh /scratch/dir  -> writes replay/sl2_copy.py
sed -e "s#^TMP_ROOT = .*#TMP_ROOT = Path('$1')#" src/ANTIGRAVITY_ad1_1_starlight_lightning_v2.py > replay/sl2_copy.py
