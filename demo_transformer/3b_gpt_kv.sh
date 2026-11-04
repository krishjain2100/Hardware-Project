#!/usr/bin/env bash
# 3b  GPT KV cache on vs off. Input: the "gpt:" line of input.txt. The cache-off run takes ~10 minutes.
source "$(dirname "$0")/common.sh"
tokens gpt
run gpt_current tb_demo_gpt . mem/gpt
run gpt_nokv    tb_demo_gpt . mem/gpt +kv=0
view waves/gpt_current/trace.fst gtkw/t2_gpt_kv_on.gtkw
view waves/gpt_nokv/trace.fst    gtkw/t2_gpt_kv_off.gtkw
