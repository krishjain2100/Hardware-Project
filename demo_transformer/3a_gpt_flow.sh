#!/usr/bin/env bash
# 3a  GPT complete flow. Input: the "gpt:" line of input.txt
source "$(dirname "$0")/common.sh"
tokens gpt
run gpt_current tb_demo_gpt . mem/gpt
view waves/gpt_current/trace.fst gtkw/t1_gpt_flow.gtkw
