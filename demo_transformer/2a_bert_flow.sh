#!/usr/bin/env bash
# 2a  BERT complete flow. Input: the "bert:" line of input.txt
source "$(dirname "$0")/common.sh"
tokens bert
run bert_current tb_demo_bert . mem/bert
view waves/bert_current/trace.fst gtkw/t1_bert_flow.gtkw
