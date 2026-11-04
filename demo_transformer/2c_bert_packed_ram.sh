#!/usr/bin/env bash
# 2c  BERT one shared activation RAM: before (old RTL) vs after. Input: the "bert:" line of input.txt
source "$(dirname "$0")/common.sh"
tokens bert
run bert_before  tb_demo_bert_before rtl_before mem/bert
run bert_current tb_demo_bert        .          mem/bert
view waves/bert_before/trace.fst  gtkw/t4_bert_before.gtkw
view waves/bert_current/trace.fst gtkw/t4_bert_after.gtkw
