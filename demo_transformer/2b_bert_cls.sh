#!/usr/bin/env bash
# 2b  BERT [CLS]-only last layer: on vs off. Input: the "bert:" line of input.txt
source "$(dirname "$0")/common.sh"
tokens bert
make_nocls
run bert_current tb_demo_bert .               mem/bert
run bert_nocls   tb_demo_bert build/src_nocls mem/bert
view waves/bert_current/trace.fst gtkw/t3_bert_cls_on.gtkw
view waves/bert_nocls/trace.fst   gtkw/t3_bert_cls_off.gtkw
