#!/bin/bash
# usage: run_all.sh holdout|exploratory  (binaries built into $1's sibling dir W)
W=$2
if [ "$1" = holdout ]; then
  "$W/holdout" 0 .01 0.038461538461538464 .0004 140.670683 0 20261229 4096 ../results/holdout_full.csv
  "$W/holdout" 0 .01 0.038461538461538464 .0004 140.670683 1 20261230 4096 ../results/holdout_control.csv
else
  "$W/holdout" 0 .01 0.038461538461538464 .0004 140.670683 0 31337001 262144
  "$W/holdout" 0 .01 0.038461538461538464 .0004 140.670683 1 31337002 262144
  while read -r l; do case "$l" in E3*) "$W/holdout" ${l#E3 };; *) "$W/general" $l;; esac; done < ../results/exploratory_commands.txt
fi
