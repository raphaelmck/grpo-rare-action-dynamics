#!/bin/bash
# literal algorithm (mode 1) against event chain (mode 0); args: rho delta s1 L control seed paths
for ctl in 0 1; do for cell in ".06 .1 .2 7" ".05 .15 .5 8" ".08 -.1 .3 5" ".03 .05 1 9"; do for mode in 0 1; do "$1" $mode $cell $ctl 888$mode 1000000; done; done; done
