#!/bin/bash
# Stream one capture member from the NetsLab-5GORAN-IDD Zenodo archive and write per-second tunnel features.
# usage: code/run_one.sh <Zip> <member path>   (run from the repository root)
z=$1; m=$2; out=work/net/$(basename $(dirname $(dirname $m)))__$(basename $m .pcap).csv
[ -s "$out.done" ] && exit 0
python3 code/stream.py "$z" "$m" | ./code/agg 172.31.0.1 > "$out.tmp" 2> "$out.log" && mv "$out.tmp" "$out" && echo ok > "$out.done"
