#!/usr/bin/env bash
B=${VQ_BASE:-$HOME/VLA_Wave1}
tail -n 8 $B/logs/queue.log
echo "-- states:"; for s in start done fail paused skip; do printf "%-7s %s\n" $s "$(ls $B/queue/state/*.$s 2>/dev/null | sed 's#.*/##; s#\..*##' | tr '\n' ' ')"; done
nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,clocks.sm,utilization.gpu --format=csv,noheader 2>/dev/null
