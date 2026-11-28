#!/usr/bin/env bash
# pause now: running job saves/keeps its last checkpoint and the runner exits (~10 s + grace)
touch ${VQ_BASE:-$HOME/VLA_Wave1}/queue/PAUSE && echo "PAUSE requested; watch: tail -f ${VQ_BASE:-$HOME/VLA_Wave1}/logs/queue.log"
