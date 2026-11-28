#!/usr/bin/env bash
# clear pause/skip markers, then start the runner again (run inside tmux, env activated)
B=${VQ_BASE:-$HOME/VLA_Wave1}
python -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA', ok); sys.exit(0 if ok else 1)" || { echo "CUDA not available -> stop"; exit 1; }
rm -f $B/queue/PAUSE $B/queue/STOP $B/queue/state/*.skip
ls $B/queue/state/*.paused 2>/dev/null | sed 's#.*/#will resume: #'
exec bash $B/code/vq.sh
