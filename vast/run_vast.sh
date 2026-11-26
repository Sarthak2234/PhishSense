#!/usr/bin/env bash
# Run on the Vast.ai machine inside the unpacked bundle folder:  bash run_vast.sh
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q transformers accelerate pyarrow scikit-learn pandas
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('torch', torch.__version__, 'GPU ok')"

for RUN in A B; do
  python train_transformer.py --run "$RUN" --data emails.parquet --model distilroberta-base \
         --out outputs_transformer --epochs 3 --max_len 256 --bs 32 2>&1 | tee "train_$RUN.log"
done

tar czf results.tar.gz outputs_transformer train_A.log train_B.log
echo "DONE -> $(pwd)/results.tar.gz"
