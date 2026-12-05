CUDA_VISIBLE_DEVICES=0 python ./conmap/models/downstream/segmenter.py --gpus 1 --data_pct 0.01 --dataset siim --batch_size 8 --learning_rate 5e-4
CUDA_VISIBLE_DEVICES=0 python ./conmap/models/downstream/segmenter.py --gpus 1 --data_pct 0.1 --dataset siim --batch_size 16 --learning_rate 5e-4
CUDA_VISIBLE_DEVICES=0 python ./conmap/models/downstream/segmenter.py --gpus 1 --data_pct 1 --dataset siim --batch_size 32 --learning_rate 5e-4
CUDA_VISIBLE_DEVICES=0 python ./conmap/models/downstream/segmenter.py --gpus 1 --data_pct 0.01 --dataset rsna --batch_size 16 --learning_rate 5e-4
CUDA_VISIBLE_DEVICES=0 python ./conmap/models/downstream/segmenter.py --gpus 1 --data_pct 0.1 --dataset rsna --batch_size 16 --learning_rate 5e-4
CUDA_VISIBLE_DEVICES=0 python ./conmap/models/downstream/segmenter.py --gpus 1 --data_pct 1 --dataset rsna --batch_size 16 --learning_rate 5e-4