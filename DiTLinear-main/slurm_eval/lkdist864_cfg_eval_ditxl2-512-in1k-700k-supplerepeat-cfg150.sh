set -x


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist864_train_ditxl2-512-in1k/002-DiT-XL-2/checkpoints/0700000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist864_eval_ditxl2-512-in1k-700k-cfg150-supple'

srun -p gvembodied \
    --job-name=lkdist864_eval_ditxl2-512-in1k-700k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.50 --image-size 512 --per-proc-batch-size 16 --ckpt $PRETRAINED --sample-dir $SAMPLE


