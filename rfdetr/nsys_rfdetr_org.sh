outdir="./nsight-system/org"

# 디렉토리가 없으면 (-d 거짓) 생성
if [ ! -d "$outdir" ]; then
    mkdir -p "$outdir"
fi

for type in fp16 , fp32
do
    for model in nano small medium base large
    do


        declare -a resolution
        if [[ "$model" == "base" || "$model" == "large" ]]; then
        resolution=(224 448 672 896 1120)
        else
        resolution=(224 384 512 576 768 1152)
        fi
        export CUDA_VISIBLE_DEVICES=1
        for res in "${resolution[@]}"; do
             
            for size in 1 2 4 8 16 32 #64 128 
            do

                if [ -f "$outdir/rfdetr-$model-resolution-$res${suffix}-batch-$size-$type.nsys-rep" ]; then
                    echo "Skipping $outdir/rfdetr-$model-resolution-$res${suffix}-batch-$size-$type, result file already exists."
                    continue
                fi
                
                echo "python rfdetr_infer.py --batch $size --model-size $model --resolution $res --dtype $type"
                # python rtdetr_infer.py --batch $size --model-size $model -resolution $res
                # echo "nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu  --capture-range=cudaProfilerApi --capture-range-end=stop --cudabacktrace=true -x true -o $outdir/$config-fused-window-triton-fp16-batch-$size python -m torch.distributed.launch --nproc_per_node 1 --master_port 15345 main_triton.py --eval --cfg $config_file --resume $pth_file --data-path imagenet --batch-size $size "
                # nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu  --capture-range=cudaProfilerApi --capture-range-end=stop --cudabacktrace=true -x true -o $outdir/$config-fused-window-triton-fp16-batch-$size python -m torch.distributed.launch --nproc_per_node 1 --master_port 15345 main_triton.py --eval --cfg $config_file --resume $pth_file --data-path imagenet --batch-size $size 
                nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu  --capture-range=cudaProfilerApi --capture-range-end=stop --cudabacktrace=true -x true -o $outdir/rfdetr-$model-resolution-$res-batch-$size-$type python rfdetr_infer.py --batch $size --model-size $model --resolution $res --dtype $type
            done

        done
    done
done