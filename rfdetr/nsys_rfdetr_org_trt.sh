outdir="./nsight-system/trt"

# 디렉토리가 없으면 (-d 거짓) 생성
if [ ! -d "$outdir" ]; then
    mkdir -p "$outdir"
fi

for type in fp16  fp32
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
             
            for size in 1 2 4 8 16 32 64 128 
            do

                if [ -f "$outdir/rfdetr-$model-resolution-$res-batch-$size-$type-trt.nsys-rep" ]; then
                    echo "Skipping $outdir/rfdetr-$model-resolution-$res-batch-$size-$type-trt, result file already exists."
                    continue
                fi
                echo "python rfdetr_infer_onnx.py --batch $size --model-size $model --resolution $res --dtype $type"
                python rfdetr_infer_onnx.py --batch $size --model-size $model --resolution $res --dtype $type

                if [ $? -ne 0 ]; then
                    echo "ONNX EXPORT FAILED"
                    continue
                fi
                echo " TRT EXEC START"
                echo "trtexec --onnx=rfdetr.onnx --saveEngine=rfdetr.trt"
                trtexec --onnx=rfdetr.onnx --saveEngine=rfdetr.trt
                echo " TRT EXEC END"
                
                echo "nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu  --capture-range=cudaProfilerApi --capture-range-end=stop --cudabacktrace=true -x true -o $outdir/rfdetr-$model-resolution-$res-batch-$size-$type-trt python rfdetr_infer_trt.py --batch $size --model-size $model --resolution $res --dtype $type"
                nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu  --capture-range=cudaProfilerApi --capture-range-end=stop --cudabacktrace=true -x true -o $outdir/rfdetr-$model-resolution-$res-batch-$size-$type-trt python rfdetr_infer_trt.py --batch $size --model-size $model --resolution $res --dtype $type
            done

        done
    done
done