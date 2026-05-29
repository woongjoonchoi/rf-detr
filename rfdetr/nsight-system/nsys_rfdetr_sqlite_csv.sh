outdir="./aggregation"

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

            # if [ -f "$outdir/rfdetr-$model-resolution-$res-$type.csv" ]; then
            #     echo "Skipping $outdir/rfdetr-$model-resolution-$res-batch-$size-$type-trt, result file already exists."
            #     continue
            # fi
            FILES=()  # bash array
            for backend in org torchcompile trt 
            do
                # echo $backend
                temp_outdir="./csv"
                for size in 1 2 4 8 16 32 64 128 
                do

                    case "$backend" in
                        org)           suffix="-org";;
                        torchcompile)  suffix="-torchcompile";;
                        trt)           suffix="-trt";;
                        esac
                    
                    
                    db="$temp_outdir/rfdetr-$model-resolution-$res${suffix}-batch-$size-$type"
                    # echo $db
                    if [ -f "$db.csv" ]; then   
                        # echo "Skipping $db, result file not exists."
                        FILES+=("$db.csv")
                        # continue
                    fi
  
                done
            done
            # echo "$temp_outdir/rfdetr-$model-resolution-$res-$type"
            # echo "${FILES[@]}"
            python aggregate.py -o aggregation "${FILES[@]}"
        done
    done
done