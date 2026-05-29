outdir="./nsight-system/csv"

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
            for backend in  org  trt  torchcompile #trt 
            do
                # echo $backend
                temp_outdir="./nsight-system/$backend"
                for size in 1 2 4 8 16 32 64 128 
                do

                    case "$backend" in
                        org)           suffix="";;
                        torchcompile)  suffix="-torchcompile";;
                        trt)           suffix="-trt";;
                        esac
                    
                    db="$temp_outdir/rfdetr-$model-resolution-$res-batch-$size-$type${suffix}"
                    if [ ! -f "$db.nsys-rep" ]; then
                        # echo "Skipping $db, result file not exists."
                        continue
                    fi

                    echo "$db"
                    csv_dir="$outdir/rfdetr-$model-resolution-$res-$backend-batch-$size-$type"

                    if [[ "$backend" == "torchcompile" ]]; then
                        file="$db.json"
                        echo "torch    compile"
                        nsys export -t json -o $db.json $db.nsys-rep
                        python nsight-system/torchcompile_stats.py  --output "$csv_dir.csv" $file
                    else
                        echo "torch not compile"
                        # nsys stats -r nvtx_gpu_proj_trace --format csv --output $db "$db.nsys-rep"
                        # file="${db}_nvtx_gpu_proj_trace.csv"
                        # python nsight-system/stats.py --input $file --output "$csv_dir.csv"
                    fi
                    # echo "$backend"
                    # if [ ! -f "$db.sqlite" ]; then
                    #     echo "Skipping $db.sqlite, result file not exists."
                    #     # echo "nsys export -t sqlite -o "$db" "$db.nsys-rep" "
                    #     nsys export -t sqlite -o "$db.sqlite" "$db.nsys-rep"
                    # fi

                    # sqlite3 -csv -header "$sql" "
                    #         SELECT
                    #         text,
                    #         (end - start) * 1e-6 AS dur_ms
                    #         FROM NVTX_EVENTS
                    #         WHERE text LIKE '%iterations%'
                    #         AND end IS NOT NULL
                    #         ORDER BY start;
                    #         " > "$csv_dir.csv" 

                    

                    
                done
            done

        done
    done
done