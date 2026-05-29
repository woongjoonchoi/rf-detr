rep="./org/rfdetr-base-resolution-224-batch-1-fp16.nsys-rep"
base="rfdetr-base-resolution-224-batch-1-fp16"


# 1) NVTX push/pop 트레이스 CSV로 덤프
# nsys stats -r nvtx_gpu_proj_trace --format csv --output - "$rep" > "$base"
nsys stats -r nvtx_gpu_proj_trace --format csv --output $base "$rep"
# 생성: ${base}_nvtx_pushpop_trace.csv
file="${base}_nvtx_gpu_proj_trace.csv"
echo $file
python stats.py --input $file --output "$base.csv"