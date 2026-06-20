
export CUDA_VISIBLE_DEVICES=0
source ~/miniconda3/etc/profile.d/conda.sh
#conda activate pytorch_env
conda activate GSAM

numbers=()
for i in {250..251}; do
    numbers+=("$i")
done

#need to modify the data_number
mkdir -p result_txt

for number in "${numbers[@]}"; do
  nohup bash -c "python generate_box_by_groundingdino.py --data_number=sa_000$number && python generate_mask.py --data_number=sa_000$number" > result_txt/$number.txt &
  wait $!
done
conda deactivate
