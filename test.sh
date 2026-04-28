sglang serve  \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --dit-cpu-offload \
  --dit-layerwise-offload true \
  --dit-offload-prefetch-size 0.0 \
  --text-encoder-cpu-offload \
  --image-encoder-cpu-offload \
  --vae-cpu-offload \
  --pin-cpu-memory \
  --port 30010


python -m sglang.multimodal_gen.benchmarks.bench_serving  --dataset vbench   --num-prompts 20   --port 30000   --task text-to-image


export FLASHINFER_DISABLE_VERSION_CHECK=1

sglang serve \
  --model-path FireRedTeam/FireRed-Image-Edit-1.0 \
  --num-gpus 1 \
  --enable-torch-compile \
  --warmup \
  --dit-layerwise-offload false \
  --dit-cpu-offload false