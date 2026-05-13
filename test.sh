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


PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True sglang serve  --model-path FireRedTeam/FireRed-Image-Edit-1.0   --num-gpus 1   --enable-torch-compile   --warmup   --dit-layerwise-offload true

curl -sS -X POST http://127.0.0.1:30000/v1/images/edits   -F "url=https://picsum.photos/id/40/512/512"   -F "prompt=Change the cat into a dog"   -F "num_inference_steps=20"   -F "seed=42"   -F "size=512x512"   -F "response_format=b64_json"   -o response.json   -w "HTTP: %{http_code}  Time: %{time_total}s  Size: %{size_download}B\n" 2>&1