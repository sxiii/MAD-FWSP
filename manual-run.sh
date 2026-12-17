cd ~/ai-models/MAD-FWSP
HC_PLAIN=1 ./vendor/MAD-Engine/target/release/amd-engine-server \
  --model ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf \
  --ngram ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg \
  --fwsp dry-run --fwsp-journal logs/manual.fwsp.jsonl \
  --port 18093 --ctx 65536
