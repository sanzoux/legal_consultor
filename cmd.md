## The embedder
the embedder uses two model initially
### start the embedder in the background
```
nohup uv run python -u run_embedder.py --embedder qwen --file data/chunks/code_penal_chunks.jsonl --recreate > embedder.log 2>&1 &
```
### Save the new PID
```
echo $! > embedder.pid
```