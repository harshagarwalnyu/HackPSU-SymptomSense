#!/bin/bash
# Start Ollama in background
/bin/ollama serve &
pid=$!

# Wait for Ollama to be ready
echo "Waiting for Ollama to launch..."
until ollama list > /dev/null 2>&1; do
    sleep 2
done
echo "Ollama is ready!"

# Pull DeepSeek-R1 (Reasoning)
if ! ollama list | grep -q "deepseek-r1:8b"; then
    echo "DeepSeek-R1 model not found. Pulling now (this may take a while)..."
    ollama pull deepseek-r1:8b
    echo "DeepSeek-R1 pulled successfully!"
else
    echo "DeepSeek-R1 model already present."
fi

# Pull Llava (Vision)
if ! ollama list | grep -q "llava:7b"; then
    echo "Llava model not found. Pulling now..."
    ollama pull llava:7b
    echo "Llava pulled successfully!"
else
    echo "Llava model already present."
fi

# Keep container running by waiting for the background process
wait $pid
