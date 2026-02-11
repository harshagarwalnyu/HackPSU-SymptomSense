import asyncio
import httpx
import time
import json

async def send_request(client, query_id):
    url = "http://localhost:8000/api/process_input"
    payload = {"text_query": f"Concurrent test query {query_id}"}
    try:
        start = time.time()
        response = await client.post(url, json=payload, timeout=60.0)
        duration = time.time() - start
        print(f"Request {query_id}: Status {response.status_code}, Duration {duration:.2f}s")
        return response.status_code == 200
    except Exception as e:
        print(f"Request {query_id} failed: {e}")
        return False

async def main():
    print("🚀 Starting Concurrency Test (10 Parallel Requests)...")
    async with httpx.AsyncClient() as client:
        tasks = [send_request(client, i) for i in range(10)]
        results = await asyncio.gather(*tasks)
    
    success_count = sum(1 for r in results if r)
    print(f"\n📊 Results: {success_count}/10 successful")

if __name__ == "__main__":
    asyncio.run(main())
