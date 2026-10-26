
import asyncio
import time
import statistics
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
    timeout=120.0,
)

async def test_request(model):
    start = time.perf_counter()
    first = None
    tokens = 0

    stream = await client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": (
                "Explain continuous batching, KV caching, "
                "and PagedAttention in approximately 200 words."
            )
        }],
        max_tokens=256,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta and first is None:
                first = time.perf_counter()

        if chunk.usage:
            tokens = chunk.usage.completion_tokens

    end = time.perf_counter()

    return {
        "ttft": first - start if first else None,
        "latency": end - start,
        "tokens": tokens,
    }


async def benchmark(concurrency):
    model = (await client.models.list()).data[0].id

    start = time.perf_counter()

    results = await asyncio.gather(
        *(test_request(model) for _ in range(concurrency))
    )

    elapsed = time.perf_counter() - start
    total_tokens = sum(r["tokens"] for r in results)
    ttfts = [r["ttft"] for r in results if r["ttft"] is not None]

    print(f"\nConcurrent requests: {concurrency}")
    print(f"Wall time: {elapsed:.2f}s")
    print(f"Mean TTFT: {statistics.mean(ttfts):.2f}s")
    print(f"Mean E2E: {statistics.mean(r['latency'] for r in results):.2f}s")
    print(f"Output throughput: {total_tokens / elapsed:.1f} tokens/s")
    print(f"Requests/s: {concurrency / elapsed:.2f}")


async def main():
    for n in [100, 150, 200, 250]:
        await benchmark(n)

asyncio.run(main())
