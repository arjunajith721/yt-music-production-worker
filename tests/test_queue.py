
from app.queue import MemoryJobQueue


async def test_memory_queue_roundtrip():
    queue = MemoryJobQueue()
    await queue.connect()
    await queue.enqueue("job-a")
    await queue.enqueue("job-b")
    assert await queue.dequeue(timeout=0.1) == "job-a"
    assert await queue.dequeue(timeout=0.1) == "job-b"
    assert await queue.dequeue(timeout=0.05) is None
    await queue.ack("job-b")
    await queue.close()


async def test_enqueue_fifo_order():
    queue = MemoryJobQueue()
    for job in ("1", "2", "3"):
        await queue.enqueue(job)
    received = [await queue.dequeue(timeout=0.1) for _ in range(3)]
    assert received == ["1", "2", "3"]
