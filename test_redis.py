import redis
from getpass import getpass

url = getpass("Enter Redis URL: ")

try:
    client = redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=10,
        socket_timeout=10
    )

    if client.ping():
        print("Redis connected successfully!")

    client.set("connection_test", "Working", ex=60)

    print("Write test: Successful")
    print("Read test:", client.get("connection_test"))

    client.delete("connection_test")
    print("Cleanup: Successful")

except redis.exceptions.RedisError as e:
    print("Redis connection failed:", e)