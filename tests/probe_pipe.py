import sys
import time

pipe_name = r"\\.\pipe\ApriltagPipeIn"

def test_pipe():
    print(f"Attempting to connect to {pipe_name}...")
    try:
        with open(pipe_name, "rb+", buffering=0) as pipe:
            print("Connected. Sending 'numtrackers'...")
            pipe.write(b"numtrackers\0")
            resp = pipe.read(1024)
            print(f"Response: {resp.decode('utf-8', errors='ignore')}")
            
            print("Sending 'getdevicepose 0'...")
            pipe.write(b"getdevicepose 0\0")
            resp = pipe.read(1024)
            print(f"Response: {resp.decode('utf-8', errors='ignore')}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_pipe()
