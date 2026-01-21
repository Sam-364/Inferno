#!/usr/bin/env python3
"""Server manager for Inferno Inference Engine.

This script provides a clean interface to start, stop, and manage
the Inferno serving engine.

Usage:
    # Start server
    python scripts/server_manager.py start --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

    # Stop server
    python scripts/server_manager.py stop

    # Check status
    python scripts/server_manager.py status

    # Restart server
    python scripts/server_manager.py restart --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests

# PID file location
PID_FILE = Path.home() / ".inferno" / "server.pid"
LOG_FILE = Path.home() / ".inferno" / "server.log"


def ensure_dir():
    """Ensure the .inferno directory exists."""
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)


def get_pid() -> Optional[int]:
    """Get the server PID if running."""
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
        # Check if process exists
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError, PermissionError):
        PID_FILE.unlink(missing_ok=True)
        return None


def is_server_running(host: str = "localhost", port: int = 8000) -> bool:
    """Check if the server is responding."""
    try:
        resp = requests.get(f"http://{host}:{port}/health", timeout=2)
        return resp.status_code == 200
    except:
        return False


def start_server(
    model: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    dtype: str = "float16",
    max_model_len: Optional[int] = None,
    gpu_memory_utilization: float = 0.9,
    tensor_parallel_size: int = 1,
    foreground: bool = False,
    **kwargs
) -> bool:
    """Start the Inferno server.

    Args:
        model: HuggingFace model ID
        host: Host to bind to
        port: Port to listen on
        dtype: Data type (float16, bfloat16, float32)
        max_model_len: Maximum model context length
        gpu_memory_utilization: GPU memory fraction to use
        tensor_parallel_size: Number of GPUs for tensor parallelism
        foreground: Run in foreground (don't daemonize)

    Returns:
        True if server started successfully
    """
    ensure_dir()

    # Check if already running
    pid = get_pid()
    if pid:
        print(f"Server already running with PID {pid}")
        return False

    # Build command
    cmd = [
        sys.executable, "-m", "inferno.api.server",
        "--model", model,
        "--host", host,
        "--port", str(port),
        "--dtype", dtype,
        "--gpu-memory-utilization", str(gpu_memory_utilization),
    ]

    if max_model_len:
        cmd.extend(["--max-model-len", str(max_model_len)])

    if tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])

    print(f"Starting Inferno server...")
    print(f"  Model: {model}")
    print(f"  Host: {host}:{port}")
    print(f"  Dtype: {dtype}")

    if foreground:
        # Run in foreground
        try:
            process = subprocess.Popen(cmd)
            PID_FILE.write_text(str(process.pid))

            # Register cleanup
            def cleanup():
                stop_server()
            atexit.register(cleanup)

            # Wait for server
            process.wait()
            return True
        except KeyboardInterrupt:
            print("\nShutting down...")
            stop_server()
            return True
    else:
        # Run as daemon
        with open(LOG_FILE, 'w') as log:
            process = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        PID_FILE.write_text(str(process.pid))

        # Wait for server to be ready
        print("Waiting for server to start...")
        for i in range(120):  # 2 minute timeout
            if is_server_running(host if host != "0.0.0.0" else "localhost", port):
                print(f"Server started successfully (PID: {process.pid})")
                print(f"  URL: http://{host}:{port}")
                print(f"  Logs: {LOG_FILE}")
                return True

            # Check if process died
            if process.poll() is not None:
                print(f"Server failed to start. Check logs: {LOG_FILE}")
                PID_FILE.unlink(missing_ok=True)
                return False

            time.sleep(1)
            if i % 10 == 0:
                print(f"  Still starting... ({i}s)")

        print(f"Server startup timed out. Check logs: {LOG_FILE}")
        return False


def stop_server(force: bool = False) -> bool:
    """Stop the Inferno server.

    Args:
        force: Use SIGKILL instead of SIGTERM

    Returns:
        True if server was stopped
    """
    pid = get_pid()
    if not pid:
        print("No server running")
        return True

    print(f"Stopping server (PID: {pid})...")

    try:
        sig = signal.SIGKILL if force else signal.SIGTERM
        os.kill(pid, sig)

        # Wait for process to exit
        for _ in range(30):  # 30 second timeout
            try:
                os.kill(pid, 0)
                time.sleep(1)
            except ProcessLookupError:
                break

        PID_FILE.unlink(missing_ok=True)
        print("Server stopped")
        return True

    except ProcessLookupError:
        PID_FILE.unlink(missing_ok=True)
        print("Server was not running")
        return True
    except PermissionError:
        print(f"Permission denied to stop process {pid}")
        return False


def get_status(host: str = "localhost", port: int = 8000) -> dict:
    """Get server status.

    Returns:
        Status dictionary
    """
    pid = get_pid()
    running = is_server_running(host, port)

    status = {
        "running": running,
        "pid": pid,
        "url": f"http://{host}:{port}" if running else None,
    }

    if running:
        try:
            # Get model info
            resp = requests.get(f"http://{host}:{port}/v1/models", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("data"):
                    status["model"] = data["data"][0]["id"]
        except:
            pass

    return status


def print_status(host: str = "localhost", port: int = 8000):
    """Print server status."""
    status = get_status(host, port)

    print("\n" + "="*50)
    print("INFERNO SERVER STATUS")
    print("="*50)

    if status["running"]:
        print(f"  Status:  RUNNING")
        print(f"  PID:     {status['pid']}")
        print(f"  URL:     {status['url']}")
        if status.get("model"):
            print(f"  Model:   {status['model']}")
    else:
        print(f"  Status:  STOPPED")
        if status["pid"]:
            print(f"  (Stale PID file found: {status['pid']})")

    print("="*50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Inferno Server Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  start     Start the server
  stop      Stop the server
  restart   Restart the server
  status    Check server status
  logs      View server logs

Examples:
  # Start server with a model
  python server_manager.py start --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

  # Start with custom settings
  python server_manager.py start --model meta-llama/Llama-2-7b-hf --port 8080 --dtype bfloat16

  # Run in foreground (for debugging)
  python server_manager.py start --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --foreground

  # Stop the server
  python server_manager.py stop

  # Check status
  python server_manager.py status
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Start command
    start_parser = subparsers.add_parser("start", help="Start the server")
    start_parser.add_argument("--model", "-m", required=True, help="Model ID")
    start_parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    start_parser.add_argument("--port", "-p", type=int, default=8000, help="Port")
    start_parser.add_argument("--dtype", default="float16",
                              choices=["float16", "bfloat16", "float32"])
    start_parser.add_argument("--max-model-len", type=int, help="Max context length")
    start_parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    start_parser.add_argument("--tensor-parallel-size", type=int, default=1)
    start_parser.add_argument("--foreground", "-f", action="store_true",
                              help="Run in foreground")

    # Stop command
    stop_parser = subparsers.add_parser("stop", help="Stop the server")
    stop_parser.add_argument("--force", "-f", action="store_true",
                             help="Force kill")

    # Restart command
    restart_parser = subparsers.add_parser("restart", help="Restart the server")
    restart_parser.add_argument("--model", "-m", required=True, help="Model ID")
    restart_parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    restart_parser.add_argument("--port", "-p", type=int, default=8000, help="Port")
    restart_parser.add_argument("--dtype", default="float16")
    restart_parser.add_argument("--max-model-len", type=int)
    restart_parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    restart_parser.add_argument("--tensor-parallel-size", type=int, default=1)

    # Status command
    status_parser = subparsers.add_parser("status", help="Check server status")
    status_parser.add_argument("--host", default="localhost")
    status_parser.add_argument("--port", "-p", type=int, default=8000)

    # Logs command
    logs_parser = subparsers.add_parser("logs", help="View server logs")
    logs_parser.add_argument("--follow", "-f", action="store_true",
                             help="Follow log output")
    logs_parser.add_argument("--lines", "-n", type=int, default=50,
                             help="Number of lines to show")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "start":
        success = start_server(
            model=args.model,
            host=args.host,
            port=args.port,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            foreground=args.foreground,
        )
        sys.exit(0 if success else 1)

    elif args.command == "stop":
        success = stop_server(force=args.force)
        sys.exit(0 if success else 1)

    elif args.command == "restart":
        stop_server()
        time.sleep(2)
        success = start_server(
            model=args.model,
            host=args.host,
            port=args.port,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
        )
        sys.exit(0 if success else 1)

    elif args.command == "status":
        print_status(args.host, args.port)

    elif args.command == "logs":
        if not LOG_FILE.exists():
            print(f"No log file found: {LOG_FILE}")
            sys.exit(1)

        if args.follow:
            # Follow mode
            subprocess.run(["tail", "-f", "-n", str(args.lines), str(LOG_FILE)])
        else:
            subprocess.run(["tail", "-n", str(args.lines), str(LOG_FILE)])


if __name__ == "__main__":
    main()
