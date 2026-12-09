#!/bin/bash
pkill -INT -f "^python3 cam_stream.py"; sleep 2; pkill -KILL -f "^python3 cam_stream.py"
pgrep -af cam_stream | grep -v pgrep || echo "stream stopped"
