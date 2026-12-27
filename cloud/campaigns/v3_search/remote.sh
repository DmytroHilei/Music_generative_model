# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Sourced by ship.sh and pull.sh. Takes the ssh arguments as vast.ai prints them (-p PORT root@HOST -L ...):
# sets HOST, SSH (command as an array) and RSH (the same for rsync -e). The port forward is dropped, only a login needs it.
HOST= PORT=22
while [ $# -gt 0 ]; do
    case $1 in
        -p) PORT=$2; shift ;;
        -L) shift ;;
        ssh) ;;
        *@*) HOST=$1 ;;
        *) echo "unknown argument: $1"; exit 1 ;;
    esac
    shift
done
[ -n "$HOST" ] || { echo "usage: $0 -p PORT root@HOST"; exit 1; }
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o LogLevel=ERROR "$HOST")
RSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o LogLevel=ERROR"
REMOTE=music   # the folder in the remote home
