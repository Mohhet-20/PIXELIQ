#!/bin/sh
# Starts the PIXELIQ backend as the unprivileged user pixeliq (UID/GID 10001).
#
# Docker Compose starts the container as 10001 already (compose.yaml, user:), so this only runs the command.
# A hosting platform may start it as root with a persistent disk mounted at /app/data that root owns. Then the
# data directory is handed to 10001 and root is dropped for good (no new privileges) before the service starts,
# so the server never runs as root.
set -eu

if [ "$(id -u)" = "0" ]; then
    chown -R 10001:10001 /app/data
    exec setpriv --reuid=10001 --regid=10001 --clear-groups --no-new-privs -- "$@"
fi
exec "$@"
