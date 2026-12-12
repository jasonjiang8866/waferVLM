#!/usr/bin/env bash
# Encrypt into a temporary file and publish it only after OpenSSL succeeds.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash scripts/seal_dino_size_holdout.sh CERT_PEM INPUT OUTPUT" >&2
  exit 2
fi
umask 077
tmp=$(mktemp -- "${3}.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
openssl cms -encrypt -binary -outform DER -aes-256-gcm \
  -in "$2" -out "$tmp" -recip "$1" -keyopt rsa_padding_mode:oaep -keyopt rsa_oaep_md:sha256
mv -T -- "$tmp" "$3"
