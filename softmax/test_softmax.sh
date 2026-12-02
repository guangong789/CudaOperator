#!/bin/bash
exec "$(dirname -- "${BASH_SOURCE[0]}")/../scripts/test_module.sh" softmax "$@"
