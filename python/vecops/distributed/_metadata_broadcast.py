# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Rank-local sequence for Store-backed metadata broadcasts."""

import json
import threading


class MetadataBroadcast:
    def __init__(self, store, rank, size):
        self.store, self.rank, self.size = store, rank, size
        self.lock = threading.Lock()
        self.ordinals = {}

    def broadcast(self, value, src):
        if type(src) is not int or not 0 <= src < self.size:
          raise ValueError('metadata source is outside the communicator')
        if self.size == 1:
          return value
        with self.lock:
          ordinal = self.ordinals.get(src, 0)
          self.ordinals[src] = ordinal + 1
          prefix = f'vecops/metadata/{src}/{ordinal}/'
          store = self.store
          if self.rank == src:
            if ordinal:
              previous = f'vecops/metadata/{src}/{ordinal - 1}/'
              store.wait([previous + 'done'])
              for field in ('value', 'readers', 'done'):
                store.delete_key(previous + field)
            store.set(prefix + 'value', json.dumps(value).encode())
            return value
          result = json.loads(store.get(prefix + 'value'))
          if store.add(prefix + 'readers', 1) == self.size - 1:
            store.set(prefix + 'done', b'1')
          return result
