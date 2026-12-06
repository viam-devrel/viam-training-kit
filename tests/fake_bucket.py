"""In-memory stand-in for a google.cloud.storage Bucket, with generation preconditions."""

import threading
from datetime import datetime, timedelta, timezone

from google.api_core.exceptions import NotFound, PreconditionFailed


class Bucket:
    def __init__(self):
        self.objs, self.mu, self.gen = {}, threading.Lock(), 0  # name -> (bytes, generation, created)

    def blob(self, name):
        return Blob(self, name)

    def put(self, name, data, age_s=0):
        self.gen += 1
        self.objs[name] = (data.encode(), self.gen, datetime.now(timezone.utc) - timedelta(seconds=age_s))


class Blob:
    def __init__(self, bucket, name):
        self.b, self.name = bucket, name

    def upload_from_string(self, data, if_generation_match=None):
        with self.b.mu:
            current = self.b.objs.get(self.name, (None, 0))[1]
            if if_generation_match is not None and if_generation_match != current:
                raise PreconditionFailed("generation mismatch")
            self.b.put(self.name, data if isinstance(data, str) else data.decode())
            self.generation = self.b.gen

    def upload_from_filename(self, path):
        self.upload_from_string(open(path, "rb").read())

    def _get(self):
        with self.b.mu:
            if self.name not in self.b.objs:
                raise NotFound(self.name)
            return self.b.objs[self.name]

    def download_as_text(self):
        return self._get()[0].decode()

    def download_to_filename(self, path):
        open(path, "wb").write(self._get()[0])

    def reload(self):
        _, self.generation, self.time_created = self._get()

    def delete(self, if_generation_match=None):
        with self.b.mu:
            if self.name not in self.b.objs or self.b.objs[self.name][1] != if_generation_match:
                raise PreconditionFailed("changed")
            del self.b.objs[self.name]
