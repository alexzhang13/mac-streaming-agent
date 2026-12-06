"""Experiment-only stream instrumentation. No runtime/model imports or extra inference."""
from contextlib import contextmanager

class WorkMeter:
    def __init__(self, publish, on_ingest=lambda text: None):
        self.publish = publish
        self.on_ingest = on_ingest
        self.stage = 'waiting'
        self.decode_tokens = 0
        self.prefill_tokens = 0
        self.ingested = 0
        self.turns = 0
        self.interrupted = 0
        self.idle = False
        self._stream = None

    @contextmanager
    def scope(self, stage):
        previous = self.stage
        self.stage = stage
        self.publish()
        try:
            yield
        finally:
            self.stage = previous
            self.publish()

    def pace(self, tokens):
        # Count at commitment, before pacing can interrupt/rollback a turn. Delimiters
        # committed during respond's opener are prefill, not generated model tokens.
        if self.stage == 'decode':
            self.decode_tokens += tokens
        elif self.stage in ('prefill', 'ingesting', 'generation_prefill'):
            self.prefill_tokens += tokens

    def install(self, stream):
        if stream is self._stream:
            return
        self._stream = stream
        feed, respond, raw_feed = stream.feed, stream.respond, stream._feed
        def measured_feed(text, *args, **kwargs):
            observation = text.startswith('[OBS')
            with self.scope('ingesting' if observation else 'prefill'):
                result = feed(text, *args, **kwargs)
                if observation:
                    self.ingested += 1
                    self.on_ingest(text)
                return result
        def measured_raw_feed(*args, **kwargs):
            opener = self.stage == 'generation_prefill'
            before_fed = getattr(stream, 'fed', None)
            before_count = self.prefill_tokens
            decoding = self.stage == 'decode'
            try:
                result = raw_feed(*args, **kwargs)
            finally:
                # feed() finishes interrupted input with pacing temporarily disabled.
                # Include those committed input tokens when the stream exposes its fed counter.
                if not decoding and before_fed is not None:
                    self.prefill_tokens = before_count + max(0, stream.fed-before_fed)
            if opener:
                self.stage = 'decode'
                self.publish()
            return result
        def measured_respond(*args, **kwargs):
            with self.scope('generation_prefill'):
                yield from respond(*args, **kwargs)
        stream.feed, stream.respond, stream._feed = measured_feed, measured_respond, measured_raw_feed
